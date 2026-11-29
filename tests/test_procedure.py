"""Procedure transitions and emergency withdrawal without ROS or a webcam."""

import numpy as np
import pytest

from analysis.procedure_demo import Procedure, State, hand_message, run_demo, scripted_messages
from common.scenario import load_scenario
from common.task_spec import TaskSpec

SCENARIO = load_scenario("scenarios/liver_biopsy.yaml")
ORIGIN_RCM = np.array(SCENARIO.surface_center_rcm)
DT = TaskSpec().control.dt


def send(proc, time_s, *events, tip_rcm=ORIGIN_RCM, phase="ALIGN", gesture="none"):
    return proc.update(
        hand_message(time_s, gesture, [0.5] * 3, *events), tip_rcm, ORIGIN_RCM, phase
    )


def approach():
    proc = Procedure(SCENARIO)
    for message in scripted_messages(SCENARIO, TaskSpec()):
        output = proc.update(message, ORIGIN_RCM, ORIGIN_RCM)
        if output.state == State.APPROACH:
            break
    entry_rcm = ORIGIN_RCM + proc.selection.entry_tissue
    return proc, message["timestamp"], entry_rcm


def test_happy_path():
    log = run_demo(SCENARIO, controller="oracle")
    assert [row["state"] for row in log["transitions"] if "state" in row] == [
        State.GUIDE,
        State.DRAW,
        State.CONFIRM,
        State.APPROACH,
        State.ARMED,
        State.AUTO,
        State.DONE,
    ]
    assert [row["phase"] for row in log["transitions"] if "phase" in row] == [
        "ALIGN",
        "INSERT",
        "HOLD",
        "RETRACT",
    ]
    assert log["lesion_id"] == SCENARIO.lesions[0].id
    metrics = log["metrics"]
    assert metrics["retract_complete"] and metrics["success"]
    assert metrics["drawing_time_s"] > 0 and metrics["handover_time_s"] > 0
    assert metrics["line_distance_mm"] is not None
    for key in ("target_error_mm", "entry_error_mm", "damage_mm", "time_s"):
        assert np.isfinite(metrics[key])
    for key in ("redraws", "unintended_gesture_triggers", "interventions", "aborts"):
        assert metrics[key] == 0


def test_reject_and_clear():
    proc = Procedure(SCENARIO)
    assert send(proc, 0, "start").state == State.GUIDE
    assert send(proc, DT, "pinch_start", gesture="pinch").state == State.DRAW
    assert send(proc, 2 * DT, "pinch_end", "start").state == State.CONFIRM
    output = send(proc, 3 * DT, "confirm", "start")
    assert output.state == State.DRAW and output.reason == "too_short"
    assert send(proc, 4 * DT, "pinch_start", gesture="pinch").stroke_image
    output = send(proc, 5 * DT, "abort", "clear")
    assert output.state == State.DRAW and not output.stroke_image
    assert proc.metrics["redraws"] == 2
    assert [row["event"] for row in proc.ignored] == ["start", "start", "start", "abort"]


def test_start_and_moving_arm_distance():
    proc, now, entry_rcm = approach()
    assert send(proc, now + DT, "start", tip_rcm=entry_rcm).state == State.ARMED
    moved_origin_rcm = ORIGIN_RCM + np.array([2 * proc.spec.arm_distance_m, 0, 0])
    output = proc.update(
        hand_message(now + 2 * DT, "none", None, "start"), entry_rcm, moved_origin_rcm
    )
    assert output.state == State.APPROACH and not output.auto_active
    assert proc.ignored[-1]["event"] == "start"


@pytest.mark.parametrize("stop", ["pinch_end", "hand_lost", "jump"])
def test_approach_stops_and_reanchors(stop):
    proc, now, entry_rcm = approach()
    tip_rcm = entry_rcm - [0, 0, 2 * proc.spec.arm_distance_m]

    def frame(i, x, *events):
        msg = hand_message(now + i * DT, "pinch", [x, 0, 0], *events)
        return proc.update(msg, tip_rcm, ORIGIN_RCM).delta_rcm

    np.testing.assert_array_equal(frame(1, 0, "pinch_start"), 0)
    np.testing.assert_allclose(frame(2, 0.01), [0.01 * proc.spec.approach_scale, 0, 0])
    np.testing.assert_array_equal(frame(3, 0.02, stop), 0)
    np.testing.assert_array_equal(frame(4, 0.03), 0)


@pytest.mark.parametrize("below", [True, False])
def test_abort_with_and_without_emergency_retract(below):
    proc, now, entry_rcm = approach()
    assert send(proc, now + DT, tip_rcm=entry_rcm).state == State.ARMED
    assert send(proc, now + 2 * DT, "start", tip_rcm=entry_rcm).auto_active
    direction_tissue = np.array(proc.paths[proc.selection.lesion_id].direction_tissue)
    tip_rcm = entry_rcm + direction_tissue * (1 if below else -1) * proc.phase.retract_clearance_m
    phase = "INSERT" if below else "ALIGN"
    assert send(proc, now + 3 * DT, "hand_lost", "clear", tip_rcm=tip_rcm, phase=phase).auto_active
    output = send(proc, now + 4 * DT, "abort", tip_rcm=tip_rcm, phase=phase)
    assert output.state == State.ABORTED and not output.auto_active
    assert proc.metrics["aborts"] == 1
    if not below:
        assert output.retract_target_rcm is None
        assert proc.auto_phase == "ALIGN"
        return
    assert proc.auto_phase == "RETRACT"
    start_tissue = tip_rcm - ORIGIN_RCM
    for i in range(
        5, 5 + int(2 * proc.phase.retract_clearance_m / (proc.phase.retract_speed_mps * DT)) + 2
    ):
        origin_rcm = ORIGIN_RCM + [DT * i, 0, 0]
        output = proc.update(hand_message(now + i * DT), tip_rcm, origin_rcm)
        if output.retract_target_rcm is None:
            break
        tip_rcm = output.retract_target_rcm
        delta_tissue = tip_rcm - origin_rcm - start_tissue
        assert delta_tissue @ direction_tissue < 0
        np.testing.assert_allclose(np.cross(delta_tissue, direction_tissue), 0, atol=1e-14)
    assert proc.retract_target_tissue is None
    assert tip_rcm[2] < ORIGIN_RCM[2]
