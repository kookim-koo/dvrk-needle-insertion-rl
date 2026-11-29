"""Drive the ROS-independent controller with hand events and ideal CRTK feedback."""

import json
from dataclasses import replace

import numpy as np
import onnx
import pytest
import torch
from needle_assist_ros.logic.observation import OBS_LAYOUT
from needle_assist_ros.logic.psm_joints import tip_to_joints
from needle_assist_ros.logic.shared_control import JointMap, SharedControl, load_agent
from onnx import TensorProto, helper

from analysis.procedure_demo import hand_message, scripted_messages
from common.scenario import load_scenario, plan_paths
from common.task_spec import HandSpec, TaskSpec, spec_hash
from light_env.needle_env import NeedleInsertionEnv

SCENARIO = load_scenario("scenarios/liver_biopsy.yaml")
PATH = plan_paths(SCENARIO)[0]
ENTRY_RCM = np.asarray(SCENARIO.surface_center_rcm) + PATH.entry_tissue
DIRECTION_TISSUE = np.array(PATH.direction_tissue)
SPEC = replace(
    TaskSpec(),
    motion=replace(
        TaskSpec().motion,
        main_peak_to_peak_m=(0, 0),
        cardiac_amplitude_m=(0, 0),
        observation_noise_std_m=(0, 0),
        delay_steps=(0, 0),
    ),
)
DT = SPEC.control.dt


class Robot:
    def __init__(self, agent=None):
        self.core = SharedControl(SCENARIO, SPEC, agent)
        self.step = 0
        self.joints = tip_to_joints(ENTRY_RCM - [0, 0, 0.025])
        self.joints[3:] = [0.1, -0.2, 0.3]
        for message in scripted_messages(SCENARIO, SPEC):
            self.tick(message)
            if "confirm" in message["events"]:
                break
        assert self.core.proc.state == "APPROACH"

    def tick(self, *messages):
        self.step += 1
        sample = self.core.tick(self.step, self.joints, messages)
        if sample.joints is not None:
            np.testing.assert_array_equal(sample.joints[3:], [0.1, -0.2, 0.3])
            self.joints = sample.joints
        return sample

    def arm(self):
        self.joints[:3] = tip_to_joints(ENTRY_RCM - DIRECTION_TISSUE * 0.005)[:3]
        assert self.tick(hand_message(0)).phase == "ARMED"

    def start(self):
        return self.tick(hand_message(0, "thumbs_up", [0.5] * 3, "start"))


def test_follow_clutch_relative_to_measured_anchor_and_stops():
    robot = Robot()

    def pinch(x, *events):
        return robot.tick(hand_message(0, "pinch", [x, 0, 0], *events))

    anchor_rcm = pinch(0, "pinch_start").measured_rcm
    target = pinch(0.1)
    np.testing.assert_allclose(target.commanded_rcm, anchor_rcm + [SPEC.control.step_limit_m, 0, 0])
    gain = robot.core.proc.spec.approach_scale
    for _ in range(6):
        target = pinch(0.1)
    np.testing.assert_allclose(target.commanded_rcm, anchor_rcm + [0.1 * gain, 0, 0])
    stopped = pinch(0.7, "jump")
    np.testing.assert_allclose(stopped.commanded_rcm, stopped.measured_rcm)
    reanchor = pinch(0.7)
    np.testing.assert_allclose(reanchor.commanded_rcm, reanchor.measured_rcm)
    pinch(0.73)
    released = robot.tick(hand_message(0, "none", [0.73, 0, 0], "pinch_end"))
    np.testing.assert_allclose(released.commanded_rcm, released.measured_rcm)
    np.testing.assert_allclose(robot.tick().commanded_rcm, released.commanded_rcm)
    robot.arm()
    assert robot.start().phase == "ARMED"


def test_handover_requires_armed_and_primes_light_environment_history():
    histories = []

    def record(history, tip_rcm):
        histories.append(history.copy())
        return np.zeros(3)

    robot = Robot(record)
    assert robot.start().phase == "APPROACH"
    assert not histories
    robot.arm()
    started = robot.start()
    assert started.phase == "ALIGN"
    env = NeedleInsertionEnv(SCENARIO, SPEC, num_envs=1, seed=0, retract=True)
    expected = env.reset(
        lesion_id=PATH.lesion_id, initial_tip_rcm=torch.tensor(started.measured_rcm)
    )
    np.testing.assert_allclose(histories[0], expected[0], atol=1e-5, rtol=0)


@pytest.fixture
def tiny_policy(tmp_path):
    """Export a graph that takes the newest observation's scaled RCM waypoint error."""
    c = SPEC.control
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["history", "last"], ["step"], axis=1),
            helper.make_node("Gather", ["step", "xyz"], ["delta"], axis=1),
            helper.make_node("Mul", ["delta", "gain"], ["action"]),
        ],
        "waypoint_tracker",
        [
            helper.make_tensor_value_info(
                "history", TensorProto.FLOAT, [1, c.history_len, c.obs_dim]
            )
        ],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, c.action_dim])],
        [
            helper.make_tensor("last", TensorProto.INT64, [], [c.history_len - 1]),
            helper.make_tensor("xyz", TensorProto.INT64, [3], [0, 1, 2]),
            helper.make_tensor("gain", TensorProto.FLOAT, [], [c.pos_scale_m / c.step_limit_m]),
        ],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path)
    settings = {
        key: getattr(c, key)
        for key in ("history_len", "pos_scale_m", "vel_scale_mps", "step_limit_m", "dt")
    }
    path.with_suffix(".onnx.json").write_text(
        json.dumps(
            dict(
                **settings,
                spec_hash=spec_hash(TaskSpec()),
                OBS_LAYOUT={key: [slot.start, slot.stop] for key, slot in OBS_LAYOUT.items()},
            )
        )
    )
    return str(path)


@pytest.mark.parametrize("controller", ["onnx", "pid_kalman"])
def test_fake_robot_completes_procedure(controller, tiny_policy):
    robot = Robot(load_agent(controller, tiny_policy, "us_fast", SPEC))
    robot.arm()
    phases = {robot.start().phase}
    for _ in range(round(SPEC.motion.horizon_s / DT)):
        sample = robot.tick()
        phases.add(sample.phase)
        if sample.phase in {"DONE", "FAULT", "ABORTED"}:
            break
    assert phases == {"ALIGN", "INSERT", "HOLD", "RETRACT", "DONE"}
    summary = robot.core.summary()
    assert summary["retract_complete"]
    if controller == "onnx":
        assert summary["success"]
        assert summary["target_error_mm"] < SCENARIO.lesions[0].diameter_m * 500


def test_fist_aborts_insert_and_retracts_along_path():
    robot = Robot(load_agent("pid_kalman", "", "us_fast", SPEC))
    robot.arm()
    robot.start()
    while robot.core.auto.phase == "ALIGN" or robot.core.auto.progress < 0.3:
        robot.tick()
        assert robot.step * DT < SPEC.motion.horizon_s
    for _ in range(round(HandSpec().abort_hold_s / DT) - 1):
        assert robot.tick(hand_message(0, "fist", [0.5] * 3)).phase == "INSERT"
    sample = robot.tick(hand_message(0, "fist", [0.5] * 3, "abort"))
    previous_rcm = sample.measured_rcm
    while sample.phase == "RETRACT":
        delta_rcm = sample.commanded_rcm - previous_rcm
        np.testing.assert_allclose(np.cross(delta_rcm, DIRECTION_TISSUE), 0, atol=1e-12)
        assert delta_rcm[2] <= 1e-12
        assert np.linalg.norm(delta_rcm) <= SPEC.phase.retract_speed_mps * DT + 1e-12
        previous_rcm = sample.commanded_rcm
        sample = robot.tick()
        assert robot.step * DT < SPEC.motion.horizon_s
    assert sample.phase == "ABORTED"
    assert sample.measured_rcm[2] < ENTRY_RCM[2]
    assert robot.core.summary()["aborts"] == 1
    assert robot.core.summary()["retract_complete"]


def test_out_of_limits_measurement_faults_without_command():
    robot = Robot()
    robot.joints[2] = SPEC.workspace.z_range_m[1] * 2
    sample = robot.tick()
    assert sample.phase == "FAULT"
    assert sample.commanded_rcm is sample.joints is None
    assert "outside" in robot.core.fault


def test_crtk_mapping_preserves_wire_order_and_configured_signs():
    names = ["yaw", "pitch", "insertion", "roll", "bend", "wrist"]
    mapping = JointMap(names, ["1", "-1", "1", "1", "-1", "1"])
    received = names[::-1]
    joints = mapping.decode(received, [6, 5, 4, 3, 2, 1])
    np.testing.assert_array_equal(joints, [1, -2, 3, 4, -5, 6])
    assert mapping.encode(joints) == (received, [6, 5, 4, 3, 2, 1])
