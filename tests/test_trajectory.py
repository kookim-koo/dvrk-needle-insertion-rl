"""First-episode recording, including asynchronous auto-reset and terminal metrics."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from common.scenario import load_scenario
from common.task_spec import TaskSpec
from evaluation.evaluate import COLUMNS, evaluate
from evaluation.trajectory import FIELD_UNITS, TrajectoryRecorder, load_trajectory, save_trajectory
from isaac_task.psm_mapping import joint_limits
from light_env.needle_env import NeedleInsertionEnv
from light_env.oracle import OracleController


@pytest.fixture
def scenario():
    return load_scenario("scenarios/liver_biopsy.yaml")


def test_round_trip(tmp_path):
    path = tmp_path / "trajectory.npz"
    arrays = {"tip_rcm": np.array([[0, 0, 0.1]], dtype=np.float32), "phase": np.array([0])}
    metadata = {
        "seed": 5,
        "slot": 0,
        "field_units": FIELD_UNITS,
        "final_metrics": {"success": True},
    }
    save_trajectory(path, arrays, metadata)
    loaded, info = load_trajectory(path)
    assert info == metadata
    assert loaded.keys() == arrays.keys()
    for key, value in arrays.items():
        np.testing.assert_array_equal(loaded[key], value, strict=True)


def test_same_seed_across_resets(tmp_path, scenario):
    spec = TaskSpec()
    spec = replace(
        spec,
        phase=replace(spec.phase, insert_speed_mps=0.02, retract_speed_mps=0.02),
        motion=replace(spec.motion, horizon_s=12.0),
    )
    imaging_parameters = []

    class CaptureEnv(NeedleInsertionEnv):
        def enable_trajectory_recording(self):
            super().enable_trajectory_recording()
            imaging_parameters.append(
                tuple(
                    x.tolist()
                    for x in (self.observer.delay, self.observer.interval, self.observer.next_frame)
                )
            )

    def run(controller, directory):
        evaluate(
            controller,
            scenario,
            spec,
            episodes=4,
            num_envs=4,
            seed=7,
            retract=True,
            imaging="us_fast",
            env_factory=CaptureEnv,
            recorder=TrajectoryRecorder(directory, 4),
        )
        return [load_trajectory(directory / f"slot_{slot}.npz") for slot in range(4)]

    oracle = run(OracleController(spec), tmp_path / "oracle")
    lengths = [len(arrays["step"]) for arrays, _ in oracle]
    fast = int(np.argmin(lengths))

    class StallDuringRetract(OracleController):
        def act(self, obs, info):
            action = super().act(obs, info)
            action[fast] *= info["phase"][fast] != NeedleInsertionEnv.RETRACT
            return action

    stalled = run(StallDuringRetract(spec), tmp_path / "stalled")
    assert len(stalled[fast][0]["step"]) > lengths[fast]
    assert max(lengths) > lengths[fast] + max(imaging_parameters[0][1])
    assert imaging_parameters[0] == imaging_parameters[1]
    delays, intervals, next_frames = imaging_parameters[0]
    for slot, ((a, meta_a), (b, meta_b)) in enumerate(zip(oracle, stalled, strict=True)):
        count = min(len(a["step"]), len(b["step"]))
        assert meta_a["lesion_id"] == meta_b["lesion_id"]
        np.testing.assert_array_equal(a["tip_rcm"][0], b["tip_rcm"][0])
        np.testing.assert_array_equal(
            a["waypoint_true_rcm"][:count], b["waypoint_true_rcm"][:count]
        )
        steps = a["step"][:count]
        first_frame = int(next_frames[slot])
        interval = int(intervals[slot])
        frame = np.maximum(0, steps - (steps - first_frame) % interval)
        delayed = np.maximum(0, frame - delays[slot])
        noise_a = a["waypoint_measured_rcm"][:count] - a["waypoint_true_rcm"][delayed]
        noise_b = b["waypoint_measured_rcm"][:count] - b["waypoint_true_rcm"][delayed]
        np.testing.assert_array_equal(noise_a, noise_b)


@pytest.mark.parametrize("controller", ["oracle", "pid_kalman"])
def test_terminal_consistency(tmp_path, scenario, controller):
    rows = evaluate(
        controller,
        scenario,
        TaskSpec(),
        episodes=5,
        num_envs=2,
        imaging="us_fast",
        recorder=TrajectoryRecorder(tmp_path, env_ids=[1]),
    )
    assert list(tmp_path.glob("*.npz")) == [tmp_path / "slot_1.npz"]
    arrays, meta = load_trajectory(tmp_path / "slot_1.npz")
    assert set(arrays) == set(FIELD_UNITS)
    metrics = meta["final_metrics"]
    assert metrics in rows.astype(object).where(rows.notna(), None).to_dict("records")
    assert arrays["damage_m"][-1] * 1000 == pytest.approx(metrics["damage_mm"], abs=1e-4)
    assert (np.diff(arrays["damage_m"]) >= 0).all()
    assert arrays["time_s"][-1] == metrics["time_s"]
    lesion = next(x for x in scenario.lesions if x.id == meta["lesion_id"])
    errors = arrays["error_m"][arrays["phase"] == NeedleInsertionEnv.HOLD]
    assert bool(len(errors) and (errors <= lesion.diameter_m / 2).all()) == metrics["success"]
    if controller == "oracle":
        joints = torch.from_numpy(arrays["joint_pos"])
        limits = joint_limits(joints)
        assert ((joints[:, :3] >= limits[:, 0]) & (joints[:, :3] <= limits[:, 1])).all()
        assert (joints[:, 3:] == 0).all()


def test_default_evaluation_matches_legacy_timeout_rows(scenario):
    spec = TaskSpec()
    motion = replace(spec.motion, horizon_s=2 * spec.control.dt)
    rows = evaluate("oracle", scenario, spec, episodes=3, num_envs=2, motion_spec=motion)
    expected = pd.DataFrame(
        dict(
            controller="oracle",
            condition="train",
            imaging="custom",
            seed=0,
            lesion_id=[2, 2, 4],
            target_error_mm=np.nan,
            success=False,
            entry_error_mm=np.nan,
            damage_mm=0,
            retract_damage_mm=0,
            time_s=spec.control.dt,
            jitter_mm=np.nan,
            retract_complete=False,
            full_success=False,
        ),
        columns=COLUMNS,
    ).astype({key: np.float32 for key in COLUMNS if key.endswith(("_mm", "_s"))})
    pd.testing.assert_frame_equal(rows, expected, check_exact=True)
