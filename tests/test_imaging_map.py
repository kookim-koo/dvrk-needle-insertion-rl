from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
import torch

from analysis import imaging_map
from common.scenario import load_scenario
from common.task_spec import ImagingMapSpec, MotionSpec, TaskSpec
from light_env.needle_env import NeedleInsertionEnv

SCENARIO = Path("scenarios/liver_biopsy.yaml")


def test_grid_motion():
    grid = ImagingMapSpec()
    base = MotionSpec.imaging("realistic")
    noise_mm = [value * 1000 for value in grid.noise_std_m]
    assert noise_mm == [0, 0.5, 1, 1.5, 2, 2.5]
    assert grid.delay_steps == (0, 1, 2, 3, 5, 7, 10)
    for noise, delay in product(noise_mm, grid.delay_steps):
        assert imaging_map.cell_motion(base, noise, delay) == replace(
            base,
            observation_noise_std_m=(noise / 1000, noise / 1000),
            delay_steps=(delay, delay),
            frame_rate_hz=(25.0, 25.0),
        )


def test_zero_noise_and_delay_observe_true_waypoint():
    spec = TaskSpec()
    env = NeedleInsertionEnv(
        load_scenario(SCENARIO),
        spec,
        2,
        "cpu",
        0,
        motion_spec=imaging_map.cell_motion(spec.motion, 0, 0),
    )
    for _ in range(6):
        _, _, _, _, info = env.step(torch.zeros((2, 3)))
        torch.testing.assert_close(
            info["waypoint_obs_rcm"], info["waypoint_true_rcm"], rtol=0, atol=0
        )


def test_summary_region_keeps_only_actual_nondominated_cells():
    cells = pd.DataFrame(
        [(0, 1, 1), (1, 1, 0.8), (2, 1, 0.5), (1, 3, 0.7), (2, 3, 0.49)],
        columns=["noise_mm", "delay_steps", "success"],
    )
    assert imaging_map.summary_region(cells, 0.5) == [(2, 1), (1, 3)]
    assert imaging_map.summary_region(cells, 1) == [(0, 1)]
    assert imaging_map.summary_region(cells.assign(success=0), 0.5) == []


def test_tiny_run_and_resume(tmp_path, monkeypatch):
    calls = []
    real_evaluate = imaging_map.evaluate

    def record_evaluate(*args, **kwargs):
        calls.append(kwargs)
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(imaging_map, "evaluate", record_evaluate)
    args = (["pid_kalman"], load_scenario(SCENARIO), tmp_path, [0, 0.5], [0, 1])
    imaging_map.run_map(*args, episodes=1)
    assert len(calls) == 4
    assert all(call["retract"] and call["seed"] == 0 for call in calls)
    path = tmp_path / "cells.csv"
    original = path.read_bytes()
    cells = pd.read_csv(path)
    assert list(cells) == [
        "controller",
        "noise_mm",
        "delay_steps",
        "success",
        "full_success",
        "damage_mm",
        "target_error_mm",
        "time_s",
    ]
    assert list(zip(cells.noise_mm, cells.delay_steps, strict=True)) == list(
        product([0, 0.5], [0, 1])
    )
    assert cells[["success", "full_success"]].isin([0, 1]).all().all()
    assert cells[["damage_mm", "time_s"]].notna().all().all()
    for metric in ("success", "damage_mm"):
        png = tmp_path / f"pid_kalman_{metric}.png"
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    summary = tmp_path / "summary.md"
    assert "out of distribution" in summary.read_text()
    assert "`pid_kalman`" in summary.read_text()

    summary.unlink()
    imaging_map.run_map(*args, episodes=1)
    assert len(calls) == 4
    assert path.read_bytes() == original
    assert summary.is_file()


def test_custom_motion_uses_evaluator_gate_path(tmp_path, monkeypatch):
    from evaluation import evaluate as evaluator

    make_controller = evaluator.make_controller
    observed_gates = []
    env_step = NeedleInsertionEnv.step

    class GatedController:
        uses_gate = True

        def __init__(self, spec):
            self.inner = make_controller("pid_kalman", spec)

        def reset(self, env_ids):
            self.inner.reset(env_ids)

        def act(self, obs, info):
            action = self.inner.act(obs, info)
            return action, torch.ones_like(action[:, 0])

    def make_gated(controller, spec):
        assert controller == "policy:gated.pt"
        assert spec.motion.delay_steps == (1, 1)
        assert spec.motion.observation_noise_std_m == (0.0005, 0.0005)
        return GatedController(spec)

    def record_gate(self, action, insert_gate=None):
        observed_gates.append(insert_gate)
        return env_step(self, action, insert_gate)

    monkeypatch.setattr(evaluator, "make_controller", make_gated)
    monkeypatch.setattr(NeedleInsertionEnv, "step", record_gate)
    imaging_map.run_map(
        ["policy:gated.pt"], load_scenario(SCENARIO), tmp_path, [0.5], [1], episodes=1
    )
    assert observed_gates
    assert all(gate is not None for gate in observed_gates)
    assert len(list(tmp_path.glob("policy_*_success.png"))) == 1
