"""Asymmetric PPO state alignment, rollout/update contracts and tip jitter."""

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from common.observation import OBS_LAYOUT
from common.scenario import load_scenario
from common.task_spec import TaskSpec
from light_env.needle_env import NeedleInsertionEnv
from training.env_wrapper import NeedleWrapper
from training.models import Value, make_models
from training.train import train


def config(suffix):
    return yaml.safe_load(Path(f"training/configs/ppo_gru{suffix}.yaml").read_text())


def environment(*, static=False, privileged=True):
    spec = TaskSpec()
    motion = replace(spec.motion, observation_noise_std_m=(0, 0), delay_steps=(0, 0))
    if static:
        motion = replace(motion, main_peak_to_peak_m=(0, 0), cardiac_amplitude_m=(0, 0))
    spec = replace(spec, motion=motion)
    core = NeedleInsertionEnv(load_scenario(config("")["scenario"]), spec, 2, seed=0)
    return core, NeedleWrapper(core, privileged_critic=privileged)


def assert_aligned(core, obs, state):
    latest = obs.reshape(-1, *core.observation_shape)[:, -1]
    torch.testing.assert_close(state[:, :3], latest[:, OBS_LAYOUT["waypoint_delta_rcm"]])
    torch.testing.assert_close(state[:, 6:9], latest[:, OBS_LAYOUT["path_dir_obs_rcm"]])
    torch.testing.assert_close(state[:, 13:], latest[:, OBS_LAYOUT["progress"]])


def test_privileged_state_values_and_partial_auto_reset(monkeypatch):
    core, env = environment()
    dt = core.spec.control.dt
    velocity_rcm = torch.tensor([[0.01, -0.02, 0.03], [-0.04, 0.0, 0.01]])
    monkeypatch.setattr(core.motion, "offset", lambda time_s: time_s[:, None] * velocity_rcm)
    delta_rcm = torch.tensor([[0.003, -0.004, 0.01], [-0.01, 0.002, 0.012]])
    core.reset(
        lesion_id=[1, 2], initial_tip_rcm=core.surface_rcm + core.entry_table[:2] - delta_rcm
    )
    obs, _ = env.reset()
    state = env.state()
    assert state.shape == (2, 14) and state.dtype == torch.float32
    assert env.state_space.contains(state[0].numpy())
    torch.testing.assert_close(state[:, :3], delta_rcm / core.spec.control.pos_scale_m)
    torch.testing.assert_close(state[:, 3:6], velocity_rcm / core.spec.control.vel_scale_mps)
    torch.testing.assert_close(state[:, 6:9], core.direction_table[:2])
    assert state[:, 9:13].argmax(dim=1).tolist() == core.phase.tolist()
    assert_aligned(core, obs, state)

    core.phase[:] = torch.tensor([core.HOLD, core.INSERT])
    core.phase_time_s[0] = core.spec.phase.hold_s
    core.progress[:] = torch.tensor([1.0, 0.25])
    obs, _, terminated, truncated, _ = env.step(torch.zeros(2, 3))
    assert not terminated.any() and truncated[:, 0].tolist() == [True, False]
    next_state = env.state()
    assert_aligned(core, obs, next_state)
    assert next_state[:, 9:13].tolist() == [[1, 0, 0, 0], [0, 1, 0, 0]]
    assert next_state[:, -1].tolist() == [0, 0.25]
    assert core.progress[1] > next_state[1, -1]
    assert core.time_s.tolist() == pytest.approx([0, dt])
    assert not torch.allclose(next_state[0, :3], state[0, :3])
    torch.testing.assert_close(state[:, :3], delta_rcm / core.spec.control.pos_scale_m)

    core.phase_time_s[0] = core.spec.phase.align_timeout_s
    obs, *_ = env.step(torch.zeros(2, 3))
    next_state = env.state()
    assert_aligned(core, obs, next_state)
    assert next_state[:, 9:13].argmax(dim=1).tolist() == core.phase.tolist() == [1, 1]


def test_only_privileged_value_uses_state():
    baseline, privileged = config(""), config("_priv")
    assert privileged == {**baseline, "privileged_critic": True}
    core, default_env = environment(privileged=False)
    env = NeedleWrapper(core, privileged_critic=True)
    assert default_env.state_space is None and default_env.state() is None
    default = make_models(default_env, core.spec, baseline)
    models = make_models(env, core.spec, privileged)
    inputs = {"observations": env.reset()[0], "states": env.state()}
    width = core.spec.encoder.feature_dim
    assert default["value"].head[0].in_features == width
    assert models["value"].head[0].in_features == width + 14
    assert models["policy"].head[0].in_features == default["policy"].head[0].in_features == width
    torch.testing.assert_close(models["value"].features(inputs)[:, -14:], inputs["states"])
    policy = models["policy"]
    torch.testing.assert_close(
        policy.compute(inputs)[0], policy.compute({"observations": inputs["observations"]})[0]
    )
    policy.load_state_dict(default["policy"].state_dict())


def test_jitter_is_mean_change_of_applied_displacement_inside():
    core, _ = environment(static=True)
    core.reset(initial_tip_rcm=core.surface_rcm + torch.tensor([[0, 0, -0.001], [0, 0, -0.01]]))
    for move in ([0, 0, 0], [0, 0, 2], [0.5, 0, 0], [-0.25, 0, 0]):
        core.step(torch.tensor([move, [0, 0, 0]], dtype=torch.float32))
    core.phase[:] = core.HOLD
    core.phase_time_s[:] = core.spec.phase.hold_s
    _, _, _, done, info = core.step(torch.tensor([[0, 0, -1], [0, 0, 0]], dtype=torch.float32))
    assert done.all()
    # Inside displacements in mm: (0, 0, 2), (1, 0, 0), (-0.5, 0, 0).
    jitter = info["final_metrics"]["jitter_mm"]
    assert jitter[0].item() == pytest.approx((5**0.5 + 1.5) / 2, abs=1e-5)
    assert torch.isnan(jitter[1])
    assert core.episode_metrics(torch.arange(2))["jitter_mm"].isnan().all()


def test_privileged_ppo_smoke(tmp_path, monkeypatch):
    cfg = config("_priv")
    cfg.update(num_envs=4, steps=256)
    cfg["evaluation"].update(episodes=2, num_envs=2)
    seen = set()
    compute = Value.compute

    def checked_compute(self, inputs, role=""):
        state = inputs["states"]
        assert state.shape == (len(inputs["observations"]), 14)
        assert torch.isfinite(state).all()
        seen.add(torch.is_grad_enabled())
        return compute(self, inputs, role)

    monkeypatch.setattr(Value, "compute", checked_compute)
    start = time.perf_counter()
    assert train(cfg, tmp_path, seed=0, device="cpu").is_file()
    assert time.perf_counter() - start < 20
    assert seen == {False, True}
    losses = json.loads((tmp_path / "training.json").read_text())["first_losses"]
    assert losses["Loss / Value loss"] > 0
