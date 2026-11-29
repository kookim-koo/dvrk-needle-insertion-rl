"""CPU training contracts, encoder matrix and reproducible skrl updates."""

import importlib
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from common.networks import ENCODER_KINDS
from common.scenario import load_scenario
from common.task_spec import MotionSpec, TaskSpec
from evaluation.controller import make_controller
from evaluation.evaluate import evaluate
from light_env.needle_env import NeedleInsertionEnv
from training.env_wrapper import NeedleWrapper
from training.models import make_models
from training.train import train


def config(algorithm):
    return yaml.safe_load(Path(f"training/configs/{algorithm}_mlp.yaml").read_text())


def environment(n=4, spec=None):
    return NeedleWrapper(
        NeedleInsertionEnv(load_scenario("scenarios/liver_biopsy.yaml"), spec or TaskSpec(), n)
    )


def test_wrapper():
    spec = TaskSpec()
    spec = replace(spec, motion=replace(spec.motion, horizon_s=spec.control.dt * 2))
    env = environment(spec=spec)
    obs, _ = env.reset()
    assert env.observation_space.shape == (325,)
    assert env.action_space.shape == (3,)
    assert (env.action_space.low == -1).all() and (env.action_space.high == 1).all()
    assert obs.shape == (4, 325) and obs.dtype == torch.float32
    obs, reward, terminated, truncated, info = env.step(torch.zeros(4, 3))
    assert reward.shape == terminated.shape == truncated.shape == (4, 1)
    assert reward.dtype == torch.float32 and torch.isfinite(reward).all()
    assert terminated.dtype == truncated.dtype == torch.bool
    assert truncated.all() and not terminated.any()
    assert info["final_metrics"]["env_ids"].tolist() == list(range(4))
    torch.testing.assert_close(obs, env._env.history.get().flatten(1))
    torch.testing.assert_close(obs, env.reset()[0])
    assert (env._env.time_s == 0).all()
    # Workspace termination remains distinct from timeout truncation.
    env._env.clamp_steps[:] = spec.workspace.clamp_termination_steps
    env._env.tip_rcm[:, 0] = spec.workspace.x_range_m[1]
    _, _, terminated, _, _ = env.step(torch.ones(4, 3))
    assert terminated.all()

    hold_env = environment()
    hold_env._env.phase[:] = NeedleInsertionEnv.HOLD
    hold_env._env.phase_time_s[:] = spec.phase.hold_s
    _, _, terminated, truncated, _ = hold_env.step(torch.zeros(4, 3))
    assert truncated.all() and not terminated.any()


@pytest.mark.parametrize("kind", ENCODER_KINDS)
@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_models(kind, n, algorithm):
    torch.set_num_threads(1)
    cfg = config(algorithm)
    cfg["encoder"] = kind
    env = environment(n)
    models = make_models(env, TaskSpec(), cfg)
    inputs = {"observations": env.reset()[0], "taken_actions": torch.zeros(n, 3)}
    for name, model in models.items():
        output, extra = model.act(inputs, role=name)
        assert output.shape == (n, 3 if name == "policy" else 1)
        assert torch.isfinite(output).all()
        output.sum().backward()
        assert any(p.grad is not None for p in model.encoder.parameters())
        if name == "policy":
            assert extra["log_prob"].shape == (n, 1)
            if algorithm == "ppo":
                assert model.log_std.shape == (3,)
            else:
                assert extra["log_std"].shape == (n, 3)
                assert output.abs().le(1).all()
    assert len({id(m.encoder) for m in models.values()}) == len(models)


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
@pytest.mark.parametrize("retract", [False, True])
def test_smoke_and_determinism(algorithm, retract, tmp_path, monkeypatch):
    cfg = config(algorithm)
    cfg.update(
        num_envs=4, steps=2000, retract=retract, imaging="realistic" if retract else "optimistic"
    )
    if algorithm == "sac":
        cfg["agent"]["gradient_steps"] = 1
    phases = set()
    environments = []

    class TrackedEnv(NeedleInsertionEnv):
        def __init__(self, scenario, spec, *args, **kwargs):
            # Accelerate scripted phases so even an untrained SAC policy sees
            # withdrawal before it can terminate against a workspace boundary.
            spec = replace(
                spec,
                phase=replace(
                    spec.phase,
                    align_timeout_s=spec.control.dt,
                    insert_speed_mps=spec.workspace.insertion_range_m[1] / spec.control.dt,
                    hold_s=spec.control.dt,
                ),
            )
            super().__init__(scenario, spec, *args, **kwargs)
            environments.append(self)

        def step(self, action, insert_gate=None):
            result = super().step(action, insert_gate)
            phases.update(result[-1]["phase"].tolist())
            return result

    monkeypatch.setattr(importlib.import_module("training.train"), "NeedleInsertionEnv", TrackedEnv)
    cfg["evaluation"].update(episodes=2, num_envs=2)
    start = time.perf_counter()
    checkpoint = train(cfg, tmp_path / "first")
    if algorithm == "sac":
        assert time.perf_counter() - start < 20
    assert checkpoint.is_file()
    assert environments[0].retract is retract
    assert environments[0].motion_spec == MotionSpec.imaging(cfg["imaging"])
    assert (NeedleInsertionEnv.RETRACT in phases) is retract
    resolved = yaml.safe_load((tmp_path / "first/config.yaml").read_text())
    assert resolved["retract"] is retract
    assert resolved["imaging"] == cfg["imaging"]
    assert list((tmp_path / "first/logs").glob("events.out.tfevents.*"))
    rows = pd.read_csv(tmp_path / "first/evaluation_no_retract.csv")
    assert len(rows) == 2 and not rows.full_success.any()
    assert set(rows.imaging) == {cfg["imaging"]}
    assert len(pd.read_csv(tmp_path / "first/evaluation_retract.csv")) == 2
    controller = make_controller(f"policy:{checkpoint}", TaskSpec())
    env = environment()
    obs = env._env.history.get().clone()
    assert not controller.uses_gate
    action = controller.act(obs, {})
    torch.testing.assert_close(action, controller.act(obs, {}), rtol=0, atol=0)
    assert action.shape == (4, 3) and torch.isfinite(action).all()
    assert (
        len(
            evaluate(controller, load_scenario(cfg["scenario"]), TaskSpec(), episodes=2, num_envs=2)
        )
        == 2
    )
    first = json.loads((tmp_path / "first/training.json").read_text())["first_losses"]
    # One complete update is enough to compare the first losses against the full run.
    cfg["steps"] = 512
    train(cfg, tmp_path / "repeat")
    repeat = json.loads((tmp_path / "repeat/training.json").read_text())["first_losses"]
    assert first and first == repeat


def test_ppo_first_update_regression(tmp_path):
    """Seed-0 losses captured before T-21 with the unchanged PPO configuration."""
    cfg = config("ppo")
    cfg.update(num_envs=4, steps=512)
    cfg["evaluation"].update(episodes=2, num_envs=2)
    train(cfg, tmp_path)
    losses = json.loads((tmp_path / "training.json").read_text())["first_losses"]
    # Allow small cross-platform floating-point differences in the first-update losses.
    assert losses == pytest.approx(
        {
            "Loss / Policy loss": -0.02738689142279327,
            "Loss / Value loss": 1140.7657737731934,
            "Loss / Entropy loss": -0.0012584303913172334,
        },
        rel=1e-4,
        abs=1e-6,
    )


def test_sac_squashed_density():
    torch.manual_seed(0)
    env = environment()
    policy = make_models(env, TaskSpec(), config("sac"))["policy"]
    observations = env.reset()[0]
    taken = torch.tensor([[0.999999, -0.999999, 0.0]]).expand(4, -1)
    actions, extra = policy.act({"observations": observations, "taken_actions": taken})
    assert actions.abs().le(1).all()
    assert torch.isfinite(extra["log_prob"]).all()
    _, params = policy.compute({"observations": observations})
    distribution = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(params["mean"], extra["log_std"].exp()),
        [torch.distributions.TanhTransform()],
    )
    torch.testing.assert_close(
        extra["log_prob"], distribution.log_prob(taken).sum(-1, keepdim=True)
    )
    extra["log_prob"].sum().backward()
    assert torch.isfinite(policy.head[-1].weight.grad).all()
    # State-dependent scale parameters receive gradients, unlike PPO's vector.
    assert policy.head[-1].weight.grad[3:].abs().sum() > 0
    with torch.no_grad():
        policy.head[-1].weight.zero_()
        policy.head[-1].bias[:3].fill_(100)
    actions, extra = policy.act({"observations": observations})
    assert actions.eq(1).all() and torch.isfinite(extra["log_prob"]).all()
    torch.testing.assert_close(policy.compute({"observations": observations})[0], actions)


def test_configs_only_differ_in_encoder():
    for algorithm in ("ppo", "sac"):
        base = config(algorithm)
        assert base["retract"] is True
        for kind in ENCODER_KINDS:
            if algorithm == "sac" and kind in ("tcn", "cfc"):
                continue
            other = yaml.safe_load(Path(f"training/configs/{algorithm}_{kind}.yaml").read_text())
            assert other.pop("encoder") == kind
            assert other == {k: v for k, v in base.items() if k != "encoder"}


@pytest.mark.parametrize("kind", ENCODER_KINDS)
def test_kalman_encoder_width(kind):
    spec = TaskSpec()
    cfg = yaml.safe_load(Path(f"training/configs/ppo_{kind}.yaml").read_text())
    assert "kalman_input" not in cfg
    kf_path = Path(f"training/configs/ppo_{kind}_kf.yaml")
    if kind != "lstm":
        assert yaml.safe_load(kf_path.read_text()) == {**cfg, "kalman_input": True}
    env = environment()
    inputs = {"observations": env.reset()[0]}
    for enabled in (False, True):
        for model in make_models(env, spec, {**cfg, "kalman_input": enabled}).values():
            observed = []
            hook = model.encoder.register_forward_pre_hook(
                lambda _, args, observed=observed: observed.append(args[0].shape)
            )
            assert torch.isfinite(model.compute(inputs)[0]).all()
            hook.remove()
            assert observed == [(4, 25, 22 if enabled else 13)]


@pytest.mark.parametrize(
    "kind", ["tcn", "cfc", "gru_kf", pytest.param("tcn_rand", marks=pytest.mark.slow)]
)
def test_temporal_ppo_smoke(kind, tmp_path):
    cfg = yaml.safe_load(Path(f"training/configs/ppo_{kind}.yaml").read_text())
    cfg.update(num_envs=4, steps=512)
    cfg["evaluation"].update(episodes=2, num_envs=2, randomize=kind == "tcn_rand")
    start = time.perf_counter()
    checkpoint = train(cfg, tmp_path)
    assert time.perf_counter() - start < 20
    assert checkpoint.is_file()
    losses = json.loads((tmp_path / "training.json").read_text())["first_losses"]
    assert losses and torch.isfinite(torch.tensor(list(losses.values()))).all()
    if kind == "gru_kf":
        resolved = yaml.safe_load((tmp_path / "config.yaml").read_text())
        assert resolved["kalman_params"] == dict(
            dt=TaskSpec().control.dt, process_noise=0.001, measurement_noise=4.225e-7, delay_steps=2
        )
