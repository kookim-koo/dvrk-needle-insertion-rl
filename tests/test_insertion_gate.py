"""Learned gate training and inference contracts on CPU."""

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from common.scenario import load_scenario
from common.task_spec import TaskSpec
from evaluation.onnx_controller import OnnxController
from export.check_equivalence import check_equivalence
from export.export_onnx import export_onnx
from light_env.needle_env import NeedleInsertionEnv
from training.env_wrapper import NeedleWrapper
from training.models import make_models
from training.policy_controller import PolicyController
from training.train import train


def config(gated=True, *, slow=False):
    name = "ppo_gru_gated_slow" if slow else "ppo_gru_gated" if gated else "ppo_gru"
    return yaml.safe_load(Path(f"training/configs/{name}.yaml").read_text())


def environment(spec, gated=False, **gate_settings):
    return NeedleWrapper(
        NeedleInsertionEnv(load_scenario(config()["scenario"]), spec, 2, seed=0),
        gated=gated,
        **gate_settings,
    )


@pytest.mark.parametrize("gated", [None, False, True])
def test_action_width(gated):
    torch.set_num_threads(1)
    spec = TaskSpec()
    cfg = config(bool(gated))
    if gated is not None:
        cfg["gated"] = gated
    env = environment(spec, bool(gated))
    policy = make_models(env, spec, cfg)["policy"]
    width = 4 if gated else 3
    assert env.action_space.shape == (width,)
    assert policy.compute({"observations": env.reset()[0]})[0].shape == (2, width)
    assert spec.control.action_dim == 3


def test_gate_endpoints():
    spec = TaskSpec()
    wrapper = environment(spec, gated=True)
    env = wrapper._env
    env.phase[:] = env.INSERT
    actions = torch.zeros(2, 4)
    actions[:, -1] = torch.tensor([-1.0, 1.0])
    for step in range(1, 4):
        wrapper.step(actions)
        torch.testing.assert_close(env.progress[0], torch.tensor(0.0))
        torch.testing.assert_close(
            env.progress[1],
            step * spec.control.dt * spec.phase.gated_insert_speed_mps / env.depth_m[1],
        )


def test_default_gate_is_bit_identical():
    wrapper = environment(TaskSpec(), gated=True)
    actions = torch.tensor([[0.0, 0.0, 0.0, -0.37], [0.0, 0.0, 0.0, 1.1]])
    legacy_gate = (actions[:, -1].clamp(-1, 1) + 1) / 2
    with patch.object(wrapper._env, "step", wraps=wrapper._env.step) as step:
        wrapper.step(actions)
    assert torch.equal(step.call_args.args[1].view(torch.int32), legacy_gate.view(torch.int32))


def test_capped_insert_speed():
    spec = TaskSpec()
    speed = config(slow=True)["gate_max_speed_mps"]
    assert speed == 0.006
    wrapper = environment(spec, gated=True, gate_max_speed_mps=speed)
    env = wrapper._env
    env.phase[:] = env.INSERT
    actions = torch.zeros(2, 4)
    actions[0, -1] = 1.0
    for step in range(1, 4):
        wrapper.step(actions)
        torch.testing.assert_close(
            env.progress * env.depth_m, step * spec.control.dt * torch.tensor([0.006, 0.003])
        )


@pytest.mark.parametrize("slow", [False, True])
def test_gated_time_cost(slow):
    spec = TaskSpec()
    cost = config(slow=slow).get("gate_time_cost")
    default = environment(spec, gate_time_cost=cost)
    gated = environment(spec, gated=True, gate_time_cost=cost)
    baseline = default.step(torch.zeros(2, 3))[1]
    # Both environments start identically in ALIGN, where the gate cannot affect progress.
    charged = gated.step(torch.zeros(2, 4))[1]
    torch.testing.assert_close(
        baseline - charged, torch.full_like(baseline, 0.01 if slow else spec.reward.gated_time_cost)
    )


@pytest.mark.parametrize("slow", [False, True])
def test_gated_checkpoint_and_onnx(tmp_path, slow):
    torch.set_num_threads(1)
    spec = TaskSpec()
    cfg = config(slow=slow)
    env = environment(spec, gated=True)
    policy = make_models(env, spec, cfg)["policy"]
    with torch.no_grad():
        policy.head[-1].bias[0] = 2
        policy.head[-1].weight[-1].zero_()
        policy.head[-1].bias[-1] = 0.6
    checkpoint = tmp_path / "policy.pt"
    torch.save({"policy": policy.state_dict()}, checkpoint)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    controller = PolicyController(str(checkpoint), spec)
    assert controller.uses_gate
    obs = env._env.history.get()
    action, gate = controller.act(obs, {})
    assert action.shape == (2, 3) and gate.shape == (2,)
    assert action.abs().le(1).all()
    speed = cfg.get("gate_max_speed_mps", spec.phase.gated_insert_speed_mps)
    torch.testing.assert_close(
        gate, torch.full((2,), 0.8 * speed / spec.phase.gated_insert_speed_mps)
    )
    onnx = export_onnx(checkpoint, tmp_path / "policy.onnx", spec)
    runtime = OnnxController(str(onnx), spec)
    assert runtime.uses_gate
    assert runtime.raw_action(obs).shape == (2, 4)
    torch.testing.assert_close(runtime.act(obs, {})[1], gate)
    assert max(check_equivalence(checkpoint, onnx, spec).values()) <= spec.onnx_action_atol
    if slow:
        metadata_path = onnx.with_suffix(".onnx.json")
        metadata = json.loads(metadata_path.read_text())
        assert metadata.pop("gate_max_speed_mps") == speed
        metadata_path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="ONNX equivalence failed"):
            check_equivalence(checkpoint, onnx, spec)


def test_gated_smoke_train(tmp_path):
    cfg = config(slow=True)
    cfg.update(num_envs=2, steps=256)
    cfg["evaluation"].update(episodes=2, num_envs=2)
    start = time.perf_counter()
    checkpoint = train(cfg, tmp_path)
    assert time.perf_counter() - start < 20
    assert checkpoint.is_file()
    assert json.loads((tmp_path / "training.json").read_text())["first_losses"]
    assert (tmp_path / "evaluation_retract.csv").is_file()
