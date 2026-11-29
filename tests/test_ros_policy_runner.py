"""Exercise CPU inference and metadata validation with a real repository export."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from needle_assist_ros.logic.policy_runner import PolicyRunner

from common.task_spec import TaskSpec
from export.export_onnx import export_onnx
from training.models import Policy
from training.policy_controller import _PolicySpaces


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "gated"])
def exported_policy(tmp_path_factory, request):
    folder = tmp_path_factory.mktemp("ros_policy")
    spec = TaskSpec()
    config = yaml.safe_load(Path("training/configs/ppo_mlp.yaml").read_text())
    config.update(head_width=8, gated=request.param)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        policy = Policy(_PolicySpaces(torch.device("cpu"), spec), spec, config).eval()
        with torch.no_grad():
            policy.head[-1].bias[:2] = 2
    checkpoint = folder / "policy.pt"
    torch.save({"policy": policy.state_dict()}, checkpoint)
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    return export_onnx(checkpoint, folder / "policy.onnx"), policy


def test_policy_action_matches_torch(exported_policy):
    path, policy = exported_policy
    runner = PolicyRunner(path)
    control = TaskSpec().control
    histories = torch.randn(
        10, control.history_len, control.obs_dim, generator=torch.Generator().manual_seed(42)
    )
    with torch.no_grad():
        actions = policy.compute({"observations": histories.flatten(1)})[0][:, : control.action_dim]
        actions = actions.clamp(-1, 1)
        assert torch.all(actions.norm(dim=1) > 1)
        expected = actions / actions.norm(dim=1, keepdim=True).clamp_min(1)
    actual = np.stack([runner.act(history.numpy()) for history in histories])
    assert actual.shape == (len(histories), control.action_dim)
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("key", ["spec_hash", "OBS_LAYOUT"])
def test_rejects_incompatible_sidecar(exported_policy, tmp_path, key):
    path, _ = exported_policy
    metadata = json.loads(path.with_suffix(".onnx.json").read_text())
    metadata[key] = "wrong" if key == "spec_hash" else {}
    (tmp_path / "policy.onnx.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="TaskSpec hash mismatch" if key == "spec_hash" else key):
        PolicyRunner(tmp_path / path.name)
