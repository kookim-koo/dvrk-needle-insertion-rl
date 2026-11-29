"""Portable export contracts using freshly initialized CPU policies."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import pandas as pd
import pytest
import torch
import yaml

from common.networks import ENCODER_KINDS
from common.observation import OBS_LAYOUT
from common.scenario import load_scenario
from common.task_spec import TaskSpec, spec_hash
from evaluation.controller import make_controller
from evaluation.evaluate import evaluate
from export.check_equivalence import check_equivalence
from export.export_onnx import export_onnx
from training.models import Policy
from training.policy_controller import _PolicySpaces


@pytest.mark.parametrize(
    ("kind", "algorithm", "suffix"),
    [(kind, "ppo", "") for kind in ENCODER_KINDS]
    + [(kind, "sac", "") for kind in ENCODER_KINDS if kind not in ("tcn", "cfc")]
    + [("gru", "ppo", "_priv"), ("gru", "ppo", "_kf")],
)
def test_export(kind, algorithm, suffix, tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    spec = TaskSpec()
    config = yaml.safe_load(Path(f"training/configs/{algorithm}_{kind}{suffix}.yaml").read_text())
    if suffix == "_kf":
        config["kalman_params"] = dict(
            dt=spec.control.dt, process_noise=0.001, measurement_noise=8.1e-7, delay_steps=4
        )
    policy = Policy(_PolicySpaces(torch.device("cpu"), spec), spec, config)
    # Exercise clipping in the exported graph as well as ordinary policy outputs.
    with torch.no_grad():
        policy.head[-1].bias[0] = 2
    checkpoint = tmp_path / "policy.pt"
    torch.save({"policy": policy.state_dict()}, checkpoint)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    out = export_onnx(checkpoint, tmp_path / "policy.onnx")
    graph = onnx.load(out)
    onnx.checker.check_model(graph)
    assert graph.opset_import[0].version == 17
    assert [item.name for item in graph.graph.input] == ["history"]
    assert graph.graph.output[0].name == "action"
    assert graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "N"
    assert [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim[1:]] == [25, 13]
    metadata = json.loads(Path(str(out) + ".json").read_text())
    if suffix == "_kf":
        assert metadata["kalman_input"] is True
        assert metadata["kalman_params"] == config["kalman_params"]
    else:
        assert "kalman_input" not in metadata
    assert metadata["encoder"] == kind and metadata["algorithm"] == algorithm
    assert metadata["OBS_LAYOUT"] == {k: [v.start, v.stop] for k, v in OBS_LAYOUT.items()}
    for key in ("pos_scale_m", "vel_scale_mps", "step_limit_m", "history_len", "dt"):
        assert metadata[key] == getattr(spec.control, key)
    data = asdict(spec)
    if kind not in ("tcn", "cfc"):
        for key in ("tcn_channels", "tcn_kernel_size", "tcn_dilations", "cfc_hidden_size"):
            del data["encoder"][key]
    expected_hash = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert metadata["spec_hash"] == spec_hash(spec, kind) == expected_hash
    result = check_equivalence(checkpoint, out, spec)
    assert max(result.values()) <= spec.onnx_action_atol
    runtime = make_controller(f"onnx:{out}", spec)
    reference = make_controller(f"policy:{checkpoint}", spec)
    for n in (1, 7):
        history = torch.randn(n, 25, 13, generator=torch.Generator().manual_seed(n))
        actual = runtime.act(history, {})
        assert actual.shape == (n, 3) and actual.dtype == torch.float32
        assert actual.abs().max() <= 1
        torch.testing.assert_close(
            actual, reference.act(history, {}).clamp(-1, 1), atol=1e-5, rtol=0
        )
    mismatch = replace(spec, control=replace(spec.control, dt=0.02))
    with pytest.raises(ValueError, match="TaskSpec hash mismatch"):
        make_controller(f"onnx:{out}", mismatch)
    # The environment clips policy actions too, so both prefixes yield the same metrics.
    scenario = load_scenario(config["scenario"])
    rows = [
        evaluate(name, scenario, spec, episodes=5, num_envs=5, seed=3)
        for name in (f"policy:{checkpoint}", f"onnx:{out}")
    ]
    pd.testing.assert_frame_equal(
        rows[0].drop(columns="controller"),
        rows[1].drop(columns="controller"),
        # Float32 metrics near 100 mm differ in the last bits across CPUs (seen for CfC on
        # Linux CI: 79.53125 vs 79.531334 mm), so allow float32 relative rounding.
        atol=1e-5,
        rtol=1e-5,
    )
    assert np.array_equal(rows[0].success, rows[1].success)


@pytest.mark.parametrize("factor", [0.5, 1.5])
def test_check_equivalence_uses_spec_tolerance(factor, monkeypatch):
    class CustomSpec(TaskSpec):
        onnx_action_atol = TaskSpec.onnx_action_atol / 4

    spec = CustomSpec()
    action_diff = factor * spec.onnx_action_atol
    for name, value in (("PolicyController", 0.0), ("OnnxController", action_diff)):
        controller = Mock()
        controller.act.side_effect = lambda history, _, value=value: history.new_full(
            (history.shape[0], spec.control.action_dim), value
        )
        monkeypatch.setattr(f"export.check_equivalence.{name}", Mock(return_value=controller))

    checkpoint, onnx_path = Path("policy.pt"), Path("policy.onnx")
    if factor > 1:
        with pytest.raises(ValueError, match=rf"tolerance {spec.onnx_action_atol:g}"):
            check_equivalence(checkpoint, onnx_path, spec)
    else:
        result = check_equivalence(checkpoint, onnx_path, spec)
        assert max(result.values()) == pytest.approx(action_diff)


def test_spec_hash_stability_and_field_change():
    spec = TaskSpec()
    assert spec_hash(spec) == spec_hash(TaskSpec())
    changed = replace(spec, control=replace(spec.control, dt=0.02))
    assert spec_hash(changed) != spec_hash(spec)
