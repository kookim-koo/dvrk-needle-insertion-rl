"""Device profile values and training/evaluation CLI contracts."""

import json
import sys
from itertools import product

import pandas as pd
import pytest

from analysis import session_a
from common.task_spec import MotionSpec
from evaluation import evaluate as evaluation
from training.train import train


@pytest.mark.parametrize(
    ("name", "noise", "delay", "rate"),
    [
        ("em", (0.0002, 0.00045), (0, 1), (25.0, 25.0)),
        ("us_fast", (0.0007, 0.0011), (3, 4), (15.0, 25.0)),
        ("us_standard", (0.0004, 0.0007), (6, 10), (10.0, 20.0)),
        ("us_3d", (0.0016, 0.0029), (8, 12), (4.0, 8.0)),
    ],
)
def test_device_profile_values(name, noise, delay, rate):
    spec = MotionSpec.imaging(name)
    assert (spec.observation_noise_std_m, spec.delay_steps, spec.frame_rate_hz) == (
        noise,
        delay,
        rate,
    )


def test_us_3d_rejected_for_training(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["session_a", "--imaging", "us_3d", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="us_3d is evaluation-only"):
        session_a.main()
    config = {"imaging": "us_3d", "num_envs": 1, "steps": 1, "torch_threads": 1}
    with pytest.raises(ValueError, match="us_3d is evaluation-only"):
        train(config, tmp_path)


def test_session_device_evaluation_selection(tmp_path, monkeypatch):
    trained, evaluated = [], []

    def fake_train(config, out, seed, device):
        trained.append((config["imaging"], config["steps"], device))
        return out / "policy.pt"

    def fake_evaluate(controller, *args, imaging, condition, retract, **kwargs):
        evaluated.append((controller, imaging, condition, retract))
        return pd.DataFrame({"imaging": [imaging]})

    monkeypatch.setattr(session_a, "train", fake_train)
    monkeypatch.setattr(session_a, "evaluate", fake_evaluate)
    monkeypatch.setattr(session_a, "export_onnx", lambda checkpoint, out, **kwargs: out)
    monkeypatch.setattr(session_a, "check_equivalence", lambda *args, **kwargs: {})
    monkeypatch.setattr(session_a, "summarize_runs", lambda root: "")
    argv = [
        "session_a",
        "--dry-run",
        "--combo",
        "ppo_mlp",
        "--out",
        str(tmp_path),
        "--imaging",
        "em",
        "--eval-imaging",
        "em,us_3d",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    session_a.main()
    session_a.main()

    assert trained == [("em", 16, "cpu")]
    policy = tmp_path / "ppo_mlp_em_seed0" / "policy.pt"
    controllers = (f"policy:{policy}", "oracle", "pid", "pid_kalman", "gating")
    assert evaluated == [
        (controller, imaging, condition, retract)
        for controller, retract, imaging, condition in product(
            controllers, (True, False), ("em", "us_3d"), evaluation.CONDITIONS
        )
    ]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["imaging"] == ["em"]
    assert manifest["eval_imaging"] == ["em", "us_3d"]

    argv[-1] = "em"
    with pytest.raises(ValueError, match="Output settings differ"):
        session_a.main()


@pytest.mark.parametrize("profile", MotionSpec.ALL_IMAGING)
def test_evaluation_cli_accepts_profile(profile, tmp_path, monkeypatch):
    def fake_evaluate(*args, imaging, **kwargs):
        return pd.DataFrame({"imaging": [imaging]})

    out = tmp_path / "evaluation.csv"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--imaging", profile, "--out", str(out)])
    monkeypatch.setattr(evaluation, "evaluate", fake_evaluate)
    monkeypatch.setattr(evaluation, "summarize", lambda rows: rows)
    evaluation.main()
    assert pd.read_csv(out)["imaging"].tolist() == [profile]
