"""Session aggregation, shell syntax, bundle and CPU pipeline contracts."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from analysis.summarize_runs import METRICS, summarize_runs


@pytest.mark.parametrize("imaging", ["optimistic", "realistic", "degraded"])
def test_summary_seed_weighting_and_modes(tmp_path, imaging):
    for mode in ("retract", "no_retract"):
        for seed, values in enumerate(([0, 0, 0], [1])):
            path = tmp_path / f"ppo_mlp_seed{seed}" / "evaluations" / mode
            path.mkdir(parents=True)
            pd.DataFrame(
                {
                    "controller": "ppo_mlp",
                    "imaging": imaging,
                    "training_imaging": "realistic",
                    "condition": "train",
                    "seed": seed,
                    **{metric: values for metric in METRICS},
                }
            ).to_csv(path / "train.csv", index=False)
        path = tmp_path / "oracle" / "evaluations" / mode
        path.mkdir(parents=True)
        pd.DataFrame(
            {
                "controller": ["oracle"],
                "imaging": [imaging],
                "training_imaging": ["baseline"],
                "condition": ["train"],
                "seed": [0],
                **{metric: [1] for metric in METRICS},
            }
        ).to_csv(path / "train.csv", index=False)
    text = summarize_runs(tmp_path)
    assert "PRIMARY retract" in text and "REFERENCE no_retract" in text
    table = pd.read_csv(tmp_path / f"summary_retract_{imaging}_train.csv", index_col=[0, 1])
    assert table.loc[("ppo_mlp", "realistic"), "success"] == "0.5000 ± 0.7071"
    assert table.loc[("oracle", "baseline"), "full_success"] == "1.0000 ± 0.0000"


def test_shell_scripts():
    for script in Path("cloud/session_a").glob("*.sh"):
        subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.slow
def test_tiny_combo(tmp_path):
    command = [
        "bash",
        "cloud/session_a/run_all.sh",
        "--dry-run",
        "--device",
        "cpu",
        "--combo",
        "ppo_mlp",
        "--out",
        str(tmp_path),
    ]
    env = {**os.environ, "PYTHON": sys.executable}
    subprocess.run(command, env=env, check=True, capture_output=True, timeout=180)
    run = tmp_path / "ppo_mlp_optimistic_seed0"
    for filename in (
        "policy.pt",
        "policy.onnx",
        "policy.onnx.json",
        "equivalence.json",
        "training.json",
        "export.done",
    ):
        assert (run / filename).is_file()
    assert list((run / "logs").glob("events.out.tfevents.*"))
    assert len(list(tmp_path.glob("*/evaluations/*/*.csv"))) == 150
    assert len(list(tmp_path.glob("summary_*.csv"))) == 30
    table = pd.read_csv(tmp_path / "summary_retract_optimistic_train.csv")
    assert len(table) == 5
    before = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*/evaluations/*/*.csv")}
    subprocess.run(command, env=env, check=True, capture_output=True, timeout=30)
    assert before == {p: p.stat().st_mtime_ns for p in before}


@pytest.mark.parametrize("selection", ["sac_mlp", "ppo_mlp,sac_mlp"])
def test_only_selection(selection, tmp_path, monkeypatch):
    from analysis import session_a

    trained, evaluated, exported = [], [], []
    coverage = set()

    def train(config, out, seed, device):
        trained.append(out.name)
        return out / "policy.pt"

    def evaluate(controller, *args, **kwargs):
        evaluated.append(controller)
        coverage.add((kwargs["imaging"], kwargs["condition"], kwargs["retract"]))
        return pd.DataFrame({"controller": [controller]})

    monkeypatch.setattr(session_a, "train", train)
    monkeypatch.setattr(session_a, "evaluate", evaluate)
    monkeypatch.setattr(
        session_a, "export_onnx", lambda checkpoint, out, **kwargs: exported.append(out)
    )
    monkeypatch.setattr(session_a, "check_equivalence", lambda *args, **kwargs: {})
    monkeypatch.setattr(session_a, "summarize_runs", lambda root: "")
    argv = ["session_a", "--only", selection, "--imaging", "optimistic,realistic"]
    argv += ["--device", "cpu", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    session_a.main()
    profiles = ("optimistic", "realistic")
    expected = {f"{name}_{p}_seed0" for name in selection.split(",") for p in profiles}
    assert len(coverage) == 30
    assert set(trained) == expected
    assert {path.parent.name for path in exported} == expected
    policies = [name for name in evaluated if name.startswith("policy:")]
    assert len(policies) == 30 * len(expected)
    assert {Path(name.removeprefix("policy:")).parent.name for name in policies} == expected
    for baseline in ("oracle", "pid", "pid_kalman", "gating"):
        assert evaluated.count(baseline) == 30


def test_resume_with_different_combo_selection(tmp_path, monkeypatch):
    from analysis import session_a

    configs = tmp_path / "training/configs"
    configs.mkdir(parents=True)
    for name in ("ppo_mlp", "sac_mlp"):
        source = Path("training/configs") / f"{name}.yaml"
        (configs / source.name).write_text(source.read_text())
    (tmp_path / "scenarios").symlink_to(Path("scenarios").resolve(), target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    trained = []

    def train(config, out, seed, device):
        trained.append(out.name)
        return out / "policy.pt"

    monkeypatch.setattr(session_a, "train", train)
    monkeypatch.setattr(
        session_a, "evaluate", lambda *args, **kwargs: pd.DataFrame({"success": [True]})
    )
    monkeypatch.setattr(session_a, "export_onnx", lambda checkpoint, out, **kwargs: out)
    monkeypatch.setattr(session_a, "check_equivalence", lambda *args, **kwargs: {})
    monkeypatch.setattr(session_a, "summarize_runs", lambda root: "")

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["session_a", "--device", "cpu", *options])
        session_a.main()

    run("--only", "ppo_mlp")
    run("--combo", "sac_mlp")
    run("--only", "sac_mlp,ppo_mlp")
    assert trained == ["ppo_mlp_optimistic_seed0", "sac_mlp_optimistic_seed0"]
    with pytest.raises(ValueError, match="Output settings differ"):
        run("--combo", "sac_mlp", "--seeds", "2")
    source = configs / "ppo_mlp.yaml"
    source.write_text(source.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="Output settings differ"):
        run("--combo", "ppo_mlp")


@pytest.mark.parametrize("selection", ["unknown", "ppo_mlp,unknown", ""])
def test_only_rejects_unknown_names(selection, tmp_path, monkeypatch):
    from analysis import session_a

    monkeypatch.setattr(sys, "argv", ["session_a", "--only", selection, "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="Unknown combos"):
        session_a.main()
