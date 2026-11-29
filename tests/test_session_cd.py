import json
import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cloud.session_b import record_isaac
from cloud.session_cd import train_isaac as runner
from common.task_spec import MotionSpec, SessionCDSpec, TaskSpec


def test_jobs(tmp_path):
    jobs = runner.jobs(tmp_path, SessionCDSpec())
    assert len(jobs) == len({job.out for job in jobs}) == 9
    assert {(job.combo, job.imaging, job.seed) for job in jobs} == {
        (combo, "us_fast", seed)
        for combo in ("ppo_mlp", "ppo_tcn", "ppo_tcn_kf")
        for seed in range(3)
    }


@pytest.mark.parametrize("has_evaluation", [True, False])
def test_resume(tmp_path, monkeypatch, has_evaluation):
    job = runner.jobs(tmp_path, SessionCDSpec())[0]
    job.out.mkdir()
    for name in ("trained.done", "export.done"):
        (job.out / name).touch()
    if has_evaluation:
        (job.out / "evaluation.csv").touch()
    step, export = Mock(), Mock()
    monkeypatch.setattr(runner, "subprocess_step", step)
    monkeypatch.setattr(runner, "export_job", export)
    args = SimpleNamespace()
    runner.run_job(args, job)
    export.assert_not_called()
    if has_evaluation:
        step.assert_not_called()
    else:
        step.assert_called_once_with(args, job, "--evaluate")


def test_export_uses_training_imaging(tmp_path, monkeypatch):
    job = runner.jobs(tmp_path, SessionCDSpec())[1]
    job.out.mkdir()
    checkpoint = job.out / "policy.pt"
    onnx = job.out / "policy.onnx"
    spec = replace(TaskSpec(), motion=MotionSpec.imaging(job.imaging))
    metrics = {"random_max_abs_diff": 0.0, "episode_max_abs_diff": 0.0}
    export = Mock(return_value=onnx)
    equivalence = Mock(return_value=metrics)
    monkeypatch.setattr("export.export_onnx.export_onnx", export)
    monkeypatch.setattr("export.check_equivalence.check_equivalence", equivalence)

    runner.export_job(job)

    export.assert_called_once_with(checkpoint, onnx, spec=spec)
    equivalence.assert_called_once_with(checkpoint, onnx, spec=spec, seed=job.seed)
    assert json.loads((job.out / "equivalence.json").read_text()) == metrics


def test_estimate():
    spec = replace(SessionCDSpec(), num_envs=32, steps_scale=0.5)
    # 1M transitions rounds to 489 full rollouts of 32 * 64 transitions per job.
    assert runner.projected_seconds(2048, spec) == 489 * 9


def test_import_without_isaac():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for module in ("isaaclab", "isaacsim", "isaac_task.needle_task", "skrl.envs.wrappers.torch"):
    sys.modules[module] = None
import cloud.session_cd.train_isaac
""",
        ],
        check=True,
    )


def test_shell_syntax():
    subprocess.run(["bash", "-n", "cloud/session_cd/run_all.sh"], check=True)


@pytest.mark.parametrize("liver", [False, True])
def test_reset_matrix_evaluation(tmp_path, monkeypatch, liver):
    from contextlib import nullcontext

    import pandas as pd

    from cloud.session_b import evaluate_isaac
    from common.task_spec import SessionLiverSpec, SessionRandSpec

    settings = SessionLiverSpec() if liver else SessionRandSpec()
    table = object()
    monkeypatch.setattr(runner.LiverTable, "load", lambda path: table)
    jobs = runner.jobs(tmp_path, settings)
    assert {(job.combo, job.imaging, job.seed) for job in jobs} == {
        ("ppo_tcn_liver" if liver else "ppo_tcn_rand", profile, seed)
        for profile in ("us_fast", "em")
        for seed in range(3)
    }
    calls = Mock(side_effect=lambda *args, **kwargs: pd.DataFrame({"imaging": args[3]}))
    monkeypatch.setattr(runner, "launch_isaac", nullcontext)
    monkeypatch.setattr(evaluate_isaac, "evaluate_profiles", calls)
    job = jobs[0]
    job.out.mkdir()
    (job.out / "config.yaml").write_text(json.dumps(runner.job_config(job, settings, True)))
    baseline = replace(job, combo="pid_kalman", out=tmp_path / "baseline")
    for candidate, modes in ((job, [False, True]), (baseline, [True])):
        calls.reset_mock()
        args = SimpleNamespace(rand=not liver, liver_table=tmp_path / "table.npz", smoke=True)
        runner.evaluate_job(args, candidate, settings)
        for mode, call in zip(modes, calls.call_args_list, strict=True):
            assert call.kwargs["randomize"] is (mode and not liver)
            assert call.kwargs.get("liver_table") is (table if mode and liver else None)
        rows = pd.read_csv(candidate.out / "evaluation.csv")
        assert rows.astype({"randomized": str}).groupby("randomized").size().to_dict() == {
            str("liver" if mode and liver else mode): len(settings.evaluation_profiles)
            for mode in modes
        }


@pytest.mark.parametrize("main", [runner.main, record_isaac.main])
def test_liver_cli_requires_table(main, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--calibration", "unused", "--liver"])
    assert error.value.code == 2
    assert "--liver requires --liver-table" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["LIVER_TABLE", "LIVER_MESH"])
def test_shell_requires_liver_paths_before_setup(missing):
    env = dict(os.environ, LIVER_TABLE="table.npz", LIVER_MESH="mesh.stl")
    del env[missing]
    result = subprocess.run(
        ["bash", "cloud/session_cd/run_all.sh", "--liver"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert f"Set {missing}" in result.stderr
