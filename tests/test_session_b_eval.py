"""Session B evaluation and orchestration run with fake Isaac modules."""

import shutil
import subprocess
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from cloud.session_b import evaluate_isaac
from common.task_spec import SessionCDSpec
from evaluation.evaluate import COLUMNS


def test_evaluation_comparison_and_launch_order(tmp_path, monkeypatch):
    light, out = tmp_path / "light", tmp_path / "isaac"
    matrix = SessionCDSpec()
    combos = [f"{combo}_us_fast" for combo in matrix.combos]
    runs = [f"{combo}_seed0" for combo in combos]
    for combo, run in zip(combos, runs, strict=True):
        policy = light / combo / run / "policy.pt"
        policy.parent.mkdir(parents=True)
        policy.touch()
        shutil.copyfile("training/configs/ppo_mlp.yaml", policy.with_name("config.yaml"))
    check = tmp_path / "check.json"
    check.write_text('{"passed": true, "target_tip": {"mean_error_mm": 0.25}}')
    light_columns = [*COLUMNS, "training_imaging"]
    rows = pd.DataFrame(
        [[0, True, 1, 2, 4], [0, True, 3, 4, 6], [1, False, 6, 9, 9]],
        columns=["seed", "full_success", "target_error_mm", "damage_mm", "time_s"],
    )
    sources = {
        "oracle": light / combos[0] / "oracle",
        "pid_kalman": light / combos[0] / "pid_kalman",
        **{combo: light / combo / run for combo, run in zip(combos, runs, strict=True)},
    }
    for controller, directory in sources.items():
        for imaging in matrix.evaluation_profiles:
            path = directory / "evaluations/retract" / f"{imaging}_train.csv"
            source = rows.assign(controller=controller, imaging=imaging, training_imaging="us_fast")
            evaluate_isaac.write_csv(source.reindex(columns=light_columns), path)

    events = []
    fake_task = ModuleType("isaac_task.needle_task")

    def launch(**kwargs):
        events.append("launch")
        return SimpleNamespace(app=SimpleNamespace(close=lambda: events.append("app.close")))

    def resolve(name):
        if name != "EvaluationAdapter":
            raise AttributeError(name)
        assert events[0] == "launch"
        return lambda task: SimpleNamespace(factory=task)

    fake_task.__getattr__ = resolve
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=launch))
    monkeypatch.setitem(sys.modules, fake_task.__name__, fake_task)

    @contextmanager
    def task(args, *, num_envs, seed, scenario, app_running):
        assert app_running and events[0] == "launch"
        events.append((seed, num_envs))
        yield SimpleNamespace(device="cpu", seed=seed)

    def evaluate(controller, scenario, spec, episodes, num_envs, seed, **kwargs):
        assert kwargs["retract"] and kwargs["env_factory"].seed == seed
        assert episodes == num_envs == (2 if seed == 0 else 1)
        result = rows[rows.seed == seed].assign(
            full_success=False,
            target_error_mm=8,
            damage_mm=10,
            time_s=12,
            imaging=kwargs["imaging"],
        )
        return result.reindex(columns=COLUMNS)

    monkeypatch.setattr(evaluate_isaac, "open_task", task)
    monkeypatch.setattr(evaluate_isaac, "evaluate", evaluate)
    monkeypatch.setenv("LIGHT_OUT", str(light))
    args = ["--out", out, "--check", check, "--calibration", "unused"]
    args = list(map(str, args))
    evaluate_isaac.main(args)
    count = len(sources) * len(matrix.evaluation_profiles)
    assert events == ["launch", *([(0, 2), (1, 1)] * count), "app.close"]
    evaluate_isaac.main(args)
    assert events.count("launch") == 1
    table = pd.read_csv(out / "comparison.csv")
    expected_metrics = ["full_success", "target_error_mm", "damage_mm", "time_s"]
    metrics = [f"{sim}_{metric}" for sim in ("light", "isaac") for metric in expected_metrics]
    assert list(table) == ["controller", "imaging", *metrics, "isaac_drive_tracking_error_mm"]
    assert len(table) == count
    assert set(table.imaging) == set(matrix.evaluation_profiles)
    assert table.iloc[0, 2:].tolist() == [0.5, 4, 6, 7, 0, 8, 10, 12, 0.25]
    assert " | ".join(table.columns) in (out / "comparison.md").read_text()
    raw = pd.read_csv(out / runs[0] / "evaluations/retract/us_fast_train.csv")
    assert raw.columns.tolist() == [*light_columns, "simulator"]
    assert raw["simulator"].tolist() == ["isaac"] * 3


def test_run_all_resumes_after_failure(tmp_path, monkeypatch):
    scripts = tmp_path / "cloud/session_b"
    scripts.mkdir(parents=True)
    shutil.copyfile("cloud/session_b/run_all.sh", scripts / "run_all.sh")
    py = tmp_path / "outputs/session_b/venv/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/bash\necho "$2" >> steps\n[[ "$2" != *visual_check || -f retry ]]\n')
    py.chmod(0o755)
    (scripts / "setup.sh").write_text("echo setup >> steps\n")
    for key in ("PSM_URDF", "TOOL_LINK", "DVRK_MODEL_SHARE"):
        monkeypatch.setenv(key, "unused")
    command = ["bash", str(scripts / "run_all.sh")]
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(command, check=True)
    assert not (tmp_path / "outputs/session_b.tar.gz").exists()
    (tmp_path / "retry").touch()
    out = py.parents[2]
    (out / "psm.usd").touch()
    (out / "meshes").mkdir()
    (out / "meshes/mesh.stl").touch()
    (out / "versions.json").touch()
    for _ in range(2):
        subprocess.run(command, check=True)
    modules = "convert_psm check_psm visual_check visual_check evaluate_isaac throughput".split()
    assert (tmp_path / "steps").read_text().splitlines() == [
        "setup",
        "analysis.psm_calibration",
        *(f"cloud.session_b.{module}" for module in modules),
    ]
    archive = subprocess.check_output(["tar", "-tf", str(out.with_suffix(".tar.gz"))], text=True)
    assert archive.splitlines() == ["session_b/", "session_b/versions.json"]
