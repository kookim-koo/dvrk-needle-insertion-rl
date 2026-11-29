"""Batch 13 job selection, subprocess resume, archive and notebook contracts."""

import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

from analysis.batch_runner import main, select_jobs


def test_job_sets():
    profiles = ("em", "us_fast", "us_standard")
    mac = set(select_jobs("mac"))
    colab = set(select_jobs("colab"))
    assert mac == set(
        product(
            ("ppo_mlp", "ppo_mlp_kf", "ppo_gru", "ppo_gru_kf", "ppo_cfc", "ppo_cfc_kf"), profiles
        )
    )
    assert colab == set(
        product(("ppo_tcn", "ppo_tcn_kf", "ppo_transformer", "ppo_transformer_kf"), profiles)
    )
    assert mac.isdisjoint(colab)
    assert mac | colab == set(select_jobs("all"))
    assert len(select_jobs("all")) == 30
    assert all(Path(f"training/configs/{combo}.yaml").is_file() for combo, _ in mac | colab)


def test_parallel_failure_and_resume(tmp_path, monkeypatch, capsys):
    jobs = "ppo_mlp:em,ppo_gru:us_fast"
    root = tmp_path / "outputs"
    fake = tmp_path / "analysis"
    fake.mkdir()
    (fake / "__init__.py").touch()
    (fake / "session_a.py").write_text(
        """
import argparse
import time
from pathlib import Path

parser = argparse.ArgumentParser()
for option in ("only", "imaging", "eval-imaging", "seeds", "device"):
    parser.add_argument(f"--{option}", required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
assert (args.eval_imaging, args.seeds, args.device) == ("em,us_fast,us_standard,us_3d", "1", "cpu")
assert args.out.name == f"{args.only}_{args.imaging}"
start = args.out / "started"
retried = start.exists()
start.touch()
deadline = time.monotonic() + 5
while len(list(args.out.parent.glob("*/started"))) < 2:
    if time.monotonic() >= deadline:
        raise RuntimeError("Jobs did not overlap")
    time.sleep(0.01)
print(args.out.name, flush=True)
seed = args.out / f"{args.out.name}_seed0"
seed.mkdir(exist_ok=True)
(seed / "trained.done").touch()
(seed / "export.done").touch()
raise SystemExit(7 if args.only == "ppo_gru" and not retried else 0)
"""
    )
    selection = select_jobs(jobs)
    monkeypatch.chdir(tmp_path)
    configs = Path("training/configs")
    configs.mkdir(parents=True)
    for combo, _ in selection:
        (configs / f"{combo}.yaml").touch()
    options = ["--jobs", jobs, "--workers", "2", "--root", str(root)]

    assert main(options) == 1
    first = capsys.readouterr()
    good = root / "ppo_mlp_em/ppo_mlp_em_seed0/run.log"
    bad = root / "ppo_gru_us_fast/ppo_gru_us_fast_seed0/run.log"
    assert "Finished ppo_mlp_em" in first.out
    assert f"Failed ppo_gru_us_fast: exit 7 (log: {bad})" in first.err
    assert "ppo_mlp_em" in good.read_text()
    assert "ppo_gru_us_fast" in bad.read_text()

    before = good.read_bytes()
    assert main(options) == 0
    assert "Skipped ppo_mlp_em" in capsys.readouterr().out
    assert good.read_bytes() == before
    assert "Session A exit code 0" in bad.read_text()


def test_archive_contents(tmp_path):
    job = Path("ppo_mlp_em")
    seed = job / "ppo_mlp_em_seed0"
    expected = {
        job / "summary.md",
        job / "summary_retract_em_train.csv",
        job / "oracle/evaluations/retract/em_train.csv",
        seed / "evaluations/retract/em_train.csv",
        seed / "summary_retract.csv",
        seed / "evaluation_retract.csv",
        seed / "evaluation_no_retract.csv",
        seed / "config.yaml",
        seed / "training.json",
        seed / "equivalence.json",
        seed / "policy.pt",
        seed / "policy.onnx",
        seed / "policy.onnx.json",
    }
    excluded = {
        job / "manifest.json",
        job / "batch.log",
        job / "batch.done",
        seed / "trained.done",
        seed / "run.log",
        seed / "logs/events.out.tfevents.test",
        seed / "logs/checkpoints/agent_1000.pt",
        seed / "logs/checkpoints/policy.pt",
        Path("ppo_mlp_us_fast/summary.md"),
    }
    for relative in expected | excluded:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(relative))

    archive = tmp_path / "results.zip"
    assert main(["--jobs", "ppo_mlp:em", "--root", str(tmp_path), "--archive", str(archive)]) == 0
    with ZipFile(archive) as results:
        assert set(results.namelist()) == {path.as_posix() for path in expected}
        assert results.testzip() is None


def test_notebook_cells():
    raw = Path("cloud/colab/train_batch13.ipynb").read_text()
    assert "github_pat_" not in raw and "ghp_" not in raw
    notebook = json.loads(raw)
    assert notebook["nbformat"] == 4
    expected = [
        ("sys.version", "os.cpu_count()", "nvidia-smi"),
        ("drive.mount", "MyDrive/dVRK_runs/batch13"),
        ("userdata.get('GITHUB_TOKEN')", '"clone"', "insteadOf", "subprocess.DEVNULL"),
        ("sys.version_info", "requirements/train.txt"),
        ("pytest", "not slow", "tests/test_networks.py", "tests/test_kalman_features.py"),
        ("analysis.batch_runner", '"colab"', "--workers", "str(CPU_COUNT)", "str(ROOT)"),
        ("analysis.batch_runner", "--archive", "colab_batch13.zip"),
    ]
    for cell, fragments in zip(notebook["cells"], expected, strict=True):
        assert cell["cell_type"] == "code"
        assert cell["execution_count"] is None and cell["outputs"] == []
        source = "".join(cell["source"])
        comment = source.splitlines()[0]
        assert comment.startswith("#") and any("가" <= char <= "힣" for char in comment)
        assert all(fragment in source for fragment in fragments)
        compile(source, "<notebook cell>", "exec")
