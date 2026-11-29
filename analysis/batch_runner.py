"""Run or archive independent batch 13 Session A jobs from the repository root."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PROFILES = ("em", "us_fast", "us_standard")
EVAL_IMAGING = ",".join((*PROFILES, "us_3d"))
ENCODERS = {"mac": ("mlp", "gru", "cfc"), "colab": ("tcn", "transformer")}
Job = tuple[str, str]
ARTIFACTS = {
    "config.yaml",
    "training.json",
    "equivalence.json",
    "policy.pt",
    "policy.onnx",
    "policy.onnx.json",
    "evaluation_retract.csv",
    "evaluation_no_retract.csv",
}


def select_jobs(selection: str) -> tuple[Job, ...]:
    """Resolve a named set or a comma-separated list of combo:profile pairs."""
    if selection in (*ENCODERS, "all"):
        encoders = ENCODERS[selection] if selection != "all" else sum(ENCODERS.values(), ())
        return tuple(
            (f"ppo_{encoder}{suffix}", profile)
            for encoder, suffix, profile in product(encoders, ("", "_kf"), PROFILES)
        )

    jobs = []
    for entry in selection.split(","):
        combo, _, profile = entry.partition(":")
        if profile not in PROFILES or not (
            combo.isidentifier() and Path(f"training/configs/{combo}.yaml").is_file()
        ):
            raise argparse.ArgumentTypeError(f"Unknown job {entry!r}; expected combo:profile")
        jobs.append((combo, profile))
    return tuple(dict.fromkeys(jobs))


def _run_job(job: Job, root: Path, dry_run: bool) -> tuple[str, Path, int | None]:
    combo, profile = job
    out = root / f"{combo}_{profile}"
    seed_dir = out / f"{out.name}_seed0"
    log_path = seed_dir / "run.log"
    done = out / ("batch_dry_run.done" if dry_run else "batch.done")
    if done.is_file() and all(
        (seed_dir / marker).is_file() for marker in ("trained.done", "export.done")
    ):
        return out.name, log_path, None

    seed_dir.mkdir(parents=True, exist_ok=True)
    done.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-m",
        "analysis.session_a",
        "--only",
        combo,
        "--imaging",
        profile,
        "--eval-imaging",
        EVAL_IMAGING,
        "--seeds",
        "1",
        "--device",
        "cpu",
        "--out",
        str(out),
    ]
    if dry_run:
        command.append("--dry-run")
    with log_path.open("a", buffering=1) as log:
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as error:
            print(error, file=log)
            code = 1
        print(f"Session A exit code {code}", file=log)
    if code == 0:
        done.touch()
    return out.name, log_path, code


def run_jobs(jobs: tuple[Job, ...], root: Path, workers: int, dry_run: bool) -> int:
    """Wait for all jobs and report failures together."""
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_run_job, job, root, dry_run): job for job in jobs}
        for future in as_completed(pending):
            try:
                name, log, code = future.result()
            except OSError as error:
                combo, profile = pending[future]
                name = f"{combo}_{profile}"
                log = root / name / f"{name}_seed0" / "run.log"
                failures.append(f"{name}: {error} (log: {log})")
                continue
            if code is None:
                print(f"Skipped {name}", flush=True)
            elif code == 0:
                print(f"Finished {name}", flush=True)
            else:
                failures.append(f"{name}: exit {code} (log: {log})")
    for failure in sorted(failures):
        print(f"Failed {failure}", file=sys.stderr)
    return int(bool(failures))


def archive_jobs(jobs: tuple[Job, ...], root: Path, destination: Path) -> int:
    """Zip result files for the selected jobs, preserving paths relative to root."""
    files = []
    for combo, profile in jobs:
        out = root / f"{combo}_{profile}"
        seed_dir = out / f"{out.name}_seed0"
        files.extend(out.glob("*/evaluations/*/*.csv"))
        for directory in (out, seed_dir):
            files.extend(directory.glob("summary_*.csv"))
            files.append(directory / "summary.md")
        files.extend(seed_dir / name for name in ARTIFACTS)
    files = sorted({path for path in files if path.is_file()})
    if not files:
        print(f"No job artifacts found in {root}", file=sys.stderr)
        return 1
    if destination.resolve() in {path.resolve() for path in files}:
        print("Archive destination is a job artifact", file=sys.stderr)
        return 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
    print(f"Archived {len(files)} files to {destination}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and return the batch or archive exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", required=True, type=select_jobs, help="mac, colab, all, or combo:profile pairs"
    )
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent jobs")
    parser.add_argument("--root", type=Path, required=True, help="Directory for job outputs")
    parser.add_argument("--archive", type=Path, help="Archive existing results without training")
    parser.add_argument("--dry-run", action="store_true", help="Use tiny Session A training runs")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.archive:
        return archive_jobs(args.jobs, args.root, args.archive)
    return run_jobs(args.jobs, args.root, args.workers, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
