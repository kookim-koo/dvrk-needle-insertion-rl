"""Sweep simulated imaging with python -m analysis.imaging_map.

Use the same episode count, seed, batch size, scenario, and checkpoints when
resuming an output directory. Use a fresh --out when changing those inputs.
"""

import argparse
import csv
import hashlib
import math
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from common.scenario import Scenario, load_scenario
from common.task_spec import ImagingMapSpec, MotionSpec, TaskSpec
from evaluation.evaluate import evaluate

DEFAULTS = ImagingMapSpec()
KEY = ["controller", "noise_mm", "delay_steps"]
METRICS = ["success", "full_success", "damage_mm", "target_error_mm", "time_s"]
DEFAULT_POLICY = Path("outputs/mac_pilot/ppo_gru_realistic_seed0/policy.pt")


def cell_motion(base: MotionSpec, noise_mm: float, delay_steps: int) -> MotionSpec:
    """Set fixed per-axis imaging noise (mm input), delay (steps), and rate (Hz)."""
    noise_m = noise_mm / 1000
    rate = DEFAULTS.frame_rate_hz
    return replace(
        base,
        observation_noise_std_m=(noise_m, noise_m),
        delay_steps=(delay_steps, delay_steps),
        frame_rate_hz=(rate, rate),
    )


def summary_region(cells: pd.DataFrame, target: float) -> list[tuple[float, int]]:
    """Return nondominated qualifying (noise in mm, delay in steps) for one controller."""
    qualifying = cells.loc[cells["success"] >= target, KEY[1:]]
    frontier = []
    max_delay = -1
    for noise_mm, delay in sorted(set(qualifying.itertuples(index=False, name=None)), reverse=True):
        if delay > max_delay:
            frontier.append((noise_mm, delay))
            max_delay = delay
    return frontier


def _write_reports(
    cells: pd.DataFrame, out: Path, target: float, dt: float, noise: list[float], delays: list[int]
) -> None:
    summary = [
        "# Imaging requirement map",
        "",
        f"Target HOLD success is {target * 100:g}% at {DEFAULTS.frame_rate_hz:g} Hz."
        " RETRACT is enabled.",
        "Each listed cell reaches the target and has no qualifying cell with at least as much "
        "noise and delay and a strict increase in either.",
        "",
        "Policies trained on realistic imaging are out of distribution far from that profile "
        "(0.5–1.5 mm noise, 2–5 delay steps, 10–25 Hz).",
    ]
    for controller, rows in cells.groupby("controller", sort=False):
        frontier = summary_region(rows, target)
        summary.extend(["", f"## `{controller}`", ""])
        summary.extend(
            [
                f"- {noise_mm:g} mm per axis, {delay * dt * 1000:g} ms"
                for noise_mm, delay in frontier
            ]
            or ["No cells reach the target."]
        )
        title = stem = controller
        if controller.startswith("policy:"):
            checkpoint = Path(controller.removeprefix("policy:"))
            title = f"{checkpoint.parent.name}/{checkpoint.name}"
            digest = hashlib.sha256(controller.encode()).hexdigest()[:10]
            stem = f"policy_{checkpoint.parent.name}_{checkpoint.stem}_{digest}"

        for metric, label, options in (
            ("success", "HOLD success rate", dict(vmin=0, vmax=1)),
            ("damage_mm", "Mean tissue damage proxy (mm)", {}),
        ):
            grid = rows.pivot(index="noise_mm", columns="delay_steps", values=metric)
            grid = grid.reindex(index=noise, columns=delays)
            fig = Figure(figsize=(7, 4), layout="constrained")
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            image = ax.imshow(grid.to_numpy(), origin="lower", aspect="auto", **options)
            ax.set_xticks(range(len(delays)), [f"{delay * dt * 1000:g}" for delay in delays])
            ax.set_yticks(range(len(noise)), [f"{value:g}" for value in noise])
            ax.set(xlabel="Imaging latency (ms)", ylabel="Imaging noise std per axis (mm)")
            ax.set_title(f"{title}\n{label}")
            fig.colorbar(image, ax=ax, label=label)
            fig.savefig(out / f"{stem}_{metric}.png", dpi=150)
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def run_map(
    controllers: list[str],
    scenario: Scenario,
    out: Path,
    noise_mm: list[float],
    delays: list[int],
    episodes: int = DEFAULTS.episodes,
    num_envs: int = DEFAULTS.num_envs,
    seed: int = DEFAULTS.seed,
    target: float = DEFAULTS.target_success,
) -> None:
    """Evaluate or resume a CPU grid. Noise is in mm, delay in control steps."""
    if not controllers or not noise_mm or not delays:
        raise ValueError("Controllers and both grid axes must be nonempty")
    if any(not math.isfinite(value) or value < 0 for value in noise_mm) or min(delays) < 0:
        raise ValueError("Noise and delay must be finite and nonnegative")
    if not 0 <= target <= 1 or episodes <= 0 or num_envs <= 0:
        raise ValueError("Target must be a fraction and episode and batch counts must be positive")

    out.mkdir(parents=True, exist_ok=True)
    path = out / "cells.csv"
    rows = pd.read_csv(path, converters={"noise_mm": float}) if path.exists() else None
    completed = set() if rows is None else set(rows[KEY].itertuples(index=False, name=None))
    noise, delays = sorted(set(noise_mm)), sorted(set(delays))
    keys = list(product(dict.fromkeys(controllers), noise, delays))
    spec = TaskSpec()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if rows is None:
            writer.writerow(KEY + METRICS)
        for controller, value, delay in keys:
            if (controller, value, delay) in completed:
                continue
            results = evaluate(
                controller,
                scenario,
                spec,
                episodes=episodes,
                num_envs=min(num_envs, episodes),
                seed=seed,
                retract=True,
                motion_spec=cell_motion(spec.motion, value, delay),
            )
            writer.writerow((controller, value, delay, *results[METRICS].mean()))
            stream.flush()

    cells = pd.read_csv(path, converters={"noise_mm": float}).set_index(KEY).loc[keys].reset_index()
    _write_reports(cells, out, target, spec.control.dt, noise, delays)


def main() -> None:
    """Parse CPU sweep options and write the imaging map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controllers", nargs="+", help="pid_kalman and/or policy:<checkpoint>")
    parser.add_argument(
        "--noise-mm",
        nargs="+",
        type=float,
        default=[value * 1000 for value in DEFAULTS.noise_std_m],
    )
    parser.add_argument("--delay-steps", nargs="+", type=int, default=DEFAULTS.delay_steps)
    parser.add_argument("--episodes", type=int, default=DEFAULTS.episodes)
    parser.add_argument("--num-envs", type=int, default=DEFAULTS.num_envs)
    parser.add_argument("--seed", type=int, default=DEFAULTS.seed)
    parser.add_argument("--target-success", type=float, default=DEFAULTS.target_success)
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/liver_biopsy.yaml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/imaging_map"))
    args = parser.parse_args()
    checkpoint = DEFAULT_POLICY
    if not checkpoint.is_file() and Path.cwd().parent.name == ".worktrees":
        checkpoint = Path.cwd().parents[1] / checkpoint
    controllers = args.controllers or ["pid_kalman", f"policy:{checkpoint}"]
    torch.set_num_threads(1)
    run_map(
        controllers,
        load_scenario(args.scenario),
        args.out,
        args.noise_mm,
        args.delay_steps,
        args.episodes,
        args.num_envs,
        args.seed,
        args.target_success,
    )


if __name__ == "__main__":
    main()
