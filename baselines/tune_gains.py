"""Deterministic CPU grid search; run with python -m baselines.tune_gains."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from baselines.gating import GatingController
from baselines.pid import PIDController
from baselines.pid_kalman import PIDKalmanController
from common.scenario import load_scenario
from common.task_spec import BaselineTuningSpec, MotionSpec, TaskSpec
from evaluation.evaluate import evaluate


def tuning_objective(episodes: pd.DataFrame, failure_penalty_mm: float) -> float:
    """Mean HOLD target error (mm) plus penalty for every unsuccessful episode.

    An all-no-HOLD candidate is assigned infinity, so it cannot win the search.
    """
    error_mm = episodes.target_error_mm.mean()
    if pd.isna(error_mm):
        return float("inf")
    return float(error_mm + failure_penalty_mm * (1 - episodes.success.mean()))


def tune_gains(out: Path | None = None, imaging: str = "optimistic") -> dict:
    """Write selected SI gains, minimizing mean target error plus failure penalty."""
    out = out if out is not None else Path(__file__).with_name("gains.yaml")
    grid, spec = BaselineTuningSpec(), replace(TaskSpec(), motion=MotionSpec.imaging(imaging))
    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    measurement_noise = (
        sum(spec.motion.observation_noise_std_m) / len(spec.motion.observation_noise_std_m)
    ) ** 2
    selected = {}
    for name, cls in (
        ("pid", PIDController),
        ("pid_kalman", PIDKalmanController),
        ("gating", GatingController),
    ):
        best = float("inf")
        thresholds = (
            product(grid.speed_threshold_mps, grid.displacement_band_m)
            if name == "gating"
            else [(None, None)]
        )
        for speed, band in thresholds:
            noises = grid.process_noise if name != "pid" else (None,)
            for kp, kd, process_noise in product(grid.kp, grid.kd, noises):
                gains = dict(kp=kp, ki=grid.ki, kd=kd, integral_limit_m_s=grid.integral_limit_m_s)
                if name != "pid":
                    gains.update(process_noise=process_noise, measurement_noise=measurement_noise)
                if name == "gating":
                    gains.update(speed_threshold_mps=speed, displacement_band_m=band)
                df = evaluate(
                    cls(spec, **gains),
                    scenario,
                    spec,
                    episodes=grid.episodes,
                    num_envs=grid.num_envs,
                    seed=grid.seed,
                    imaging=imaging,
                )
                objective = tuning_objective(df, grid.failure_penalty_mm)
                print(name, gains, "objective_mm", objective, flush=True)
                if objective < best:
                    best, selected[name] = objective, gains
        if name not in selected:
            raise RuntimeError(f"No {name} candidate reached HOLD")
    profiles = yaml.safe_load(out.read_text()) if out.exists() else {}
    profiles = {
        key: value
        for key, value in profiles.items()
        if key in ("optimistic", "realistic", "degraded")
    }
    profiles[imaging] = selected
    if "realistic" in profiles:
        profiles["degraded"] = profiles["realistic"]
    out.write_text(
        "# Degraded uses realistic gains with degraded Kalman measurement noise at load time.\n"
        + yaml.safe_dump(profiles, sort_keys=False)
    )
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imaging", choices=("optimistic", "realistic"), default="optimistic")
    tune_gains(imaging=parser.parse_args().imaging)
