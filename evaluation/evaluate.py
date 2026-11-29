"""Batched episode evaluation; reported distances are millimeters, times seconds."""

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from common.scenario import Scenario, load_scenario
from common.task_spec import MotionSpec, RandomizationSpec, TaskSpec, VideoSpec, spec_hash
from evaluation.controller import Controller, make_controller
from evaluation.trajectory import TrajectoryRecorder
from light_env.liver_table import LiverTable
from light_env.needle_env import NeedleInsertionEnv

METRICS = ["target_error_mm", "entry_error_mm", "damage_mm", "retract_damage_mm", "time_s"]
COLUMNS = [
    "controller",
    "condition",
    "imaging",
    "seed",
    "lesion_id",
    *METRICS[:1],
    "success",
    *METRICS[1:],
    "jitter_mm",
    "retract_complete",
    "full_success",
]
CONDITIONS = ("train", "fast_breath", "large", "irregular", "cough")


@torch.no_grad()
def evaluate(
    controller: str | Controller,
    scenario: Scenario,
    spec: TaskSpec,
    episodes: int = 100,
    num_envs: int = 32,
    seed: int = 0,
    condition: str = "train",
    device: torch.device | str = "cpu",
    retract: bool = False,
    env_factory: Callable[..., NeedleInsertionEnv] | None = None,
    imaging: str = "optimistic",
    *,
    motion_spec: MotionSpec | None = None,
    recorder: TrajectoryRecorder | None = None,
    randomize: bool = False,
    liver_table: LiverTable | None = None,
) -> pd.DataFrame:
    """Collect fixed per-slot episode quotas, ordered by finish step then env id.

    Geometry in controller info uses meters in rcm. Terminal metrics use tissue.
    An explicit motion spec replaces the named imaging profile.
    """
    if episodes <= 0 or num_envs <= 0:
        raise ValueError("episodes and num_envs must be positive")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    motion = motion_spec if motion_spec is not None else MotionSpec.imaging(imaging, spec.motion)
    spec = replace(spec, motion=motion)
    name = controller if isinstance(controller, str) else type(controller).__name__
    agent = make_controller(controller, spec) if isinstance(controller, str) else controller
    if condition != "train":
        motion = MotionSpec.heldout(condition, motion)
    factory = NeedleInsertionEnv if env_factory is None else env_factory
    if liver_table is not None and randomize:
        raise ValueError("Choose either liver_table or randomize")
    randomization = liver_table or (RandomizationSpec() if randomize else None)
    reset_options = {"randomization": randomization} if randomization is not None else {}
    env = factory(
        scenario, spec, num_envs, device, seed, motion_spec=motion, retract=retract, **reset_options
    )
    obs, info = env.history.get().clone(), {}
    agent.reset(None)
    q, r = divmod(episodes, num_envs)
    remaining = torch.full((num_envs,), q, device=env.device, dtype=torch.long)
    remaining[:r] += 1
    if recorder is not None:
        env.enable_trajectory_recording()
        recorder.start(
            remaining,
            dict(
                controller=name,
                imaging=imaging if motion_spec is None else "custom",
                condition=condition,
                seed=seed,
                spec_hash=spec_hash(replace(spec, motion=motion)),
            ),
        )
        recorder.sample(env.state_info() | env.trajectory_state())
    batches = []
    while remaining.any():
        # Refresh geometry after auto-reset, including the initial observation.
        info.update(env.state_info())
        action = agent.act(obs, info)
        if agent.uses_gate:
            obs, _, _, _, info = env.step(*action)
        else:
            obs, _, _, _, info = env.step(action)
        if recorder is not None:
            recorder.sample(info)
        final = info["final_metrics"]
        ids = final["env_ids"]
        if not ids.numel():
            continue
        agent.reset(ids)
        order = ids.argsort()
        order = order[remaining[ids[order]] > 0]
        if not order.numel():
            continue
        remaining[ids[order]] -= 1
        batch = pd.DataFrame(
            {key: value[order].cpu().numpy() for key, value in final.items() if key != "env_ids"}
        )
        batch["controller"], batch["condition"], batch["seed"] = name, condition, seed
        batch["imaging"] = imaging if motion_spec is None else "custom"
        batch["full_success"] = batch["success"] & batch["retract_complete"] & retract
        batches.append(batch)
        if recorder is not None:
            recorder.finish(ids[order], batch)
    rows = pd.concat(batches, ignore_index=True)[COLUMNS]
    if liver_table is not None:
        rows["randomized"] = "liver"
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each controller/condition/seed/lesion; error stats skip NaNs.

    Sample standard deviation is undefined (NaN) for fewer than two samples.
    crossed counts surface crossings; reached_hold counts episodes with HOLD samples.
    """
    aggregations = {
        f"{metric}_{stat}": (metric, stat) for metric in METRICS for stat in ("mean", "std")
    }
    if "jitter_mm" in df:
        aggregations.update(
            jitter_mm_mean=("jitter_mm", "mean"), jitter_mm_std=("jitter_mm", "std")
        )
    return (
        df.groupby(["controller", "condition", "imaging", "seed", "lesion_id"], sort=True)
        .agg(
            episodes=("success", "size"),
            crossed=("entry_error_mm", "count"),
            reached_hold=("target_error_mm", "count"),
            success_rate=("success", "mean"),
            full_success_rate=("full_success", "mean"),
            retract_completion_rate=("retract_complete", "mean"),
            **aggregations,
        )
        .reset_index()
    )


def main() -> None:
    """Write episode CSV and print per-lesion statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default="oracle")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--condition", choices=CONDITIONS, default="train")
    parser.add_argument("--imaging", default="optimistic", choices=MotionSpec.ALL_IMAGING)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--retract", action="store_true")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--randomize", action="store_true")
    sampling.add_argument("--liver-table", type=Path)
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/liver_biopsy.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--record-episodes", type=int, default=VideoSpec().episodes_to_record)
    args = parser.parse_args()
    df = evaluate(
        args.controller,
        load_scenario(args.scenario),
        TaskSpec(),
        args.episodes,
        args.num_envs,
        args.seed,
        args.condition,
        args.device,
        retract=args.retract,
        imaging=args.imaging,
        randomize=args.randomize,
        liver_table=LiverTable.load(args.liver_table, args.device) if args.liver_table else None,
        recorder=(TrajectoryRecorder(args.record, args.record_episodes) if args.record else None),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
