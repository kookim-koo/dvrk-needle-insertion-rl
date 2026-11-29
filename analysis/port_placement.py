"""Compare simulated port placements with python -m analysis.port_placement."""

import argparse
import hashlib
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common.scenario import Scenario, load_scenario, plan_paths
from common.target_motion import RespiratoryMotion
from common.task_spec import PortPlacementSpec, TaskSpec
from evaluation.evaluate import COLUMNS, evaluate
from isaac_task.psm_mapping import joint_limits, tip_to_joints
from light_env.needle_env import NeedleInsertionEnv

OFFSETS = ["dx_mm", "dy_mm"]
PREDICTION = ["lateral_mean_mm", "lateral_rms_mm"]
MEASURED = [*OFFSETS, "out_of_distribution", *COLUMNS]


def translate(scenario: Scenario, dx_m: float, dy_m: float) -> Scenario:
    """Shift the tissue surface center laterally in rcm (m)."""
    x, y, z = scenario.surface_center_rcm
    return replace(scenario, surface_center_rcm=(x + dx_m, y + dy_m, z))


def rejection_reason(scenario: Scenario, spec: TaskSpec) -> str:
    """Check each swept path's conservative bounding box in rcm (m)."""
    motion, ws = spec.motion, spec.workspace
    peak = motion.main_peak_to_peak_m[1] * (1 + motion.variation[1])
    cardiac = motion.cardiac_amplitude_m[1]
    # The training model randomizes the sign of x only; y and z are one-sided
    # apart from cardiac motion, which can point in any direction.
    origin_rcm = torch.tensor(scenario.surface_center_rcm, dtype=torch.float64)
    low = origin_rcm - origin_rcm.new_tensor([peak + cardiac, cardiac, cardiac])
    high = origin_rcm + origin_rcm.new_tensor(
        [
            peak + cardiac,
            peak * motion.tertiary_ratio[1] + cardiac,
            peak * motion.secondary_ratio[1] + cardiac,
        ]
    )
    box = origin_rcm.new_tensor([ws.x_range_m, ws.y_range_m, ws.z_range_m])
    for path in plan_paths(scenario):
        entry_tissue = origin_rcm.new_tensor(path.entry_tissue)
        direction_tissue = origin_rcm.new_tensor(path.direction_tissue)
        start_tissue = entry_tissue - spec.phase.retract_clearance_m * direction_tissue
        end_tissue = entry_tissue + path.depth_m * direction_tissue
        lower_rcm = low + torch.minimum(start_tissue, end_tissue)
        upper_rcm = high + torch.maximum(start_tissue, end_tissue)
        if ((lower_rcm < box[:, 0]) | (upper_rcm > box[:, 1])).any():
            return f"lesion {path.lesion_id}: workspace box"
        # With positive z, yaw extrema are on corners. Pitch and the minimum
        # radius can also occur at the point closest to zero on a box axis.
        nearest_rcm = torch.zeros_like(lower_rcm).clamp(lower_rcm, upper_rcm)
        points_rcm = torch.cartesian_prod(*torch.stack((lower_rcm, nearest_rcm, upper_rcm), 1))
        radii = points_rcm.norm(dim=-1)
        if ((radii < ws.insertion_range_m[0]) | (radii > ws.insertion_range_m[1])).any():
            return f"lesion {path.lesion_id}: workspace insertion range"
        joints = tip_to_joints(points_rcm)[..., :3]
        limits = joint_limits(joints)
        if ((joints < limits[:, 0]) | (joints > limits[:, 1])).any():
            return f"lesion {path.lesion_id}: PSM joint limits"
    return ""


def lateral_motion(motion_tissue: torch.Tensor, direction_tissue: torch.Tensor) -> torch.Tensor:
    """Return perpendicular magnitudes in m for tissue displacements and a unit path."""
    projection = (motion_tissue * direction_tissue).sum(dim=-1, keepdim=True)
    return (motion_tissue - projection * direction_tissue).norm(dim=-1)


def sample_motion(spec: TaskSpec, settings: PortPlacementSpec) -> torch.Tensor:
    """Sample training tissue translations (m) at control steps across the horizon."""
    count = settings.motion_trials
    motion = RespiratoryMotion(
        spec.motion, count, "cpu", torch.Generator().manual_seed(settings.seed)
    )
    # Tissue and rcm axes are parallel, so displacement vectors have equal components.
    return torch.cat(
        [
            motion.offset(t.expand(count))
            for t in torch.arange(0, spec.motion.horizon_s, spec.control.dt)
        ]
    )


def summarize_ports(
    prediction: pd.DataFrame, measured: pd.DataFrame, margin: float
) -> pd.DataFrame:
    """Rank per-lesion/controller damage and select eligible tissue offsets in mm."""
    columns = ["lesion_id", "controller", *OFFSETS, "spearman_mean", "spearman_rms"]
    means = measured.groupby(["lesion_id", "controller", *OFFSETS], as_index=False).agg(
        damage_mm=("damage_mm", "mean"), success_rate=("success", "mean")
    )
    joined = means.merge(prediction, on=["lesion_id", *OFFSETS])
    rows = []
    for (lesion_id, controller), group in joined.groupby(["lesion_id", "controller"]):
        default = group.loc[group[OFFSETS].eq(0).all(axis=1), "success_rate"]
        eligible = (
            group.iloc[:0]
            if default.empty
            else group[group.success_rate >= default.iloc[0] - margin]
        )
        ordered = eligible.assign(distance_squared=eligible[OFFSETS].pow(2).sum(axis=1))
        best = ordered.sort_values(["damage_mm", "distance_squared", *OFFSETS]).head(1)
        row = best[OFFSETS].iloc[0].to_dict() if not best.empty else dict.fromkeys(OFFSETS)
        ranks = group[[*PREDICTION, "damage_mm"]].rank()
        mean_rho, rms_rho = (
            ranks[key].corr(ranks.damage_mm)
            if min(ranks[key].nunique(), ranks.damage_mm.nunique()) > 1
            else float("nan")
            for key in PREDICTION
        )
        rows.append(
            dict(
                lesion_id=lesion_id,
                controller=controller,
                **row,
                spearman_mean=mean_rho,
                spearman_rms=rms_rho,
            )
        )
    return pd.DataFrame(rows, columns=columns)


def measure(
    scenario: Scenario, spec: TaskSpec, checkpoint: Path, settings: PortPlacementSpec, cache: Path
) -> pd.DataFrame:
    """Evaluate each lesion and controller, resuming completed episode CSVs."""
    batches = []
    for label, controller in (("pid_kalman", "pid_kalman"), ("ppo_gru", f"policy:{checkpoint}")):
        for lesion in scenario.lesions:
            dest = cache / f"{label}_{lesion.id}.csv"
            if not dest.exists():
                result = evaluate(
                    controller,
                    scenario,
                    spec,
                    episodes=settings.episodes,
                    num_envs=settings.episodes,
                    seed=settings.seed,
                    condition="train",
                    retract=True,
                    imaging="realistic",
                    env_factory=partial(NeedleInsertionEnv, lesion_ids=[lesion.id]),
                )
                result["controller"] = label
                temporary = dest.with_suffix(".tmp")
                result.to_csv(temporary, index=False)
                temporary.replace(dest)
            batches.append(pd.read_csv(dest))
    return pd.concat(batches, ignore_index=True)


def write_report(
    output: Path, prediction: pd.DataFrame, measured: pd.DataFrame, settings: PortPlacementSpec
) -> None:
    """Write per-controller recommendations and a simulated damage scatter plot."""
    summary = summarize_ports(prediction, measured, settings.success_margin)
    lines = [
        "# Port placement",
        "",
        "Offsets translate tissue relative to the RCM. PPO+GRU was trained at the default port.",
        "Shifted PPO+GRU evaluations are out of distribution.",
        f"Recommendations minimize mean damage with success within {settings.success_margin:.0%} "
        "of the default port (absolute margin). Ties favor the offset closest to default.",
        "Success uses the evaluator's biopsy success metric. Damage includes withdrawal.",
        "Recommendations require a measured default port.",
        "Spearman correlations are undefined for constant ranks or fewer than two placements.",
        "",
    ]
    if summary.empty:
        lines.append("No reachable candidates were evaluated.")
    else:
        header = list(summary.columns)
        lines += ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
        for row in summary.itertuples(index=False, name=None):
            lines.append(
                "| "
                + " | ".join(
                    "—"
                    if pd.isna(value)
                    else f"{value:.4g}"
                    if isinstance(value, float)
                    else str(value)
                    for value in row
                )
                + " |"
            )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    points = measured.groupby(
        ["lesion_id", "controller", *OFFSETS], as_index=False
    ).damage_mm.mean()
    points = prediction.merge(points, on=["lesion_id", *OFFSETS])
    for (lesion, controller), group in points.groupby(["lesion_id", "controller"]):
        axis.scatter(group.lateral_rms_mm, group.damage_mm, label=f"{lesion} · {controller}")
    if not points.empty:
        axis.legend(title="Lesion · controller")
    axis.set(xlabel="Predicted RMS lateral motion (mm)", ylabel="Mean measured damage (mm)")
    figure.savefig(output / "damage_vs_prediction.png")
    plt.close(figure)


def main() -> None:
    """Generate candidate, prediction and measured tables, a summary and a figure."""
    defaults = PortPlacementSpec()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/liver_biopsy.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/port_placement"))
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--max-candidates", type=int)
    args = parser.parse_args()
    if args.episodes < 1 or (args.max_candidates is not None and args.max_candidates < 1):
        parser.error("episode and candidate counts must be positive")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file() or not (checkpoint.parent / "config.yaml").is_file():
        parser.error("checkpoint and its sibling config.yaml must exist")

    spec, settings = TaskSpec(), replace(defaults, episodes=args.episodes)
    scenario = load_scenario(args.scenario)
    offsets = sorted(product(settings.offsets_m, repeat=2), key=lambda xy: sum(x * x for x in xy))
    candidates, predicted, measured, reachable = [], [], [], []
    for index, (dx, dy) in enumerate(offsets[: args.max_candidates]):
        variant = translate(scenario, dx, dy)
        reason = rejection_reason(variant, spec)
        offset_mm = dict(zip(OFFSETS, (1000 * dx, 1000 * dy), strict=True))
        candidates.append(dict(**offset_mm, reachable=not reason, reason=reason))
        if not reason:
            reachable.append((index, variant, offset_mm))

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).to_csv(args.output / "candidates.csv", index=False)
    motion_tissue = sample_motion(spec, settings)
    checkpoint_hash = hashlib.sha256(
        checkpoint.read_bytes() + (checkpoint.parent / "config.yaml").read_bytes()
    ).hexdigest()
    for index, variant, offset_mm in reachable:
        for path in plan_paths(variant):
            lateral_m = lateral_motion(
                motion_tissue, motion_tissue.new_tensor(path.direction_tissue)
            )
            predicted.append(
                dict(
                    **offset_mm,
                    lesion_id=path.lesion_id,
                    lateral_mean_mm=1000 * lateral_m.mean().item(),
                    lateral_rms_mm=1000 * lateral_m.square().mean().sqrt().item(),
                )
            )
        key = hashlib.sha256(repr((variant, spec, settings, checkpoint_hash)).encode()).hexdigest()
        cache = args.output / "evaluations" / f"{index:02d}-{key[:16]}"
        cache.mkdir(parents=True, exist_ok=True)
        episodes = measure(variant, spec, checkpoint, settings, cache)
        for name, value in offset_mm.items():
            episodes[name] = value
        episodes["out_of_distribution"] = episodes.controller.eq("ppo_gru") & any(
            offset_mm.values()
        )
        measured.append(episodes)
    prediction = pd.DataFrame(predicted, columns=[*OFFSETS, "lesion_id", *PREDICTION])
    results = pd.concat(measured, ignore_index=True) if measured else pd.DataFrame(columns=MEASURED)
    prediction.to_csv(args.output / "prediction.csv", index=False)
    results[MEASURED].to_csv(args.output / "measured.csv", index=False)
    write_report(args.output, prediction, results, settings)


if __name__ == "__main__":
    main()
