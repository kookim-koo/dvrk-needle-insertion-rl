"""Check converted PSM geometry and settled position-drive tracking."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path

import torch

from cloud.session_b.convert_psm import (
    OUTPUT,
    launch_isaac,
    no_stop_wait,
    stop_timeline_released,
    write_json,
)
from common.task_spec import PSMCheckSpec, PSMSpec, RandomizationSpec
from isaac_task.psm_mapping import joint_limits, joints_to_tip
from light_env.liver_table import LiverTable

ROLES = ("outer_yaw", "outer_pitch", "outer_insertion")

VISUALS_PRIM = "/Visuals"  # Parent of the tissue and lesion marker prims.


def load_calibration(data: dict) -> PSMSpec:
    """Load T-26's tool-link calibration in mapping-space radians and meters."""
    signs = (data["yaw_sign"], data["pitch_sign"], 1)
    if any(sign not in (-1, 1) for sign in signs):
        raise ValueError("Calibration joint signs must be ±1")
    limits = []
    for role, sign in zip(ROLES, signs, strict=True):
        limit = data["joint_limits"][data["joint_names"][role]]
        low, high = limit["lower"], limit["upper"]
        if not (isfinite(low) and isfinite(high) and low < high):
            raise ValueError(f"Invalid calibration limits for {role}")
        limits.append(tuple(sorted((low * sign, high * sign))))
    return replace(
        PSMSpec(),
        rcm_to_base_rotation=tuple(map(tuple, data["rcm_to_base_rotation"])),
        rcm_to_base_translation_m=tuple(data["rcm_to_base_translation_m"]),
        outer_yaw_limits_rad=limits[0],
        outer_pitch_limits_rad=limits[1],
        insertion_limits_m=limits[2],
        tool_tip_offset_m=data["tool_tip_offset_m"],
    )


def comparison_mm(measured_tip_rcm: torch.Tensor, predicted_tip_rcm: torch.Tensor) -> dict:
    """Summarize batched RCM tip errors given positions in meters."""
    error = (measured_tip_rcm - predicted_tip_rcm).norm(dim=-1) * 1000
    return {"max_error_mm": error.max().item(), "mean_error_mm": error.mean().item()}


def task_arguments(description: str, output: Path, argv: list[str] | None) -> argparse.Namespace:
    """Parse shared asset, calibration and output paths."""
    parser = argparse.ArgumentParser(description=description)
    add_task_arguments(parser, output)
    return parser.parse_args(argv)


def add_task_arguments(parser: argparse.ArgumentParser, output: Path) -> None:
    """Add shared asset, calibration and output options."""
    parser.add_argument("--asset", type=Path, default=OUTPUT / "psm/psm_asset.json")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=output)


def add_liver_arguments(parser: argparse.ArgumentParser) -> None:
    """Add explicit paths to the liver reset table and optional STL."""
    parser.add_argument("--liver-table", type=Path)
    parser.add_argument("--liver-mesh", type=Path)


def validate_liver_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate reset mode and its required asset paths before launching Isaac."""
    liver = getattr(args, "liver", False)
    if liver and args.liver_table is None:
        parser.error("--liver requires --liver-table")
    if args.liver_mesh is not None and args.liver_table is None:
        parser.error("--liver-mesh requires --liver-table")
    if args.liver_mesh is not None and getattr(args, "rand", False):
        parser.error("--rand cannot be combined with --liver-mesh")
    if args.liver_table is not None and args.liver_mesh is None and not liver:
        parser.error("--liver-table requires --liver or --liver-mesh")


@contextmanager
def open_task(
    args: argparse.Namespace,
    *,
    visual: bool = False,
    num_envs: int = 1,
    env_spacing_m: float | None = None,
    seed: int | None = None,
    scenario: str | None = None,
    app_running: bool = False,
    randomization: RandomizationSpec | LiverTable | None = None,
):
    """Open the Isaac task with optional scene spacing in meters and close it on exit."""
    asset = json.loads(args.asset.read_text())
    data = json.loads(args.calibration.read_text())
    names = asset["urdf_to_usd_joints"]
    controlled = [data["joint_names"][role] for role in ROLES]
    tool_link = data["tool_link"]
    chain = asset["body_joint_chains"][tool_link]
    if chain[: len(ROLES)] != controlled or len(chain) != 6:
        raise ValueError(
            f"Calibrated tool link must descend from the six PSM joints. Found {chain}"
        )
    # TODO(T-27): verify on cloud: launch, articulation names, tool pose and rendering.
    with nullcontext() if app_running else launch_isaac(enable_cameras=visual):
        from isaac_task.needle_task import NeedleTask
        from isaac_task.needle_task_cfg import NeedleTaskCfg

        cfg = NeedleTaskCfg()
        cfg.randomization = randomization
        mesh_path = getattr(args, "liver_mesh", None)
        if visual and mesh_path is not None:
            cfg.liver_mesh_path = str(mesh_path)
            cfg.liver_table = (
                randomization
                if isinstance(randomization, LiverTable)
                else LiverTable.load(args.liver_table)
            )
        if hasattr(args, "device"):
            cfg.sim.device = args.device
        cfg.scene.num_envs = num_envs
        if env_spacing_m is not None:
            cfg.scene.env_spacing = env_spacing_m
        if seed is not None:
            cfg.seed = seed
        if scenario is not None:
            cfg.scenario_path = scenario
        cfg.robot.spawn.usd_path = str((args.asset.parent / asset["usd_path"]).resolve())
        cfg.joint_names = [names[name] for name in chain]
        cfg.tool_body_name = asset["urdf_to_usd_bodies"][tool_link]
        if cfg.tool_body_name not in asset["body_names"]:
            raise ValueError(f"Calibrated tool body {cfg.tool_body_name!r} missing from USD")
        cfg.psm = load_calibration(data)
        cfg.joint_signs = (data["yaw_sign"], data["pitch_sign"], 1, 1, 1, 1)
        # T-26 fits the selected body's origin; use that origin as the calibrated tip.
        cfg.needle_extension_m = 0.0
        cfg.robot.actuators["joints"].stiffness = asset["drive_gains"]["stiffness"]
        cfg.robot.actuators["joints"].damping = asset["drive_gains"]["damping"]
        with no_stop_wait():
            task = NeedleTask(cfg, render_mode="rgb_array" if visual else None)
        try:
            yield task
        finally:
            # Stop the timeline with Isaac Lab's app control released. Otherwise the next
            # DirectRLEnv in the same app stops a playing timeline inside its constructor and
            # its own stop handler renders forever waiting for play.
            stop_timeline_released()
            remove_visuals(task)
            task.close()


def remove_visuals(task) -> None:
    """Drop marker prims so the next task in the same app starts without stale copies."""
    stage = getattr(getattr(task, "sim", None), "stage", None)
    if stage is not None and stage.GetPrimAtPath(VISUALS_PRIM).IsValid():
        stage.RemovePrim(VISUALS_PRIM)


def main(argv: list[str] | None = None) -> None:
    """Sample settled joint poses and publish the maximum and mean tip errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_task_arguments(parser, OUTPUT / "check_psm.json")
    parser.add_argument("--liver", action="store_true", help="Sample resets from a liver table")
    add_liver_arguments(parser)
    args = parser.parse_args(argv)
    validate_liver_arguments(parser, args)
    if args.out.is_file():
        if not json.loads(args.out.read_text())["passed"]:
            raise SystemExit(f"Cached PSM check failed. See {args.out}")
        return
    check = PSMCheckSpec()
    # TODO(T-27): verify on cloud: physics stepping and settled articulation feedback.
    liver = LiverTable.load(args.liver_table) if args.liver else None
    with (
        open_task(args, visual=args.liver_mesh is not None, randomization=liver) as task,
        torch.inference_mode(),
    ):
        task.reset()
        signs = torch.tensor(task.cfg.joint_signs, device=task.device)
        limits = joint_limits(signs.float(), task.psm)
        grid = torch.cartesian_prod(
            *(
                torch.linspace(*bounds, check.grid_points_per_axis, device=task.device)
                for bounds in limits.tolist()
            )
        )
        measured, actual = [], []
        targets = torch.cat((grid, torch.zeros_like(grid)), dim=1)
        # The URDF joint velocity limits (rad/s, m/s) cap how fast a drive reaches a far
        # target, so each pose settles for its travel time plus the fixed settling time.
        data = json.loads(args.calibration.read_text())
        speed = torch.tensor(
            [data["joint_limits"][data["joint_names"][role]]["velocity"] for role in ROLES],
            device=task.device,
        )
        previous = torch.zeros(3, device=task.device)
        for target in targets.split(1):
            task.robot.set_joint_position_target(target * signs, joint_ids=task.joint_ids)
            travel_s = ((target[0, :3] - previous).abs() / speed).max().item()
            previous = target[0, :3]
            for _ in range(ceil((travel_s + check.settle_s) / task.physics_dt)):
                task.scene.write_data_to_sim()
                task.sim.step(render=False)
                task.scene.update(task.physics_dt)
            measured.append(task.measured_tip_rcm().clone())
            actual.append(task.robot.data.joint_pos[:, task.joint_ids] * signs)
        actual = torch.cat(actual)
        measured_tip_rcm = torch.cat(measured)
        report = comparison_mm(measured_tip_rcm, joints_to_tip(actual, task.psm))
        report["target_tip"] = comparison_mm(measured_tip_rcm, joints_to_tip(targets, task.psm))
        report["drive_max_abs_error_rad_rad_m_rad_rad_rad"] = (
            (actual - targets).abs().amax(dim=0).tolist()
        )
        # The worst poses show whether failures sit at the joint-limit corners.
        target_error_mm = (measured_tip_rcm - joints_to_tip(targets, task.psm)).norm(dim=-1) * 1000
        worst = target_error_mm.argsort(descending=True)[:5]
        report["worst_poses_rad_rad_m"] = [
            {
                "target": targets[i, :3].tolist(),
                "actual": actual[i, :3].tolist(),
                "tip_error_mm": target_error_mm[i].item(),
            }
            for i in worst.tolist()
        ]
        # Publish before Isaac closes: closing the app may end the process.
        report["passed"] = max(report["max_error_mm"], report["target_tip"]["max_error_mm"]) <= (
            check.max_error_m * 1000
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, report)
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            raise SystemExit(f"PSM tip error exceeds tolerance. See {args.out}")


if __name__ == "__main__":
    main()
