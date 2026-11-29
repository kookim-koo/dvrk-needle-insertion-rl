"""Record matched Isaac controller trajectories or a parallel environment grid."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
import yaml
from PIL import Image

from cloud.session_b.check_psm import (
    add_liver_arguments,
    add_task_arguments,
    open_task,
    validate_liver_arguments,
)
from cloud.session_b.convert_psm import OUTPUT, launch_isaac
from cloud.session_b.visual_check import setup_camera
from common.scenario import load_scenario
from common.task_spec import (
    MotionSpec,
    RandomizationSpec,
    SessionCDSpec,
    SessionLiverSpec,
    SessionRandSpec,
    TaskSpec,
    VideoSpec,
)
from evaluation.evaluate import CONDITIONS, evaluate
from evaluation.trajectory import TrajectoryRecorder
from light_env.liver_table import LiverTable

if TYPE_CHECKING:
    from isaac_task.needle_task import NeedleTask


class FrameRecorder(TrajectoryRecorder):
    """Save each RGB frame alongside its paired trajectory sample."""

    def __init__(
        self, directory: Path, task: "NeedleTask", video: VideoSpec, *, grid: bool = False
    ) -> None:
        super().__init__(directory, env_ids=() if grid else video.record_slots)
        self.grid = grid
        self.step = 0
        self.task = task
        self.video = video

    def sample(self, info: dict[str, torch.Tensor]) -> None:
        """Write grid RGB after each control step, or RGB paired with the SI trajectory."""
        if not self.grid and not self._slots:
            return
        super().sample(info)
        step = self.step
        self.step += 1
        if step == 0:
            setup_camera(
                self.task,
                self.video.record_frame_size,
                grid=self.grid,
                eye_offset_world_m=self.video.camera_eye_offset_world_m,
                target_offset_world_m=self.video.camera_target_offset_world_m,
            )
            if self.grid:
                return  # evaluate samples the reset state before its first control step.
        if self.grid:
            step -= 1
        # TODO(T-42): add per-slot camera products when recording beyond the single viewer.
        frames = self.directory / ("frames" if self.grid else "slot_0_frames")
        frames.mkdir(exist_ok=True)
        Image.fromarray(self.task.render()).save(frames / f"step_{step:05d}.png")


def main(argv: list[str] | None = None) -> None:
    """Record controller comparisons or a policy grid, with optional reset previews."""
    video = VideoSpec()
    parser = argparse.ArgumentParser(description=__doc__)
    add_task_arguments(parser, OUTPUT / "recordings")
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--policy", type=Path, nargs="+", action="extend", default=[])
    policies.add_argument(
        "--isaac-out", type=Path, help="Use checkpoints from this Isaac session output directory"
    )
    parser.add_argument(
        "--checkpoints",
        choices=("cd", "rand", "liver"),
        help="Policy family for --isaac-out (default follows the reset mode)",
    )
    parser.add_argument(
        "--imaging", choices=SessionCDSpec().evaluation_profiles, default=video.record_imaging
    )
    parser.add_argument("--condition", choices=CONDITIONS, default=video.record_condition)
    parser.add_argument("--seed", type=int, default=video.record_seed)
    parser.add_argument("--preview", action="store_true")
    resets = parser.add_mutually_exclusive_group()
    resets.add_argument("--liver", action="store_true", help="Sample resets from a liver table")
    add_liver_arguments(parser)
    resets.add_argument("--rand", action="store_true", help="Record with randomized resets")
    parser.add_argument("--grid", action="store_true", help="Record a grid running one policy")
    parser.add_argument(
        "--spacing", type=float, default=video.grid_env_spacing_m, help="Grid spacing in meters"
    )
    parser.add_argument(
        "--eye",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        help="Camera eye offset in world meters from the grid or tissue center",
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        help="Camera target offset in world meters from the grid or tissue center",
    )
    args = parser.parse_args(argv)
    validate_liver_arguments(parser, args)
    liver = LiverTable.load(args.liver_table) if args.liver else None
    randomization = RandomizationSpec() if args.rand else liver
    checkpoint_family = args.checkpoints or (
        "rand" if args.rand else "liver" if args.liver else "cd"
    )
    checkpoint_spec = {
        "cd": SessionCDSpec,
        "rand": SessionRandSpec,
        "liver": SessionLiverSpec,
    }[checkpoint_family]()
    grid_combo = "ppo_tcn" if checkpoint_family == "cd" else checkpoint_spec.combos[0]
    if args.liver and args.grid and not args.policy and args.isaac_out is None:
        from cloud.session_cd.train_isaac import LIVER_OUTPUT, RAND_OUTPUT
        from cloud.session_cd.train_isaac import OUTPUT as CD_OUTPUT

        args.isaac_out = {"cd": CD_OUTPUT, "rand": RAND_OUTPUT, "liver": LIVER_OUTPUT}[
            checkpoint_family
        ]
    eye_default = (
        video.grid_camera_eye_offset_world_m if args.grid else video.camera_eye_offset_world_m
    )
    target_default = (
        video.grid_camera_target_offset_world_m if args.grid else video.camera_target_offset_world_m
    )
    video = replace(
        video,
        camera_eye_offset_world_m=eye_default if args.eye is None else tuple(args.eye),
        camera_target_offset_world_m=target_default if args.target is None else tuple(args.target),
    )
    baseline_config = yaml.safe_load(Path("training/configs/ppo_mlp.yaml").read_text())
    scenario_path = baseline_config["scenario"]
    controllers = {} if args.grid else {"pid_kalman": "pid_kalman"}
    if args.isaac_out:
        from cloud.session_cd.train_isaac import jobs

        checkpoint_spec = replace(checkpoint_spec, imaging=(args.imaging,))
        args.policy = [
            job.out / "policy.pt"
            for job in jobs(args.isaac_out, checkpoint_spec)
            if job.seed == video.record_seed and (not args.grid or job.combo == grid_combo)
        ]
        if args.grid:
            args.policy = [policy for policy in args.policy if policy.is_file()]
    if args.grid:
        if not args.policy:
            parser.error(f"--grid requires --policy or a {grid_combo} checkpoint in --isaac-out")
        args.policy = args.policy[:1]
    for policy in args.policy:
        if not policy.is_file() or not policy.with_name("config.yaml").is_file():
            parser.error(f"Expected checkpoint and adjacent config.yaml for {policy}")
        config = yaml.safe_load(policy.with_name("config.yaml").read_text())
        name = policy.parent.name.rsplit("_seed", 1)[0].removesuffix(f"_{config['imaging']}")
        if args.grid:
            name = "grid"
        if name in controllers or config["scenario"] != scenario_path:
            parser.error(f"Expected a distinct controller trained on {scenario_path}: {policy}")
        controllers[name] = f"policy:{policy.resolve()}"

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.preview:
        for name in controllers:
            if (args.out / name).exists():
                parser.error(f"Recording directory already exists: {args.out / name}")

    scenario = load_scenario(scenario_path)
    spec = TaskSpec()
    n = video.grid_num_envs if args.grid else video.record_num_envs
    spacing_m = args.spacing if args.grid else None
    with TemporaryDirectory(dir=args.out) as staging, launch_isaac(enable_cameras=True):
        from isaac_task.needle_task import EvaluationAdapter

        for name, controller in controllers.items():
            with open_task(
                args,
                visual=True,
                num_envs=n,
                env_spacing_m=spacing_m,
                seed=args.seed,
                scenario=scenario_path,
                app_running=True,
                randomization=randomization,
            ) as task:
                factory = EvaluationAdapter(task).factory
                if args.preview:
                    motion = MotionSpec.imaging(args.imaging, spec.motion)
                    if args.condition != "train":
                        motion = MotionSpec.heldout(args.condition, motion)
                    factory(
                        scenario,
                        spec,
                        n,
                        task.device,
                        args.seed,
                        motion_spec=motion,
                        retract=True,
                        randomization=randomization,
                    )
                    eye_world_m, target_world_m = setup_camera(
                        task,
                        video.record_frame_size,
                        grid=args.grid,
                        eye_offset_world_m=video.camera_eye_offset_world_m,
                        target_offset_world_m=video.camera_target_offset_world_m,
                    )
                    preview_name = "grid_preview.png" if args.grid else "preview.png"
                    Image.fromarray(task.render()).save(args.out / preview_name)
                    print(f"Camera eye {eye_world_m}, target {target_world_m} (world meters)")
                    return

                directory = Path(staging) / name
                directory.mkdir()
                evaluate(
                    controller,
                    scenario,
                    spec,
                    episodes=n,
                    num_envs=n,
                    seed=args.seed,
                    condition=args.condition,
                    imaging=args.imaging,
                    device=task.device,
                    retract=True,
                    randomize=args.rand,
                    liver_table=liver,
                    env_factory=factory,
                    recorder=FrameRecorder(directory, task, video, grid=args.grid),
                )
        for name in controllers:
            (Path(staging) / name).rename(args.out / name)


if __name__ == "__main__":
    main()
