"""Train and evaluate the calibrated Isaac PPO comparison on a CUDA host."""

import argparse
import json
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from math import ceil
from pathlib import Path

import pandas as pd
import torch
import yaml

from cloud.session_b.check_psm import (
    add_liver_arguments,
    add_task_arguments,
    open_task,
    validate_liver_arguments,
)
from cloud.session_b.convert_psm import OUTPUT as SESSION_B_OUTPUT
from cloud.session_b.convert_psm import launch_isaac, write_json
from cloud.session_b.throughput import run_ppo
from common.scenario import load_scenario
from common.task_spec import (
    MotionSpec,
    RandomizationSpec,
    SessionCDSpec,
    SessionLiverSpec,
    SessionRandSpec,
    TaskSpec,
)
from light_env.liver_table import LiverTable

OUTPUT = Path("outputs/session_cd")
RAND_OUTPUT = Path("outputs/session_rand")
LIVER_OUTPUT = Path("outputs/session_liver")


@dataclass(frozen=True)
class Job:
    combo: str
    imaging: str
    seed: int
    out: Path


def jobs(out: Path, spec: SessionCDSpec) -> list[Job]:
    """Expand the training matrix into distinct run directories."""
    return [
        Job(combo, imaging, seed, out / f"{combo}_{imaging}_seed{seed}")
        for combo, imaging, seed in product(spec.combos, spec.imaging, spec.seeds)
    ]


def job_config(job: Job, spec: SessionCDSpec, smoke: bool) -> dict:
    """Resolve the transition budget to whole batched PPO rollouts."""
    config = yaml.safe_load(Path(f"training/configs/{job.combo}.yaml").read_text())
    n = min(spec.smoke_episodes, spec.num_envs) if smoke else spec.num_envs
    rollout = n * config["agent"]["rollouts"]
    rollouts = spec.smoke_rollouts if smoke else ceil(config["steps"] * spec.steps_scale / rollout)
    config.update(num_envs=n, steps=rollouts * rollout, imaging=job.imaging, seed=job.seed)
    return config


def projected_seconds(rate: float, specs: SessionCDSpec) -> float:
    """Project total training seconds at the probe's measured transitions per second."""
    return sum(job_config(job, specs, False)["steps"] for job in jobs(OUTPUT, specs)) / rate


def train(args: argparse.Namespace, job: Job, settings: SessionCDSpec) -> None:
    """Train one job or run the timed probe without writing a checkpoint."""
    config = job_config(job, settings, args.smoke)
    config["device"] = args.device
    spec = replace(TaskSpec(), motion=MotionSpec.imaging(job.imaging))
    n = config["num_envs"]
    randomization = RandomizationSpec() if config.get("randomize") else None
    if args.liver:
        config["liver_table"] = str(args.liver_table.resolve())
        randomization = LiverTable.load(args.liver_table)
    with open_task(
        args, num_envs=n, seed=job.seed, scenario=config["scenario"], randomization=randomization
    ) as task:
        from isaac_task.needle_task import EvaluationAdapter
        from training.models import resolve_kalman_params

        if config.get("kalman_input"):
            config["kalman_params"] = resolve_kalman_params(config, spec)
        # TODO(T-43): verify the shared wrapper and checkpoint pipeline on the RTX host.
        scenario = load_scenario(config["scenario"])
        EvaluationAdapter(task).factory(
            scenario,
            spec,
            n,
            task.device,
            job.seed,
            motion_spec=spec.motion,
            retract=config["retract"],
            randomization=randomization,
        )
        config["agent"]["experiment"].update(
            directory=str(job.out.resolve()),
            experiment_name="logs",
            checkpoint_interval=0,
        )
        budget = 0 if args.estimate else config["steps"] // n
        duration = settings.probe_duration_s if args.estimate else None
        if args.estimate:
            config["agent"]["experiment"]["write_interval"] = 0
        agent, steps, elapsed, finite = run_ppo(
            nullcontext(task), spec, config, timesteps=budget, duration_s=duration
        )
        if not finite or not steps:
            raise SystemExit(f"PPO probe or training failed for {job.out.name}")
        if args.estimate:
            rate = steps * n / elapsed
            hours = projected_seconds(rate, settings) / 3600
            print(f"{rate:,.0f} transitions/s; projected training: {hours:.2f} hours", flush=True)
            return
        job.out.mkdir(parents=True, exist_ok=True)
        agent.save(str(job.out / "policy.pt"))
        (job.out / "config.yaml").write_text(yaml.safe_dump(config))
        write_json(
            job.out / "training.json",
            dict(
                environment_steps=steps * n,
                wall_time_s=elapsed,
                isaac_sim=version("isaacsim"),
                # Isaac Lab's editable install has no "isaaclab" metadata; setup records it.
                isaac_lab=json.loads((SESSION_B_OUTPUT / "versions.json").read_text())["isaac_lab"],
                skrl=version("skrl"),
            ),
        )
        if agent.writer is not None:
            agent.writer.close()
        (job.out / "trained.done").touch()


def evaluate_job(args: argparse.Namespace, job: Job, settings: SessionCDSpec) -> None:
    """Publish the job CSV after every evaluation profile is complete."""
    from cloud.session_b.evaluate_isaac import evaluate_profiles, write_csv

    baseline = job.combo == "pid_kalman"
    config = (
        job_config(replace(job, combo=settings.combos[0]), settings, args.smoke)
        if baseline
        else yaml.safe_load((job.out / "config.yaml").read_text())
    )
    episodes = settings.smoke_episodes if args.smoke else settings.evaluation_episodes
    config["evaluation"]["episodes"] = episodes
    config["num_envs"] = min(episodes, config["evaluation"]["num_envs"])
    controller = "pid_kalman" if baseline else f"policy:{(job.out / 'policy.pt').resolve()}"
    liver_mode = isinstance(settings, SessionLiverSpec)
    liver = LiverTable.load(args.liver_table) if liver_mode else None
    # Publish before Isaac closes: closing the app may end the process.
    with launch_isaac():
        modes = ((True,) if baseline else (False, True)) if args.rand or liver_mode else (False,)
        batches = []
        for randomize in modes:
            rows = evaluate_profiles(
                args,
                controller,
                config,
                settings.evaluation_profiles,
                app_running=True,
                randomize=randomize and args.rand,
                **({"liver_table": liver} if randomize and liver_mode else {}),
            )
            if args.rand or liver_mode:
                rows = rows.assign(randomized="liver" if liver_mode and randomize else randomize)
            batches.append(rows)
        rows = pd.concat(batches, ignore_index=True)
        write_csv(
            rows.assign(
                controller=job.combo,
                training_imaging="" if baseline else job.imaging,
                simulator="isaac",
            ),
            job.out / "evaluation.csv",
        )


def subprocess_step(args: argparse.Namespace, job: Job, action: str) -> None:
    """Isolate Isaac app startup and teardown for each training or evaluation step."""
    flags = [f"--{key}={getattr(args, key)}" for key in ("out", "calibration", "asset", "device")]
    if args.smoke:
        flags.append("--smoke")
    if args.rand:
        flags.append("--rand")
    if args.liver:
        flags.extend(("--liver", f"--liver-table={args.liver_table}"))
        if args.liver_mesh is not None:
            flags.append(f"--liver-mesh={args.liver_mesh}")
    cmd = [sys.executable, "-m", "cloud.session_cd.train_isaac", *flags]
    subprocess.run([*cmd, action, job.out.name], check=True)


def export_job(job: Job) -> None:
    """Export and validate the checkpoint before marking export complete."""
    from export.check_equivalence import check_equivalence
    from export.export_onnx import export_onnx

    checkpoint = job.out / "policy.pt"
    spec = replace(TaskSpec(), motion=MotionSpec.imaging(job.imaging))
    onnx = export_onnx(checkpoint, job.out / "policy.onnx", spec=spec)
    result = check_equivalence(checkpoint, onnx, spec=spec, seed=job.seed)
    write_json(job.out / "equivalence.json", result)


def run_job(args: argparse.Namespace, job: Job) -> None:
    """Run only unfinished stages, using the atomic CSV as the evaluation marker."""
    if job.combo != "pid_kalman":
        trained, exported = (job.out / name for name in ("trained.done", "export.done"))
        if not trained.is_file():
            subprocess_step(args, job, "--train")
        if not exported.is_file():
            export_job(job)
            exported.touch()
    if not (job.out / "evaluation.csv").is_file():
        subprocess_step(args, job, "--evaluate")


def main(argv: list[str] | None = None) -> None:
    """Run the comparison, a single job, or a standalone cost probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_task_arguments(parser, OUTPUT)
    parser.add_argument("--device", default="cuda")
    resets = parser.add_mutually_exclusive_group()
    resets.add_argument("--liver", action="store_true", help="Sample resets from a liver table")
    add_liver_arguments(parser)
    resets.add_argument("--rand", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    worker = parser.add_mutually_exclusive_group()
    worker.add_argument("--train", metavar="JOB")
    worker.add_argument("--evaluate", metavar="JOB")
    args = parser.parse_args(argv)
    validate_liver_arguments(parser, args)
    settings = SessionCDSpec()
    if args.rand:
        settings = SessionRandSpec()
        if args.out == OUTPUT:
            args.out = RAND_OUTPUT
    if args.liver:
        settings = SessionLiverSpec()
        if args.out == OUTPUT:
            args.out = LIVER_OUTPUT
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Session C/D requires a CUDA GPU on the Isaac host")
    torch.set_num_threads(1)
    root = args.out / "smoke" if args.smoke else args.out
    training = jobs(root, settings)
    probe = next(job for job in training if job.combo == settings.combos[-1])
    if args.estimate:
        train(args, probe, settings)
        return
    baseline = [
        Job("pid_kalman", "", seed, root / f"pid_kalman_seed{seed}") for seed in settings.seeds
    ]
    runs = [probe, baseline[0]] if args.smoke else training + baseline
    name = args.train or args.evaluate
    if name is None:
        for job in runs:
            run_job(args, job)
        return
    selected = {job.out.name: job for job in runs if args.evaluate or job.combo != "pid_kalman"}
    if name not in selected:
        parser.error(f"Unknown job {name}")
    job = selected[name]
    if args.evaluate:
        evaluate_job(args, job, settings)
    elif not (job.out / "trained.done").is_file():
        train(args, job, settings)


if __name__ == "__main__":
    main()
