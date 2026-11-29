"""Resumable session A orchestration; no ROS, Isaac or CUDA requirement."""

import argparse
import json
import math
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from itertools import product
from pathlib import Path

import torch
import yaml

from analysis.summarize_runs import summarize_runs
from common.scenario import load_scenario
from common.task_spec import MotionSpec, TaskSpec
from evaluation.evaluate import CONDITIONS, evaluate
from export.check_equivalence import check_equivalence
from export.export_onnx import export_onnx
from light_env.needle_env import NeedleInsertionEnv
from training.train import train


def benchmark() -> None:
    """Measure batched environment transitions per second for ten seconds."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if device == "cuda" else "CPU (no CUDA)")
    torch.set_num_threads(1)
    cfg = yaml.safe_load(Path("training/configs/ppo_mlp.yaml").read_text())
    env = NeedleInsertionEnv(load_scenario(cfg["scenario"]), TaskSpec(), cfg["num_envs"], device)
    action = torch.zeros(cfg["num_envs"], 3, device=device)
    start, transitions = time.perf_counter(), 0
    while time.perf_counter() - start < 10:
        env.step(action)
        if device == "cuda":
            torch.cuda.synchronize()
        transitions += cfg["num_envs"]
    print(f"{transitions / (time.perf_counter() - start):.1f} environment steps/s")


def run(args: argparse.Namespace) -> None:
    """Train, evaluate and export; completion markers follow successful writes only."""
    if args.seeds < 1 or not math.isfinite(args.steps_scale) or args.steps_scale <= 0:
        raise ValueError("seeds and steps-scale must be positive")
    device = "cpu" if args.dry_run else args.device
    torch.set_num_threads(1)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    configs = sorted(Path("training/configs").glob("*.yaml"))
    names = {p.stem for p in configs}
    selected = set(args.only.split(",")) if args.only is not None else names
    if not selected <= names:
        raise ValueError(f"Unknown combos: {sorted(selected - names)}")
    configs = [
        p for p in configs if p.stem in selected and (not args.combo or p.stem == args.combo)
    ]
    if not configs:
        raise ValueError("No combos selected")
    profiles = list(dict.fromkeys(args.imaging.split(",")))
    for profile in profiles:
        MotionSpec.validate_training_imaging(profile)
    eval_profiles = list(dict.fromkeys(args.eval_imaging.split(",")))
    for profile in eval_profiles:
        if profile not in MotionSpec.ALL_IMAGING:
            raise ValueError(f"Unknown evaluation imaging profile: {profile}")
    manifest = dict(
        imaging=profiles,
        eval_imaging=eval_profiles,
        seeds=args.seeds,
        steps_scale=args.steps_scale,
        dry_run=args.dry_run,
        device=device,
        configs={p.stem: p.read_text() for p in configs},
    )
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        previous.setdefault("eval_imaging", list(MotionSpec.DEFAULT_EVAL_IMAGING))
        previous_configs = previous.pop("configs")
        selected_configs = manifest.pop("configs")
        if previous != manifest or any(
            name in previous_configs and previous_configs[name] != source
            for name, source in selected_configs.items()
        ):
            raise ValueError("Output settings differ; use a fresh --out directory")
        # Retain configs for completed combos so re-selecting one still checks its settings.
        manifest["configs"] = previous_configs | selected_configs
    manifest_path.write_text(json.dumps(manifest, indent=2))
    spec = TaskSpec()

    def evaluations(controller: str, out: Path, seed: int, cfg: dict) -> None:
        for mode in ("retract", "no_retract"):
            for imaging, condition in product(eval_profiles, CONDITIONS):
                path = out / "evaluations" / mode / f"{imaging}_{condition}.csv"
                if path.exists():
                    continue
                rows = evaluate(
                    controller,
                    load_scenario(cfg["scenario"]),
                    spec,
                    episodes=cfg["evaluation"]["episodes"],
                    num_envs=cfg["evaluation"]["num_envs"],
                    seed=seed,
                    condition=condition,
                    imaging=imaging,
                    device=device,
                    retract=mode == "retract",
                )
                rows["training_imaging"] = (
                    cfg.get("imaging", "baseline")
                    if controller.startswith("policy:")
                    else "baseline"
                )
                rows["controller"] = out.name.rsplit("_seed", 1)[0]
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                rows.to_csv(temporary, index=False)
                temporary.replace(path)

    for source, profile in product(configs, profiles):
        cfg = yaml.safe_load(source.read_text())
        cfg["imaging"] = profile
        n = cfg["num_envs"]
        cfg["steps"] = max(n, math.ceil(cfg["steps"] * args.steps_scale / n) * n)
        if args.dry_run:
            cfg.update(num_envs=2, steps=16, memory_size=8)
            cfg["evaluation"].update(episodes=1, num_envs=1)
            if cfg["algorithm"] == "ppo":
                cfg["agent"].update(rollouts=8, learning_epochs=1, mini_batches=1)
            else:
                cfg["agent"].update(batch_size=2, random_timesteps=0, learning_starts=0)
        for seed in range(args.seeds):
            out = root / f"{source.stem}_{profile}_seed{seed}"
            out.mkdir(exist_ok=True)
            with (out / "run.log").open("a") as log:
                # stdout stays visible; per-stage records survive interruption.
                log.write(f"start seed={seed} device={device}\n")
            print(f"Running {out.name}", flush=True)
            with (out / "run.log").open("a", buffering=1) as log:
                with redirect_stdout(log), redirect_stderr(log):
                    checkpoint = out / "policy.pt"
                    if not (out / "trained.done").exists():
                        checkpoint = train(cfg, out, seed, device)
                        (out / "trained.done").touch()
                    evaluations(f"policy:{checkpoint.resolve()}", out, seed, cfg)
                    if not (out / "export.done").exists():
                        onnx = export_onnx(
                            checkpoint,
                            out / "policy.onnx",
                            spec=replace(spec, motion=MotionSpec.imaging(profile)),
                        )
                        result = check_equivalence(
                            checkpoint,
                            onnx,
                            spec=replace(spec, motion=MotionSpec.imaging(profile)),
                            seed=seed,
                        )
                        (out / "equivalence.json").write_text(json.dumps(result))
                        (out / "export.done").touch()
    for name in ("oracle", "pid", "pid_kalman", "gating"):
        evaluations(name, root / name, 0, cfg)
    print(summarize_runs(root))


def main() -> None:
    """Resolve session options; dry runs always use CPU and tiny training counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imaging", default="optimistic", help="Comma-separated training profiles")
    parser.add_argument(
        "--eval-imaging",
        default=",".join(MotionSpec.DEFAULT_EVAL_IMAGING),
        help="Comma-separated evaluation profiles",
    )
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/session_a"))
    parser.add_argument(
        "--combo", choices=[p.stem for p in Path("training/configs").glob("*.yaml")]
    )
    parser.add_argument("--only", help="Comma-separated combo names, e.g. ppo_mlp,sac_mlp")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    try:
        benchmark() if args.benchmark else run(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; completed stages retained. Rerun the same command.\n")


if __name__ == "__main__":
    main()
