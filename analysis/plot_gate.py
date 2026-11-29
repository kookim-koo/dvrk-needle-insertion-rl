"""Plot gate, insertion progress, and tissue speed for one episode per lesion."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from common.scenario import load_scenario
from common.task_spec import MotionSpec, TaskSpec
from light_env.needle_env import NeedleInsertionEnv
from training.policy_controller import PolicyController


def plot_gate(checkpoint: Path, out: Path, seed: int = 0) -> None:
    """Save RETRACT rollout traces using train motion and checkpoint imaging.

    Time is in seconds, tissue speed in mm/s in the RCM frame, and progress is
    the fraction of the planned insertion depth (clipped at the entry plane).
    """
    spec = TaskSpec()
    policy = PolicyController(str(checkpoint), spec)
    if not policy.uses_gate:
        raise ValueError("Gate diagnostics require a gated checkpoint")
    spec = replace(spec, motion=MotionSpec.imaging(policy.config.get("imaging", "optimistic")))
    scenario = load_scenario(policy.config["scenario"])
    env = NeedleInsertionEnv(scenario, spec, 1, seed=seed, retract=True)
    lesions = env.lesion_table.tolist()
    fig, axes = plt.subplots(
        3, len(lesions), squeeze=False, sharex="col", figsize=(4 * len(lesions), 7)
    )
    for column, lesion in enumerate(lesions):
        obs = env.reset(lesion_id=lesion)
        times, gates, progress, speeds = [], [], [], []
        while True:
            time = env.time_s
            dt = spec.control.dt
            displacement_rcm = env.motion.offset(time + dt) - env.motion.offset(time)
            action, gate = policy.act(obs, env.state_info())
            times.append(time.item())
            gates.append(gate.item() if env.phase.item() == env.INSERT else float("nan"))
            progress.append(env.progress.clamp_min(0).item())
            speeds.append(displacement_rcm.norm().item() / dt * 1000)
            obs, _, terminated, truncated, _ = env.step(action, gate)
            if (terminated | truncated).item():
                break
        axes[0, column].set_title(f"Lesion {lesion}")
        for ax, values, label in zip(
            axes[:, column],
            (gates, progress, speeds),
            ("INSERT gate", "Progress", "Tissue speed (mm/s)"),
            strict=True,
        ):
            ax.plot(times, values)
            ax.set_ylabel(label)
        axes[-1, column].set_xlabel("Time (s)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    """Generate the diagnostic plot on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", default=Path("outputs/gate.png"), type=Path)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plot_gate(args.checkpoint, args.out, args.seed)


if __name__ == "__main__":
    main()
