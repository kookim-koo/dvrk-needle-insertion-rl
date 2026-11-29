"""Run `python -m analysis.plot_motion` to save 20 s of four rcm trajectories."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.target_motion import RespiratoryMotion
from common.task_spec import TaskSpec


def main() -> None:
    """Save respiratory translations in human-facing millimeters to outputs/."""
    spec = TaskSpec.default()
    motion = RespiratoryMotion(spec.motion, 4, "cpu", torch.Generator().manual_seed(3))
    times = torch.arange(0, 20, spec.control.dt)
    offsets_mm = torch.stack([motion.offset(t.expand(4)) for t in times]) * 1000
    figure, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 8))
    for env, axis in enumerate(axes):
        axis.plot(times, offsets_mm[:, env], label=["x", "y", "z"])
        axis.set_ylabel(f"Env {env} (mm)")
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    figure.savefig("outputs/motion.png")
    plt.close(figure)


if __name__ == "__main__":
    main()
