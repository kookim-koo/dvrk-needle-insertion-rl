"""Render four matched evaluation trajectories as an RCM side view or captured frames."""

import argparse
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from common.scenario import Scenario, load_scenario
from common.task_spec import VideoSpec
from evaluation.trajectory import load_trajectory

VIDEO = VideoSpec()
SCENARIO_PATH = Path(__file__).resolve().parents[1] / "scenarios" / "liver_biopsy.yaml"
MATCH_FIELDS = ("seed", "imaging", "condition", "slot", "spec_hash")
PHASES = ("ALIGN", "INSERT", "HOLD", "RETRACT")
PHASE_COLORS = ("#b8c7d9", "#e9b66f", "#a6cc98", "#cfb6dc")
POSITION_FIELDS = ("tip_rcm", "waypoint_true_rcm", "waypoint_measured_rcm")


@dataclass(frozen=True)
class Trajectory:
    """A T-40 recording with SI arrays in rcm and its adjacent capture directory."""

    path: Path
    arrays: dict[str, np.ndarray]
    metadata: dict
    label: str

    @property
    def frames(self) -> Path:
        return self.path.with_name(f"{self.path.stem}_frames")

    @property
    def steps(self) -> int:
        return len(self.arrays["step"])


def load_comparison(paths: Sequence[Path], labels: Sequence[str] | None = None) -> list[Trajectory]:
    """Load four T-40 trajectories and check that their sidecars describe a matched run."""
    if labels is not None and len(labels) != len(paths):
        raise ValueError("Provide one label per trajectory")
    trajectories = []
    for index, path in enumerate(paths):
        arrays, metadata = load_trajectory(path)
        label = metadata["controller"] if labels is None else labels[index]
        trajectories.append(Trajectory(path, arrays, metadata, label))
    _validate(trajectories)
    return trajectories


def _validate(trajectories: Sequence[Trajectory]) -> None:
    if len(trajectories) != 4:
        raise ValueError("Comparison requires four trajectories")
    first = trajectories[0]
    for traj in trajectories:
        for key in MATCH_FIELDS:
            if key not in traj.metadata:
                raise ValueError(f"{traj.path}: missing sidecar field {key}")
            if traj.metadata[key] != first.metadata[key]:
                raise ValueError(
                    f"{traj.path}: mismatched {key} "
                    f"({traj.metadata[key]!r} vs {first.metadata[key]!r})"
                )


def _origin_rcm(traj: Trajectory, scenario: Scenario) -> np.ndarray:
    return traj.arrays.get(
        "tissue_origin_rcm",
        np.broadcast_to(scenario.surface_center_rcm, (traj.steps, 3)),
    )


def _limits_rcm(trajectories: Sequence[Trajectory], scenario: Scenario) -> np.ndarray:
    width, _, depth = scenario.tissue_size_m
    points_rcm = [np.zeros((1, 3))]
    for traj in trajectories:
        origin_rcm = _origin_rcm(traj, scenario)
        points_rcm.extend(traj.arrays[key] for key in POSITION_FIELDS)
        points_rcm.extend((origin_rcm + [-width / 2, 0, 0], origin_rcm + [width / 2, 0, depth]))
    points_mm = np.concatenate(points_rcm)[:, [0, 2]] * 1000
    low_mm, high_mm = points_mm.min(axis=0), points_mm.max(axis=0)
    margin_mm = (high_mm - low_mm) * 0.05
    return np.array([low_mm - margin_mm, high_mm + margin_mm]).T


def _draw_side(
    ax: Axes, traj: Trajectory, step: int, scenario: Scenario, limits_rcm_mm: np.ndarray, color: str
) -> None:
    width_mm, _, depth_mm = np.asarray(scenario.tissue_size_m) * 1000
    origin_rcm = _origin_rcm(traj, scenario)[step]
    x_mm, _, z_mm = origin_rcm * 1000
    ax.add_patch(
        Rectangle(
            (x_mm - width_mm / 2, z_mm),
            width_mm,
            depth_mm,
            facecolor="#f8ede8",
            edgecolor="#9b7569",
        )
    )
    lesion = next(item for item in scenario.lesions if item.id == traj.metadata["lesion_id"])
    center_rcm_mm = (origin_rcm + lesion.center_tissue) * 1000
    ax.add_patch(Circle(center_rcm_mm[[0, 2]], lesion.diameter_m * 500, color="#bd6c79"))
    tip_rcm_mm, true_rcm_mm, measured_rcm_mm = (
        traj.arrays[key][step, [0, 2]] * 1000 for key in POSITION_FIELDS
    )
    ax.plot([0, tip_rcm_mm[0]], [0, tip_rcm_mm[1]], color=color, marker="o", markersize=3)
    ax.plot(*true_rcm_mm, marker="+", color="black", markersize=9)
    ax.plot(*measured_rcm_mm, marker="x", color="black", alpha=0.4)
    ax.set(
        xlim=limits_rcm_mm[0], ylim=limits_rcm_mm[1, ::-1], xlabel="RCM x (mm)", ylabel="RCM z (mm)"
    )
    ax.set_aspect("equal", adjustable="box", anchor="E")


def _panel(
    ax: Axes, traj: Trajectory, step: int, scenario: Scenario, limits_rcm_mm: np.ndarray, color: str
) -> None:
    index = min(step, traj.steps - 1)
    arrays = traj.arrays
    frame = traj.frames / f"step_{arrays['step'][index]:05d}.png"
    if frame.is_file():
        ax.imshow(mpimg.imread(frame))
        ax.set_axis_off()
    else:
        _draw_side(ax, traj, index, scenario, limits_rcm_mm, color)
    overlay = (
        f"{traj.label}  ·  {PHASES[arrays['phase'][index]]}\n"
        f"error_mm {arrays['error_m'][index] * 1000:.2f}\n"
        f"damage_mm {arrays['damage_m'][index] * 1000:.2f}"
    )
    if step >= traj.steps - 1:
        metrics = traj.metadata["final_metrics"]
        result = "Success" if metrics["success"] else "Fail"
        target_mm = metrics["target_error_mm"]
        target = "—" if target_mm is None else f"{target_mm:.2f}"
        overlay += (
            f"\n{result}\ntarget_error_mm {target}\nfinal damage_mm {metrics['damage_mm']:.2f}"
        )
    ax.text(
        0.02,
        0.98,
        overlay,
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color=color,
        bbox=dict(facecolor="white", edgecolor=color, alpha=0.92),
    )


def _error_graph(ax: Axes, trajectories: Sequence[Trajectory]) -> None:
    longest = max(trajectories, key=lambda traj: traj.steps)
    time_s = longest.arrays["time_s"]
    dt = 1 / VIDEO.fps
    for lane, (traj, color) in enumerate(zip(trajectories, VIDEO.controller_colors, strict=True)):
        times_s = traj.arrays["time_s"]
        phase = traj.arrays["phase"]
        changes = np.flatnonzero(np.diff(phase)) + 1
        edges = np.r_[0, changes, traj.steps]
        ax.plot(times_s, traj.arrays["error_m"] * 1000, label=traj.label, color=color)
        top = 1 - lane * 0.04
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            end_s = times_s[stop] if stop < traj.steps else times_s[-1] + dt
            ax.axvspan(
                times_s[start],
                end_s,
                ymin=top - 0.035,
                ymax=top,
                color=PHASE_COLORS[phase[start]],
                linewidth=0,
            )
    ax.set(xlabel="Time (s)", ylabel="Error (mm)", xlim=(time_s[0], time_s[-1] + dt))
    ax.set_ylim(top=ax.get_ylim()[1] + np.ptp(ax.get_ylim()) * 0.25)
    controllers = ax.legend(loc="upper left", bbox_to_anchor=(0, 0.84), ncols=2, fontsize=8)
    ax.add_artist(controllers)
    phases = [
        Patch(color=color, label=name) for name, color in zip(PHASES, PHASE_COLORS, strict=True)
    ]
    ax.legend(handles=phases, loc="upper right", bbox_to_anchor=(1, 0.84), ncols=2, fontsize=8)


def _layout(trajectories: Sequence[Trajectory]) -> tuple[Figure, Line2D]:
    fig = Figure(figsize=VIDEO.figsize, dpi=VIDEO.dpi, layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, 0.8))
    for panel in range(len(trajectories)):
        fig.add_subplot(grid[panel // 2, panel % 2])
    graph = fig.add_subplot(grid[2, :])
    _error_graph(graph, trajectories)
    return fig, graph.axvline(0, color="black", linewidth=1)


def _draw_frame(
    fig: Figure,
    cursor: Line2D,
    trajectories: Sequence[Trajectory],
    step: int,
    scenario: Scenario,
    limits_rcm_mm: np.ndarray,
) -> None:
    longest = max(trajectories, key=lambda traj: traj.steps)
    if not 0 <= step < longest.steps:
        raise ValueError(f"Step {step} is outside the comparison")
    for ax, traj, color in zip(fig.axes[:4], trajectories, VIDEO.controller_colors, strict=True):
        ax.clear()
        _panel(ax, traj, step, scenario, limits_rcm_mm, color)
    time_s = longest.arrays["time_s"][step]
    cursor.set_xdata([time_s, time_s])


def compose_frame(trajectories: Sequence[Trajectory], step: int) -> Figure:
    """Return one comparison frame with time in seconds and rcm positions in millimeters."""
    _validate(trajectories)
    scenario = load_scenario(SCENARIO_PATH)
    fig, cursor = _layout(trajectories)
    _draw_frame(fig, cursor, trajectories, step, scenario, _limits_rcm(trajectories, scenario))
    return fig


def write_video(trajectories: Sequence[Trajectory], output: Path) -> None:
    """Encode the comparison as an MP4 at the configured playback rate."""
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg was not found on PATH; use --still to render a PNG without it")
    _validate(trajectories)
    scenario = load_scenario(SCENARIO_PATH)
    limits_rcm_mm = _limits_rcm(trajectories, scenario)
    writer = FFMpegWriter(fps=VIDEO.fps * VIDEO.playback_speed)
    fig, cursor = _layout(trajectories)
    with matplotlib.rc_context({"animation.ffmpeg_path": "ffmpeg"}):
        with writer.saving(fig, output, VIDEO.dpi):
            for step in range(max(traj.steps for traj in trajectories)):
                _draw_frame(fig, cursor, trajectories, step, scenario, limits_rcm_mm)
                writer.grab_frame()


def main(argv: Sequence[str] | None = None) -> None:
    """Render an MP4, a still PNG, or both from four T-40 trajectory paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", nargs=4, type=Path)
    parser.add_argument("--labels", nargs=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--still", nargs=2, metavar=("STEP", "PNG"))
    args = parser.parse_args(argv)
    if args.out is None and args.still is None:
        parser.error("provide --out, --still, or both")
    try:
        trajectories = load_comparison(args.trajectories, args.labels)
        if args.still is not None:
            step, png = args.still
            compose_frame(trajectories, int(step)).savefig(png, format="png")
        if args.out is not None:
            write_video(trajectories, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
