"""Record one retract-enabled oracle episode per lesion."""

import csv
from itertools import count
from math import cos, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from cloud.session_b.check_psm import open_task, task_arguments
from cloud.session_b.convert_psm import OUTPUT
from common.scenario import load_scenario
from common.task_spec import VideoSpec
from isaac_task.psm_mapping import transform_points
from light_env.oracle import OracleController

if TYPE_CHECKING:
    from isaac_task.needle_task import NeedleTask


def key_light_direction_world(angles_rad: tuple[float, float]) -> tuple[float, float, float]:
    """Return the world unit ray direction from the source elevation and azimuth in radians."""
    elevation_rad, azimuth_rad = angles_rad
    horizontal = cos(elevation_rad)
    return (-horizontal * cos(azimuth_rad), -horizontal * sin(azimuth_rad), -sin(elevation_rad))


def _spawn_light_once(task: "NeedleTask", path: str, cfg, **kwargs) -> None:
    """Spawn a light unless an earlier recording in the same app already added it."""
    stage = getattr(task.sim, "stage", None)
    if stage is not None and stage.GetPrimAtPath(path).IsValid():
        return
    cfg.func(path, cfg, **kwargs)


def setup_camera(
    task: "NeedleTask",
    resolution: tuple[int, int] | None = None,
    *,
    grid: bool = False,
    eye_offset_world_m: tuple[float, float, float] | None = VideoSpec().camera_eye_offset_world_m,
    target_offset_world_m: tuple[float, float, float] = VideoSpec().camera_target_offset_world_m,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Frame the grid or slot 0 tissue and return eye and target in world meters."""
    from isaaclab.sim import DistantLightCfg, DomeLightCfg

    # TODO(T-46): verify wireframe alignment, lesion visibility, and exposure in the cloud capture.
    video = VideoSpec()
    dome = DomeLightCfg(intensity=video.dome_light_intensity, visible_in_primary_ray=False)
    _spawn_light_once(task, "/World/Light", dome)
    key = DistantLightCfg(intensity=video.key_light_intensity)
    x_world, y_world, z_world = key_light_direction_world(video.key_light_angles_rad)
    # Shortest rotation from the USD light's local -Z axis to the downward world ray.
    w = sqrt((1 - z_world) / 2)
    orientation = (w, y_world / (2 * w), -x_world / (2 * w), 0.0)
    _spawn_light_once(task, "/World/KeyLight", key, orientation=orientation)
    camera = task.cfg.viewer
    if resolution is not None:
        camera.resolution = resolution
    core = task.core
    origins_world = task.scene.env_origins
    surfaces_world = transform_points(core.surface_rcm, task.psm) + origins_world
    if grid:
        center_world = surfaces_world.mean(dim=0)
    else:
        # Randomized tasks keep one tissue surface per environment; frame slot 0.
        center_world = surfaces_world[0] if surfaces_world.ndim == 2 else surfaces_world
    eye_world = center_world + (
        core.size_tissue.norm()
        if eye_offset_world_m is None
        else center_world.new_tensor(eye_offset_world_m)
    )
    target_world = center_world + center_world.new_tensor(target_offset_world_m)
    eye_world_m, target_world_m = tuple(eye_world.tolist()), tuple(target_world.tolist())
    task.sim.set_camera_view(eye_world_m, target_world_m, camera.cam_prim_path)
    task.render()  # The first call attaches the RGB annotator.
    return eye_world_m, target_world_m


def main(argv: list[str] | None = None) -> None:
    """Save camera frames and the phase/error timeline."""
    args = task_arguments(__doc__, OUTPUT / "visual", argv)
    timeline = args.out / "timeline.csv"
    if timeline.is_file():
        return
    from PIL import Image

    video = VideoSpec()
    args.out.mkdir(parents=True, exist_ok=True)
    # TODO(T-27): verify on cloud: viewer framing, lighting and RGB readback.
    with (
        TemporaryDirectory(dir=args.out) as staging,
        open_task(args, visual=True) as task,
        (Path(staging) / timeline.name).open("w", newline="") as stream,
    ):
        core = task.core
        core.retract = True
        oracle = OracleController(core.spec)
        writer = csv.writer(stream)
        writer.writerow(
            (
                "lesion_id time_s phase waypoint_error_mm entry_error_mm "
                "target_error_mm done retract_complete"
            ).split()
        )
        for index, lesion in enumerate(load_scenario(task.cfg.scenario_path).lesions):
            task.cfg.reset_lesion_id = lesion.id
            task.pending = None
            task.reset()
            if index == 0:
                setup_camera(
                    task,
                    eye_offset_world_m=video.camera_eye_offset_world_m,
                    target_offset_world_m=video.camera_target_offset_world_m,
                )
            for frame in count():
                phase = ("ALIGN", "INSERT", "HOLD", "RETRACT")[core.phase.item()]
                action = oracle.act(core.history.get(), core.state_info())
                _, _, terminated, truncated, _ = task.step(action)
                info = task.pending[4]
                done = bool(terminated.item() or truncated.item())
                metrics = (
                    info["final_metrics"]
                    if done
                    else core.episode_metrics(core.lesion_id.new_zeros(1))
                )
                error_mm = (info["waypoint_true_rcm"] - info["tip_rcm"]).norm().item() * 1000
                writer.writerow(
                    (
                        lesion.id,
                        (frame + 1) * task.step_dt,
                        phase,
                        error_mm,
                        metrics["entry_error_mm"].item(),
                        metrics["target_error_mm"].item(),
                        done,
                        done and metrics["retract_complete"].item(),
                    )
                )
                Image.fromarray(task.render()).save(
                    Path(staging) / f"lesion_{lesion.id}_{frame:05d}.png"
                )
                if done:
                    break
        for image in Path(staging).glob("*.png"):
            image.replace(args.out / image.name)
        stream.close()
        (Path(staging) / timeline.name).replace(timeline)


if __name__ == "__main__":
    main()
