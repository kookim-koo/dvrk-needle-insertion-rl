"""Exercise matched Isaac PNG and trajectory output with a CPU task."""

import subprocess
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from math import hypot
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cloud.session_b import record_isaac, visual_check
from cloud.session_cd.train_isaac import jobs
from common.task_spec import (
    RandomizationSpec,
    SessionCDSpec,
    SessionLiverSpec,
    SessionRandSpec,
    VideoSpec,
)
from evaluation import evaluate as evaluator
from evaluation.trajectory import load_trajectory
from isaac_task.tissue_wireframe import tissue_edge_layout
from light_env.needle_env import NeedleInsertionEnv


def test_recording_look_spec():
    video = VideoSpec()
    assert video.tissue_edge_width_m > 0
    for color in (video.tissue_color_rgb, video.lesion_color_rgb):
        assert all(0 <= channel <= 1 for channel in color)


@pytest.mark.parametrize("num_envs", [1, 3])
def test_tissue_edge_layout(num_envs):
    size_tissue_m = torch.tensor([0.08, 0.06, 0.04])
    offsets_tissue_m, indices = tissue_edge_layout(size_tissue_m, num_envs)
    assert offsets_tissue_m.shape == (num_envs * 12, 3)
    assert indices.tolist() == ([0] * 4 + [1] * 4 + [2] * 4) * num_envs
    offsets_tissue_m = offsets_tissue_m.reshape(num_envs, 12, 3)
    torch.testing.assert_close(offsets_tissue_m, offsets_tissue_m[0].expand_as(offsets_tissue_m))
    assert offsets_tissue_m[0].unique(dim=0).shape == (12, 3)
    half_size_tissue_m = size_tissue_m / 2
    expected_abs_tissue_m = (1 - torch.eye(3)) * half_size_tissue_m
    torch.testing.assert_close(
        offsets_tissue_m[0].abs(), expected_abs_tissue_m.repeat_interleave(4, dim=0)
    )


def test_key_light_direction():
    direction_world = visual_check.key_light_direction_world(VideoSpec().key_light_angles_rad)
    assert hypot(*direction_world) == pytest.approx(1)
    assert direction_world[2] < 0


@pytest.mark.parametrize("framing", ["default", "diagonal", "override", "grid", "grid_batched"])
def test_setup_camera(monkeypatch, framing):
    video = VideoSpec()
    calls = []
    lights = {}

    def light_cfg(**kwargs):
        def spawn(path, cfg, *, orientation=None):
            lights[path] = cfg, orientation

        return SimpleNamespace(func=spawn, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "isaaclab.sim",
        SimpleNamespace(DomeLightCfg=light_cfg, DistantLightCfg=light_cfg),
    )
    surface_rcm = torch.tensor([0.125, 0.25, 0.5])
    if framing == "grid_batched":
        surface_rcm = torch.stack((surface_rcm, 2 * surface_rcm))
    psm = object()

    def transform_points(points_rcm, mapping):
        assert points_rcm is surface_rcm
        assert mapping is psm
        return points_rcm.flip(-1)

    monkeypatch.setattr(visual_check, "transform_points", transform_points)
    viewer = SimpleNamespace(cam_prim_path="/Camera", resolution=(10, 10))
    task = SimpleNamespace(
        cfg=SimpleNamespace(viewer=viewer),
        core=SimpleNamespace(surface_rcm=surface_rcm, size_tissue=torch.tensor([3.0, 4.0, 0.0])),
        psm=psm,
        scene=SimpleNamespace(env_origins=torch.tensor([[0.5, 0.25, 0.125], [2.5, 1.25, 0.625]])),
        sim=SimpleNamespace(set_camera_view=lambda *args: calls.append(args)),
        render=lambda: calls.append("render"),
    )
    if framing in ("grid", "grid_batched"):
        eye_world_m, target_world_m = visual_check.setup_camera(
            task,
            grid=True,
            eye_offset_world_m=(1.0, -2.0, 3.0),
            target_offset_world_m=(0.0, 1.0, -1.0),
        )
        if framing == "grid_batched":
            assert eye_world_m == (3.25, -0.875, 3.5625)
            assert target_world_m == (2.25, 2.125, -0.4375)
        else:
            assert eye_world_m == (3.0, -1.0, 3.5)
            assert target_world_m == (2.0, 2.0, -0.5)
    elif framing == "override":
        eye_world_m, target_world_m = visual_check.setup_camera(
            task,
            (20, 30),
            eye_offset_world_m=(1.0, -2.0, 3.0),
            target_offset_world_m=(0.0, 1.0, -1.0),
        )
        assert (eye_world_m, target_world_m) == ((2.0, -1.5, 3.25), (1.0, 1.5, -0.75))
        assert viewer.resolution == (20, 30)
    elif framing == "diagonal":
        eye_world_m, target_world_m = visual_check.setup_camera(task, eye_offset_world_m=None)
        assert eye_world_m == (6.0, 5.5, 5.25)
        assert target_world_m == pytest.approx(
            tuple(
                a + b
                for a, b in zip((1.0, 0.5, 0.25), video.camera_target_offset_world_m, strict=True)
            )
        )
        assert viewer.resolution == (10, 10)
    else:
        eye_world_m, target_world_m = visual_check.setup_camera(task)
        assert eye_world_m == pytest.approx((1.12, 0.62, 0.35))
        assert target_world_m == pytest.approx(
            tuple(
                a + b
                for a, b in zip((1.0, 0.5, 0.25), video.camera_target_offset_world_m, strict=True)
            )
        )
        assert viewer.resolution == (10, 10)
    assert calls == [(eye_world_m, target_world_m, "/Camera"), "render"]
    dome, _ = lights["/World/Light"]
    assert dome.intensity == video.dome_light_intensity
    assert dome.visible_in_primary_ray is False
    key, orientation = lights["/World/KeyLight"]
    assert key.intensity == video.key_light_intensity
    w, x, y, z = orientation
    ray_world = (-2 * (x * z + w * y), 2 * (w * x - y * z), 2 * (x * x + y * y) - 1)
    assert ray_world == pytest.approx(
        visual_check.key_light_direction_world(video.key_light_angles_rad)
    )


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("rand", [False, True])
def test_recording(tmp_path, monkeypatch, capsys, preview, override, grid, rand):
    video = VideoSpec()
    opened, controllers, cameras, control_steps = [], [], [], []
    expected_randomization = RandomizationSpec() if rand else None

    class FakeTask:
        device = "cpu"

        def factory(
            self,
            scenario,
            spec,
            num_envs,
            device,
            seed,
            *,
            motion_spec,
            retract,
            randomization=None,
        ):
            assert randomization == expected_randomization
            self.step = 0
            motion = replace(motion_spec, horizon_s=4 * spec.control.dt)
            env = NeedleInsertionEnv(
                scenario, spec, num_envs, device, seed, motion_spec=motion, retract=retract
            )
            step = env.step

            def advance(*args):
                self.step += 1
                control_steps.append(self.step)
                return step(*args)

            env.step = advance
            return env

        def render(self):
            return np.full((3, 4, 3), self.step, dtype=np.uint8)

    @contextmanager
    def open_task(
        args, *, visual, num_envs, env_spacing_m, seed, scenario, app_running, randomization
    ):
        assert randomization == expected_randomization
        assert visual and app_running
        opened.append((num_envs, env_spacing_m, seed))
        yield FakeTask()

    def make_controller(name, spec):
        controllers.append(name)
        return original("pid_kalman", spec)

    original = evaluator.make_controller
    monkeypatch.setattr(evaluator, "make_controller", make_controller)
    monkeypatch.setattr(record_isaac, "open_task", open_task)
    monkeypatch.setattr(record_isaac, "launch_isaac", lambda **kwargs: nullcontext())

    def setup_camera(task, resolution, *, grid, eye_offset_world_m, target_offset_world_m):
        cameras.append((resolution, grid, eye_offset_world_m, target_offset_world_m))
        return (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)

    monkeypatch.setattr(record_isaac, "setup_camera", setup_camera)
    monkeypatch.setitem(
        sys.modules, "isaac_task.needle_task", SimpleNamespace(EvaluationAdapter=lambda task: task)
    )

    checkpoint = tmp_path / "ppo_mlp_us_fast_seed0" / "policy.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    checkpoint.with_name("config.yaml").write_text(
        "scenario: scenarios/liver_biopsy.yaml\nimaging: us_fast\n"
    )
    out = tmp_path / "out"
    args = ["--calibration", "unused", "--out", str(out), "--policy", str(checkpoint)]
    eye_offset_world_m = video.camera_eye_offset_world_m
    target_offset_world_m = video.camera_target_offset_world_m
    if grid:
        args += [str(tmp_path / "ignored.pt"), "--grid"]
        eye_offset_world_m = video.grid_camera_eye_offset_world_m
        target_offset_world_m = video.grid_camera_target_offset_world_m
    if override:
        args += ["--eye", "0.1", "-0.2", "0.3", "--target", "-0.04", "0.05", "0.06"]
        args += ["--spacing", "0.8"]
        eye_offset_world_m = (0.1, -0.2, 0.3)
        target_offset_world_m = (-0.04, 0.05, 0.06)
    if rand:
        args += ["--rand"]
    record_isaac.main([*args, "--preview"] if preview else args)
    count = 1 if preview or grid else 2
    n = video.grid_num_envs if grid else video.record_num_envs
    spacing_m = video.grid_env_spacing_m if grid else None
    if grid and override:
        spacing_m = 0.8
    assert opened == [(n, spacing_m, video.record_seed)] * count
    assert (
        cameras
        == [(video.record_frame_size, grid, eye_offset_world_m, target_offset_world_m)] * count
    )
    if preview:
        preview_path = out / ("grid_preview.png" if grid else "preview.png")
        assert list(out.rglob("*")) == [preview_path]
        with Image.open(preview_path) as image:
            assert not np.asarray(image).any()
        assert not controllers
        assert "Camera eye (1.0, 2.0, 3.0), target (4.0, 5.0, 6.0) (world meters)" in (
            capsys.readouterr().out
        )
        return

    if grid:
        assert controllers == [f"policy:{checkpoint.resolve()}"]
        assert list(out.iterdir()) == [out / "grid"]
        frames = sorted((out / "grid" / "frames").iterdir())
        assert len(frames) == len(control_steps) > 1
        for step, frame in enumerate(frames):
            assert frame.name == f"step_{step:05d}.png"
            with Image.open(frame) as image:
                assert np.all(np.asarray(image) == step + 1)
        return

    assert controllers == ["pid_kalman", f"policy:{checkpoint.resolve()}"]
    recordings = []
    for controller in ("pid_kalman", "ppo_mlp"):
        directory = out / controller
        trajectory, meta = load_trajectory(directory / "slot_0.npz")
        assert meta["seed"] == video.record_seed
        assert meta["imaging"] == video.record_imaging
        assert meta["condition"] == video.record_condition
        frames = sorted((directory / "slot_0_frames").glob("*.png"))
        assert len(frames) == len(trajectory["step"]) > 1
        for step, frame in enumerate(frames):
            assert frame.name == f"step_{step:05d}.png"
            with Image.open(frame) as image:
                assert np.all(np.asarray(image) == step)
        recordings.append((trajectory["tip_rcm"][0], meta["lesion_id"]))
    np.testing.assert_array_equal(recordings[0][0], recordings[1][0])
    assert recordings[0][1] == recordings[1][1]


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize(
    ("mode", "family"),
    [
        ("fixed", None),
        ("rand", None),
        ("liver", None),
        ("fixed", "cd"),
        ("fixed", "liver"),
        ("liver", "rand"),
    ],
)
def test_isaac_out_selects_em_checkpoints(tmp_path, monkeypatch, grid, mode, family):
    isaac_out = tmp_path / "isaac"
    seed = VideoSpec().record_seed
    selected = []
    specs = (replace(SessionCDSpec(), imaging=("em",)), SessionRandSpec(), SessionLiverSpec())
    rand = mode == "rand"
    table = object() if mode == "liver" else None
    monkeypatch.setattr(record_isaac.LiverTable, "load", lambda path: table)
    for job in [job for spec in specs for job in jobs(isaac_out, spec)]:
        job.out.mkdir(parents=True)
        (job.out / "policy.pt").touch()
        (job.out / "config.yaml").write_text(
            f"scenario: scenarios/liver_biopsy.yaml\nimaging: {job.imaging}\n"
        )
        expected_combos = {
            "cd": ("ppo_tcn",) if grid else SessionCDSpec().combos,
            "rand": ("ppo_tcn_rand",),
            "liver": ("ppo_tcn_liver",),
        }
        expected_combo = job.combo in expected_combos[family or ("cd" if mode == "fixed" else mode)]
        if expected_combo and job.imaging == "em" and job.seed == seed:
            selected.append(f"policy:{(job.out / 'policy.pt').resolve()}")
    recorded = []
    monkeypatch.setattr(record_isaac, "launch_isaac", lambda **kwargs: nullcontext())
    monkeypatch.setattr(
        record_isaac,
        "open_task",
        lambda *args, **kwargs: nullcontext(SimpleNamespace(device="cpu", factory=None)),
    )
    monkeypatch.setitem(
        sys.modules, "isaac_task.needle_task", SimpleNamespace(EvaluationAdapter=lambda task: task)
    )
    monkeypatch.setattr(
        record_isaac,
        "evaluate",
        lambda controller, *args, **kwargs: recorded.append(
            (controller, kwargs["imaging"], kwargs["randomize"], kwargs["liver_table"])
        ),
    )
    record_isaac.main(
        [
            "--calibration",
            "unused",
            "--out",
            str(tmp_path / "out"),
            "--isaac-out",
            str(isaac_out),
            "--imaging",
            "em",
            "--seed",
            str(seed + 1),
            *(["--rand"] if rand else []),
            *(["--liver"] if mode == "liver" else []),
            *(["--liver-table", "table.npz", "--liver-mesh", "liver.stl"] if not rand else []),
            *(["--checkpoints", family] if family else []),
            *(["--grid"] if grid else []),
        ]
    )
    assert selected
    expected = selected if grid else ["pid_kalman", *selected]
    assert recorded == [(controller, "em", rand, table) for controller in expected]
    if rand and not grid:
        assert {path.name for path in (tmp_path / "out").iterdir()} == {
            "pid_kalman",
            "ppo_tcn_rand",
        }


@pytest.mark.parametrize("isaac_out", [False, True])
def test_grid_requires_policy(tmp_path, capsys, isaac_out):
    args = ["--calibration", "unused", "--out", str(tmp_path / "out"), "--grid"]
    if isaac_out:
        args += ["--isaac-out", str(tmp_path / "empty")]
    with pytest.raises(SystemExit) as exc:
        record_isaac.main(args)
    assert exc.value.code == 2
    assert "--grid requires --policy or a ppo_tcn checkpoint" in capsys.readouterr().err


def test_shell_syntax():
    subprocess.run(["bash", "-n", "cloud/session_b/run_all.sh"], check=True)


def test_lights_spawn_once_per_stage(monkeypatch):
    spawned = []

    def light_cfg(**kwargs):
        return SimpleNamespace(func=lambda path, cfg, **kw: spawned.append(path), **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "isaaclab.sim",
        SimpleNamespace(DomeLightCfg=light_cfg, DistantLightCfg=light_cfg),
    )
    monkeypatch.setattr(visual_check, "transform_points", lambda points, mapping: points)
    existing = set()

    def get_prim(path):
        return SimpleNamespace(IsValid=lambda: path in existing)

    task = SimpleNamespace(
        cfg=SimpleNamespace(viewer=SimpleNamespace(cam_prim_path="/Camera", resolution=(1, 1))),
        core=SimpleNamespace(surface_rcm=torch.zeros(3), size_tissue=torch.ones(3)),
        psm=object(),
        scene=SimpleNamespace(env_origins=torch.zeros(1, 3)),
        sim=SimpleNamespace(
            set_camera_view=lambda *args: None, stage=SimpleNamespace(GetPrimAtPath=get_prim)
        ),
        render=lambda: None,
    )
    visual_check.setup_camera(task)
    assert spawned == ["/World/Light", "/World/KeyLight"]
    existing.update(spawned)
    visual_check.setup_camera(task)
    assert spawned == ["/World/Light", "/World/KeyLight"]


def test_remove_visuals_drops_stale_markers():
    from cloud.session_b import check_psm

    prims = {check_psm.VISUALS_PRIM}
    stage = SimpleNamespace(
        GetPrimAtPath=lambda path: SimpleNamespace(IsValid=lambda: path in prims),
        RemovePrim=prims.discard,
    )
    task = SimpleNamespace(sim=SimpleNamespace(stage=stage))
    check_psm.remove_visuals(task)
    assert not prims
    check_psm.remove_visuals(task)  # Already gone: no error.
    check_psm.remove_visuals(SimpleNamespace(sim=SimpleNamespace()))  # No stage: no error.
