"""Comparison overlays, matched sidecars, optional captures and output formats."""

import shutil
import subprocess

import matplotlib.image as mpimg
import numpy as np
import pytest

from analysis.compare_video import VIDEO, compose_frame, load_comparison, main
from evaluation.trajectory import load_trajectory, save_trajectory


@pytest.fixture
def paths(tmp_path):
    paths = []
    for index, count in enumerate((5, 2, 4, 3)):
        path = tmp_path / f"controller_{index}.npz"
        paths.append(path)
        steps = np.arange(count)
        origin_rcm = np.tile([0.0, 0.0, 0.110], (count, 1))
        origin_rcm[:, 0] = steps * 0.002
        waypoint_rcm = origin_rcm + [-0.01, 0.008, 0.015]
        arrays = dict(
            step=steps,
            time_s=steps / VIDEO.fps,
            phase=np.minimum(steps, 3),
            tip_rcm=waypoint_rcm + [0.001, 0.0, 0.0],
            waypoint_true_rcm=waypoint_rcm,
            waypoint_measured_rcm=waypoint_rcm + [0.002, 0.0, 0.0],
            error_m=(steps + 1) / 1000,
            damage_m=steps / 2000,
        )
        if index == 0:
            arrays["tissue_origin_rcm"] = origin_rcm
        save_trajectory(
            path,
            arrays,
            dict(
                controller=path.stem,
                seed=0,
                slot=0,
                imaging="us_fast",
                condition="train",
                spec_hash="test",
                lesion_id=1,
                final_metrics=dict(success=index == 0, target_error_mm=None, damage_mm=0.5),
            ),
        )
    return paths


def test_compose_frame(paths):
    trajectories = load_comparison(paths, ["PID", "MLP", "TCN", "TCN + KF"])
    fig = compose_frame(trajectories, 2)
    assert len(fig.axes) == 5
    assert "PID  ·  HOLD\nerror_mm 3.00\ndamage_mm 1.00" == fig.axes[0].texts[0].get_text()
    finished = fig.axes[1].texts[0].get_text()
    assert "MLP  ·  INSERT\nerror_mm 2.00" in finished
    assert "Fail\ntarget_error_mm —\nfinal damage_mm 0.50" in finished
    assert "Success" in compose_frame(trajectories, 4).axes[0].texts[0].get_text()
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    assert fig.axes[0].patches[0].get_x() == pytest.approx(-26)
    assert fig.axes[1].patches[0].get_x() == pytest.approx(-30)
    assert len(fig.axes[-1].lines) == 5
    np.testing.assert_allclose(fig.axes[-1].lines[-1].get_xdata(), 2 / VIDEO.fps)


@pytest.mark.parametrize(
    ("field", "value"),
    [("seed", 10), ("imaging", "em"), ("condition", "cough"), ("slot", 1), ("spec_hash", "?")],
)
def test_mismatch(paths, field, value):
    arrays, metadata = load_trajectory(paths[1])
    save_trajectory(paths[1], arrays, metadata | {field: value})
    with pytest.raises(ValueError, match=f"mismatched {field}"):
        load_comparison(paths)


def test_optional_frames(paths):
    trajectories = load_comparison(paths)
    frames = trajectories[1].frames
    frames.mkdir()
    pixels = np.full((4, 4, 3), [1.0, 0.0, 0.0])
    mpimg.imsave(frames / "step_00001.png", pixels)
    fig = compose_frame(trajectories, 3)
    np.testing.assert_array_equal(fig.axes[1].images[0].get_array()[..., :3], pixels)
    assert not fig.axes[0].images
    assert len(fig.axes[0].patches) == 2
    assert not compose_frame(trajectories, 0).axes[1].images


def test_still(paths, tmp_path):
    png = tmp_path / "comparison.png"
    main([*map(str, paths), "--still", "2", str(png)])
    width, height = (int(inches * VIDEO.dpi) for inches in VIDEO.figsize)
    assert mpimg.imread(png).shape[:2] == (height, width)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is absent from PATH")
def test_video(paths, tmp_path):
    video = tmp_path / "comparison.mp4"
    main([*map(str, paths), "--out", str(video)])
    frames = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            "scale=4:4",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(frames) == 5 * 4 * 4
