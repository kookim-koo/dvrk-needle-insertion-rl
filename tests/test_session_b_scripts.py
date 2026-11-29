"""Exercise Session B entry points without importing Isaac."""

import argparse
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from cloud.session_b import check_psm, convert_psm, visual_check
from common.task_spec import PSMCheckSpec, PSMSpec


def test_script_arguments(monkeypatch):
    subprocess.run(["bash", "-n", "cloud/session_b/setup.sh"], check=True)
    monkeypatch.setitem(sys.modules, "isaaclab.app", ModuleType("isaaclab.app"))
    for script in (convert_psm, check_psm, visual_check):
        with pytest.raises(SystemExit) as error:
            script.main(["--help"])
        assert error.value.code == 0
        with pytest.raises(SystemExit) as error:
            script.main([])
        assert error.value.code == 2


@pytest.mark.parametrize(
    "critical_conflict",
    [
        "",
        "isaacsim-core 5.1.0 has requirement psutil==6.0.0, but you have psutil 7.0.0.",
        "some-plugin 1.0 requires Torch>=2.7, but you have torch 2.6 which is incompatible.",
        "some-plugin 1.0 requires onnxruntime, which is not installed.",
    ],
)
def test_setup_dependency_check(critical_conflict):
    unrelated_conflicts = [
        "httpx2 2.16.2 requires idna>=3.18, but you have idna 3.10 which is incompatible.",
        "pytest 9.2.0 has requirement packaging>=24, but you have packaging 23.0.",
        "huggingface-hub 1.0 has requirement click>=8, but you have click 7.1.",
    ]
    result = subprocess.run(
        [sys.executable, "cloud/session_b/check_dependencies.py"],
        input="\n".join([*unrelated_conflicts, critical_conflict]),
        capture_output=True,
        text=True,
        check=False,
    )
    expected = [f"WARNING: {line}" for line in unrelated_conflicts]
    if critical_conflict:
        expected.append(critical_conflict)
    assert result.stderr.splitlines() == expected
    assert result.returncode == int(bool(critical_conflict))


@pytest.mark.parametrize("fixed_liver", [False, True])
def test_calibration_and_launch_order(tmp_path, monkeypatch, fixed_liver):
    default = PSMSpec()
    calibration = tmp_path / "calibration.json"
    names = [*check_psm.ROLES, "roll", "pitch", "yaw"]
    convert_psm.write_json(
        calibration,
        dict(
            tool_link="tool",
            joint_names=dict(zip(check_psm.ROLES, names[:3], strict=True)),
            joint_limits={name: dict(lower=0.1, upper=0.2) for name in names[:3]},
            rcm_to_base_rotation=default.rcm_to_base_rotation,
            rcm_to_base_translation_m=[0.1, 0.2, 0.3],
            yaw_sign=1,
            pitch_sign=-1,
            insertion_zero_m=0.04,
            tool_tip_offset_m=0.03,
        ),
    )
    spec = check_psm.load_calibration(json.loads(calibration.read_text()))
    assert spec.rcm_to_base_translation_m == (0.1, 0.2, 0.3)
    assert spec.outer_pitch_limits_rad == (-0.2, -0.1)
    assert spec.tool_tip_offset_m == 0.03
    assert PSMSpec() == default

    asset = tmp_path / "psm_asset.json"
    converted = [f"psm_{name}" for name in names]
    convert_psm.write_json(
        asset,
        dict(
            usd_path="psm.usd",
            urdf_to_usd_joints=dict(zip(names, converted, strict=True)),
            body_names=["psm_tool"],
            urdf_to_usd_bodies={"tool": "psm_tool"},
            body_joint_chains={"tool": names},
            drive_gains=dict(stiffness=1.0, damping=2.0),
        ),
    )
    events = []

    def launch(**kwargs):
        events.append(("launch", kwargs["enable_cameras"]))
        return SimpleNamespace(app=SimpleNamespace(close=lambda: events.append("app.close")))

    robot = SimpleNamespace(spawn=SimpleNamespace(), actuators={"joints": SimpleNamespace()})
    exports = {
        "NeedleTaskCfg": lambda: SimpleNamespace(scene=SimpleNamespace(), robot=robot),
        "NeedleTask": lambda cfg, **kwargs: SimpleNamespace(
            cfg=cfg, close=lambda: events.append("task.close")
        ),
    }

    def resolve(name):
        assert events and events[0][0] == "launch"
        if name not in exports:
            raise AttributeError(name)
        return exports[name]

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=launch))
    for name in ("isaac_task.needle_task", "isaac_task.needle_task_cfg"):
        module = ModuleType(name)
        module.__getattr__ = resolve
        monkeypatch.setitem(sys.modules, name, module)

    args = SimpleNamespace(asset=asset, calibration=calibration)
    if fixed_liver:
        args.liver_table = tmp_path / "table.npz"
        args.liver_mesh = tmp_path / "liver.stl"
        table = object()

        def load_table(path):
            assert path == args.liver_table
            return table

        monkeypatch.setattr(check_psm.LiverTable, "load", load_table)
    for visual in (False, True):
        events.clear()
        with check_psm.open_task(args, visual=visual) as task:
            assert task.cfg.randomization is None
            if visual and fixed_liver:
                assert task.cfg.liver_table is table
                assert task.cfg.liver_mesh_path == str(args.liver_mesh)
            assert task.cfg.joint_names == converted
            assert task.cfg.tool_body_name == "psm_tool"
            assert task.cfg.robot.spawn.usd_path == str(tmp_path / "psm.usd")
            assert task.cfg.psm == spec
            assert task.cfg.joint_signs[:3] == (1, -1, 1)
        assert events == [("launch", visual), "task.close", "app.close"]


def test_comparison_errors_are_millimeters():
    threshold_m = PSMCheckSpec().max_error_m
    measured = torch.tensor([[2 * threshold_m, 0.0, 0.0], [0.0, threshold_m, 0.0]])
    report = check_psm.comparison_mm(measured, torch.zeros_like(measured))
    assert report == pytest.approx(
        dict(max_error_mm=2000 * threshold_m, mean_error_mm=1500 * threshold_m)
    )


@pytest.mark.parametrize(
    ("liver", "rand", "table", "mesh", "error"),
    [
        (False, False, False, False, None),
        (False, False, True, True, None),
        (False, False, True, False, "--liver-table requires"),
        (False, False, False, True, "--liver-mesh requires"),
        (False, True, True, True, "--rand cannot"),
        (False, True, True, False, "--liver-table requires"),
        (False, True, False, False, None),
        (True, False, False, False, "--liver requires"),
        (True, False, True, False, None),
        (True, False, True, True, None),
    ],
)
def test_validate_liver_arguments(liver, rand, table, mesh, error, capsys):
    parser = argparse.ArgumentParser()
    check_psm.add_liver_arguments(parser)
    args = parser.parse_args(
        [
            *(["--liver-table", "table.npz"] if table else []),
            *(["--liver-mesh", "liver.stl"] if mesh else []),
        ]
    )
    args.liver = liver
    args.rand = rand
    if error is None:
        check_psm.validate_liver_arguments(parser, args)
    else:
        with pytest.raises(SystemExit) as exc:
            check_psm.validate_liver_arguments(parser, args)
        assert exc.value.code == 2
        assert error in capsys.readouterr().err
