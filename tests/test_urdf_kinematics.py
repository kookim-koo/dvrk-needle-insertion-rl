"""Exercise URDF FK and PSM calibration with synthetic models."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.psm_calibration import calibrate, main
from isaac_task.urdf_kinematics import URDFKinematics


def _robot(path: Path, links: str, joints: str) -> URDFKinematics:
    nodes = "".join(f'<link name="{link}"/>' for link in links.split())
    path.write_text(f'<robot name="synthetic">{nodes}{joints}</robot>', encoding="utf-8")
    return URDFKinematics(path)


def test_forward_kinematics(tmp_path: Path) -> None:
    robot = _robot(
        tmp_path / "chain.urdf",
        "base arm slide tip",
        """
        <joint name="turn" type="revolute">
          <parent link="base"/><child link="arm"/>
          <origin xyz="1 2 3" rpy="1.5707963267948966 0 0"/>
          <axis xyz="0 0 2"/><limit lower="-2" upper="2"/>
        </joint>
        <joint name="extend" type="prismatic">
          <parent link="arm"/><child link="slide"/>
          <origin xyz="1 0 0"/><axis xyz="0 1 0"/>
        </joint>
        <joint name="mount" type="fixed">
          <parent link="slide"/><child link="tip"/>
          <origin xyz="0 0 1" rpy="0 1.5707963267948966 0"/>
        </joint>
        """,
    )
    expected = [[0, -1, 0, 0.75], [1, 0, 0, 1], [0, 0, 1, 4], [0, 0, 0, 1]]
    np.testing.assert_allclose(
        robot.forward_kinematics("tip", {"turn": np.pi / 2, "extend": 0.25}),
        expected,
        atol=1e-9,
        rtol=0,
    )
    assert robot.joints["turn"].limits == {"lower": -2, "upper": 2}
    np.testing.assert_array_equal(robot.forward_kinematics("base", {}), np.eye(4))


def test_mimic_multiplier_and_offset(tmp_path: Path) -> None:
    robot = _robot(
        tmp_path / "mimic.urdf",
        "base arm tip",
        """
        <joint name="turn" type="continuous">
          <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
        </joint>
        <joint name="follower" type="revolute">
          <parent link="arm"/><child link="tip"/><axis xyz="0 0 1"/>
          <mimic joint="turn" multiplier="-2" offset="0.3"/>
        </joint>
        """,
    )
    assert robot.actuated_joints == ("turn",)
    for angle_rad in (0.0, 0.4):
        tip_x_base = robot.forward_kinematics("tip", {"turn": angle_rad, "follower": 1})[:3, 0]
        net_rad = 0.3 - angle_rad
        np.testing.assert_allclose(tip_x_base, [np.cos(net_rad), np.sin(net_rad), 0], atol=1e-9)


def test_rcm_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "arm.urdf"
    robot = _robot(
        path,
        "base yaw driven pitch shaft tip",
        """
        <joint name="PSM1_outer_yaw" type="revolute">
          <parent link="base"/><child link="yaw"/>
          <origin xyz="0.21 -0.13 0.34" rpy="1.5707963267948966 0 1.5707963267948966"/>
          <axis xyz="0 1 0"/><limit lower="-0.7" upper="0.9"/>
        </joint>
        <joint name="outer_pitch" type="revolute">
          <parent link="yaw"/><child link="driven"/>
          <axis xyz="1 0 0"/><limit lower="-0.4" upper="0.6"/>
        </joint>
        <joint name="follower" type="revolute">
          <parent link="driven"/><child link="pitch"/><axis xyz="1 0 0"/>
          <mimic joint="outer_pitch" multiplier="-2" offset="0"/>
        </joint>
        <joint name="outer_insertion" type="prismatic">
          <parent link="pitch"/><child link="shaft"/>
          <axis xyz="0 0 1"/><limit lower="0.02" upper="0.19"/>
        </joint>
        <joint name="mount" type="fixed">
          <parent link="shaft"/><child link="tip"/>
          <origin xyz="0 0 0.08" rpy="0 1.5707963267948966 0"/>
        </joint>
        """,
    )
    result = calibrate(robot)
    np.testing.assert_allclose(
        result["rcm_to_base_translation_m"], [0.21, -0.13, 0.34], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        result["rcm_to_base_rotation"], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-6, rtol=0
    )
    assert result["insertion_zero_m"] == pytest.approx(0.08)
    assert result["tool_tip_offset_m"] == pytest.approx(0.08)
    assert result["yaw_sign"] == result["pitch_sign"] == 1
    assert result["rcm_fit_rms_mm"] < 1e-3
    assert result["max_mapping_error_mm"] < 1e-3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["psm_calibration", "--urdf", str(path), "--tool-link", "tip"])
    main()
    out = tmp_path / "outputs/psm_calibration"
    assert json.loads((out / "calibration.json").read_text()) == result
    assert "Maximum spherical mapping error" in (out / "report.md").read_text()


@pytest.mark.parametrize("prefix", ["", "PSM1_", "PSM1/"])
def test_dvrk_joint_roles(tmp_path: Path, prefix: str) -> None:
    robot = _robot(
        tmp_path / "dvrk.urdf",
        "base yoke pitch_link shaft wrist tip follower fixed",
        f"""
        <joint name="{prefix}yaw" type="revolute">
          <parent link="base"/><child link="yoke"/>
          <axis xyz="0 1 0"/><limit lower="-0.7" upper="0.9"/>
        </joint>
        <joint name="{prefix}pitch" type="revolute">
          <parent link="yoke"/><child link="pitch_link"/>
          <axis xyz="1 0 0"/><limit lower="-0.4" upper="0.6"/>
        </joint>
        <joint name="pitch_1" type="revolute">
          <parent link="pitch_link"/><child link="follower"/><mimic joint="{prefix}pitch"/>
        </joint>
        <joint name="{prefix}insertion" type="prismatic">
          <parent link="pitch_link"/><child link="shaft"/>
          <axis xyz="0 0 1"/><limit lower="0.02" upper="0.19"/>
        </joint>
        <joint name="{prefix}wrist_pitch" type="revolute">
          <parent link="shaft"/><child link="wrist"/><axis xyz="1 0 0"/>
        </joint>
        <joint name="{prefix}wrist_yaw" type="revolute">
          <parent link="wrist"/><child link="tip"/><axis xyz="0 1 0"/>
        </joint>
        <joint name="fixed_yaw" type="fixed">
          <parent link="base"/><child link="fixed"/>
        </joint>
        """,
    )
    assert calibrate(robot, "tip")["joint_names"] == {
        "outer_yaw": f"{prefix}yaw",
        "outer_pitch": f"{prefix}pitch",
        "outer_insertion": f"{prefix}insertion",
    }


def test_ambiguous_joint_role(tmp_path: Path) -> None:
    robot = _robot(
        tmp_path / "ambiguous.urdf",
        "base left right",
        """
        <joint name="left_outer_yaw" type="revolute">
          <parent link="base"/><child link="left"/>
        </joint>
        <joint name="right_yaw" type="revolute">
          <parent link="base"/><child link="right"/>
        </joint>
        """,
    )
    with pytest.raises(
        ValueError, match="Cannot match joint role 'outer_yaw'.*left_outer_yaw.*right_yaw"
    ):
        calibrate(robot)


def test_missing_joint_role(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    robot = _robot(
        tmp_path / "missing.urdf",
        "base arm",
        """
        <joint name="someyaw" type="revolute">
          <parent link="base"/><child link="arm"/>
        </joint>
        """,
    )
    with pytest.raises(ValueError, match="Cannot match joint role 'outer_yaw'"):
        calibrate(robot)
    assert "Actuated joints: someyaw" in capsys.readouterr().out
