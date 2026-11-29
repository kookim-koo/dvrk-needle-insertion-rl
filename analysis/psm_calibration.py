"""Calibrate a flattened PSM URDF with `python -m analysis.psm_calibration`."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from common.task_spec import PSMSpec
from isaac_task.psm_mapping import joints_to_tip
from isaac_task.urdf_kinematics import URDFKinematics

_ROLES = ("outer_yaw", "outer_pitch", "outer_insertion")


def calibrate(robot: URDFKinematics, tool_link: str | None = None) -> dict[str, object]:
    """Fit the base-frame RCM from FK with zero wrists, returning SI values and errors in mm."""
    print("Actuated joints:", ", ".join(robot.actuated_joints))
    names = []
    bounds = []
    for role, kinds in zip(
        _ROLES, ({"revolute", "continuous"},) * 2 + ({"prismatic"},), strict=True
    ):
        short_name = role.removeprefix("outer_")
        aliases = (role, short_name)
        suffixes = tuple(prefix + alias for prefix in ("_", "/") for alias in aliases)
        wrist_name = "wrist_" + short_name
        matches = [
            name
            for name in robot.actuated_joints
            if (name in aliases or name.endswith(suffixes))
            and name != wrist_name
            and not name.endswith(("_" + wrist_name, "/" + wrist_name))
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot match joint role {role!r} uniquely. Candidates: {matches}")
        joint = robot.joints[matches[0]]
        lower, upper = (joint.limits.get(key, np.nan) for key in ("lower", "upper"))
        if joint.kind not in kinds or not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError(
                f"Joint {joint.name!r} needs a compatible type and finite ordered limits"
            )
        names.append(joint.name)
        bounds.append((lower, upper))

    if tool_link is None:
        parents = {joint.parent for joint in robot.joints.values()}
        candidates = sorted(
            link
            for link in robot.links - parents
            if names[2] in {joint.name for joint in robot.chain(link)}
        )
        if len(candidates) != 1:
            raise ValueError(
                f"Specify --tool-link NAME. Terminal links after insertion: {candidates}"
            )
        tool_link = candidates[0]
    if not set(names) <= {joint.name for joint in robot.chain(tool_link)}:
        raise ValueError(f"Tool link {tool_link!r} must descend from all three PSM joints")
    insertion = robot.joints[names[2]]

    def pose(yaw_rad: float, pitch_rad: float, insertion_m: float) -> tuple[np.ndarray, np.ndarray]:
        values = dict(zip(names, (yaw_rad, pitch_rad, insertion_m), strict=True))
        tip_base = robot.forward_kinematics(tool_link, values)[:3, 3]
        # At zero wrist, the prismatic axis identifies the shaft even if tool +z differs.
        shaft_base = robot.forward_kinematics(insertion.child, values)[:3, :3] @ insertion.axis
        return tip_base, shaft_base

    grid = np.array(list(product(*(np.linspace(lo, hi, 5) for lo, hi in bounds))))
    tips_base, shafts_base = map(np.stack, zip(*(pose(*sample) for sample in grid), strict=True))
    projectors = np.eye(3) - shafts_base[:, :, None] * shafts_base[:, None, :]
    rcm_base, _, rank, _ = np.linalg.lstsq(
        projectors.reshape(-1, 3), (projectors @ tips_base[..., None]).ravel(), rcond=None
    )
    if rank < 3:
        raise ValueError("Shaft lines do not constrain a unique RCM")
    residuals_m = np.linalg.norm((projectors @ (rcm_base - tips_base)[..., None])[..., 0], axis=1)

    zero_tip_base, z_base = pose(0, 0, 0)
    step_rad = np.cbrt(np.finfo(float).eps)
    x_base = pose(step_rad, 0, 0)[1] - pose(-step_rad, 0, 0)[1]
    x_base -= (x_base @ z_base) * z_base
    if np.linalg.norm(x_base) <= np.finfo(float).eps:
        raise ValueError("Positive yaw does not define an RCM x axis")
    x_base /= np.linalg.norm(x_base)
    y_base = np.cross(z_base, x_base)
    rotation = np.column_stack((x_base, y_base, z_base))
    pitch_direction = (pose(0, step_rad, 0)[1] - pose(0, -step_rad, 0)[1]) @ y_base
    if abs(pitch_direction) <= np.finfo(float).eps:
        raise ValueError("Pitch does not define a sign along the RCM y axis")
    pitch_sign = 1 if pitch_direction > 0 else -1
    zero_offset_base = zero_tip_base - rcm_base
    offset_m = float(zero_offset_base @ z_base)

    joints = torch.zeros((len(grid), 6), dtype=torch.float64)
    joints[:, :3] = torch.from_numpy(grid * [1, pitch_sign, 1])
    predicted_base = joints_to_tip(joints, PSMSpec(tool_tip_offset_m=offset_m)).numpy()
    predicted_base = predicted_base @ rotation.T + rcm_base
    return {
        "base_link": robot.root_link,
        "tool_link": tool_link,
        "joint_names": dict(zip(_ROLES, names, strict=True)),
        "joint_limits": {
            name: {"type": joint.kind, **joint.limits}
            for name, joint in robot.joints.items()
            if joint.kind != "fixed"
        },
        "rcm_to_base_rotation": rotation.tolist(),
        "rcm_to_base_translation_m": rcm_base.tolist(),
        "yaw_sign": 1,
        "pitch_sign": pitch_sign,
        "insertion_zero_m": float(np.linalg.norm(zero_offset_base)),
        "tool_tip_offset_m": offset_m,
        "sample_count": len(grid),
        "rcm_fit_rms_mm": float(1000 * np.sqrt(np.mean(residuals_m**2))),
        "max_mapping_error_mm": float(
            1000 * np.linalg.norm(predicted_base - tips_base, axis=1).max()
        ),
    }


def main() -> None:
    """Write the calibration JSON and Markdown report for the supplied URDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--tool-link")
    parser.add_argument("--out", type=Path, default=Path("outputs/psm_calibration"))
    args = parser.parse_args()
    try:
        result = calibrate(URDFKinematics(args.urdf), args.tool_link)
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(result, indent=2)
    (args.out / "calibration.json").write_text(encoded + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(
        f"# PSM calibration\n\n"
        f"Fit the base-frame RCM to shaft lines over {result['sample_count']} URDF poses.\n\n"
        f"- RMS distance to the shaft lines is {result['rcm_fit_rms_mm']:.6g} mm.\n"
        f"- Maximum spherical mapping error is {result['max_mapping_error_mm']:.6g} mm.\n\n"
        "Multiply URDF angles by the reported signs to get mapping angles. Revolute joint "
        "position limits are in radians and prismatic limits are in meters. Insertion zero "
        "is the distance at URDF insertion 0. The tool-tip offset is its signed axial "
        f"projection.\n\n```json\n{encoded}\n```\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
