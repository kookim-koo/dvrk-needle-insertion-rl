"""Spherical mapping with joint order yaw, pitch, insertion, and three wrists."""

import numpy as np
from numpy.typing import NDArray

from common.task_spec import PSMSpec

_DEFAULT = PSMSpec()


def tip_to_joints(tip_rcm: NDArray, spec: PSMSpec = _DEFAULT) -> NDArray:
    """Map RCM tips (..., 3) in meters to joints (..., 6) in radians and meters."""
    x, y, z = np.moveaxis(tip_rcm, -1, 0)
    yaw, pitch = np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))
    insertion = np.linalg.norm(tip_rcm, axis=-1) - spec.tool_tip_offset_m
    zero = np.zeros_like(yaw)
    return np.stack((yaw, pitch, insertion, zero, zero, zero), axis=-1)


def joints_to_tip(joints: NDArray, spec: PSMSpec = _DEFAULT) -> NDArray:
    """Map joints (..., 6) in radians and meters to RCM tips (..., 3) in meters."""
    yaw, pitch, insertion = np.moveaxis(joints[..., :3], -1, 0)
    return (insertion + spec.tool_tip_offset_m)[..., None] * np.stack(
        (np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)), axis=-1
    )


def joint_limits(reference: NDArray, spec: PSMSpec = _DEFAULT) -> NDArray:
    """Return yaw, pitch and insertion limits (3, 2) in radians and meters."""
    return np.array(
        (spec.outer_yaw_limits_rad, spec.outer_pitch_limits_rad, spec.insertion_limits_m),
        dtype=reference.dtype,
    )
