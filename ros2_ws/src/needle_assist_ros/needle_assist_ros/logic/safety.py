"""Workspace and PSM limits for one RCM tip command."""

import numpy as np
from numpy.typing import NDArray

from common.task_spec import PSMSpec, TaskSpec, WorkspaceSpec

from .psm_joints import joint_limits, joints_to_tip, tip_to_joints

_DEFAULT_PSM = PSMSpec()


def bound_workspace(tip_rcm: NDArray, workspace: WorkspaceSpec) -> NDArray:
    """Apply the light environment's box and radial clamps to an RCM tip (m)."""
    box = np.array(
        (workspace.x_range_m, workspace.y_range_m, workspace.z_range_m), dtype=tip_rcm.dtype
    )
    bounded_rcm = np.clip(tip_rcm, box[:, 0], box[:, 1])
    radius = np.linalg.norm(bounded_rcm)
    limits_m = np.asarray(workspace.insertion_range_m, dtype=tip_rcm.dtype)
    return bounded_rcm * (np.clip(radius, *limits_m) / max(radius, np.finfo(tip_rcm.dtype).eps))


def filter_command(
    current_rcm: NDArray, commanded_rcm: NDArray, spec: TaskSpec, psm: PSMSpec = _DEFAULT_PSM
) -> tuple[NDArray, NDArray, bool, bool]:
    """Return an RCM tip (m), joints (rad, m), clamped flag and oversize-step flag.

    Start from a valid measured pose. If a projected step would leave the limits,
    hold the measured pose. A measured pose outside the limits raises ValueError.
    """
    current_rcm, commanded_rcm = (
        np.asarray(tip, dtype=float) for tip in (current_rcm, commanded_rcm)
    )
    if not np.isfinite([current_rcm, commanded_rcm]).all():
        raise ValueError("tip positions must be finite")
    limits = joint_limits(current_rcm, psm)

    def limit_joints(tip_rcm: NDArray) -> tuple[NDArray, bool]:
        joints = tip_to_joints(tip_rcm, psm)
        bounded = np.clip(joints[:3], limits[:, 0], limits[:, 1])
        changed = bool(np.any(bounded != joints[:3]))
        joints[:3] = bounded
        return joints, changed

    workspace = spec.workspace
    current_joints, current_limited = limit_joints(current_rcm)
    if current_limited or np.any(bound_workspace(current_rcm, workspace) != current_rcm):
        raise ValueError("measured tip is outside the workspace or PSM limits")
    target_rcm = bound_workspace(commanded_rcm, workspace)
    target_joints, joint_limited = limit_joints(target_rcm)
    clamped = joint_limited or bool(np.any(target_rcm != commanded_rcm))
    if joint_limited:
        target_rcm = joints_to_tip(target_joints, psm)
    limit_m = spec.control.step_limit_m
    requested_m = np.linalg.norm(commanded_rcm - current_rcm)
    delta_rcm = target_rcm - current_rcm
    distance_m = np.linalg.norm(delta_rcm)
    allowed_m = min(limit_m, requested_m)
    if distance_m > allowed_m:
        target_rcm = current_rcm + delta_rcm * (allowed_m / distance_m)
        clamped = True
    joints, joint_limited = limit_joints(target_rcm)
    if joint_limited or np.any(bound_workspace(target_rcm, workspace) != target_rcm):
        return current_rcm.copy(), current_joints, True, bool(requested_m > limit_m)
    return target_rcm, joints, clamped, bool(requested_m > limit_m)
