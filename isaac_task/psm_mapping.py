"""Pure batched spherical mapping; joint order yaw, pitch, insertion, three wrists."""

import torch

from common.task_spec import PSMSpec

_DEFAULT_SPEC = PSMSpec()


def tip_to_joints(tip_rcm: torch.Tensor, spec: PSMSpec = _DEFAULT_SPEC) -> torch.Tensor:
    """Map [..., 3] rcm tip meters to [..., 6] joints (rad, rad, m, rad, rad, rad).

    Positive yaw points toward +x; positive pitch toward +y. The fixed needle
    offset extends along the shaft beyond the insertion joint's zero-tip frame.
    """
    x, y, z = tip_rcm.unbind(-1)
    yaw = torch.atan2(x, z)
    pitch = torch.atan2(y, torch.sqrt(x.square() + z.square()))
    insertion = tip_rcm.norm(dim=-1) - spec.tool_tip_offset_m
    zero = torch.zeros_like(yaw)
    return torch.stack((yaw, pitch, insertion, zero, zero, zero), -1)


def joints_to_tip(joints: torch.Tensor, spec: PSMSpec = _DEFAULT_SPEC) -> torch.Tensor:
    """Map [..., 6] joints to fixed-offset tip in rcm (m); wrists must be zero."""
    yaw, pitch, insertion = joints[..., :3].unbind(-1)
    radius = insertion + spec.tool_tip_offset_m
    return radius[..., None] * torch.stack(
        (yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()), -1
    )


def joint_limits(reference: torch.Tensor, spec: PSMSpec = _DEFAULT_SPEC) -> torch.Tensor:
    """Return [3, 2] limits (rad, rad, m) on reference dtype/device."""
    return reference.new_tensor(
        (spec.outer_yaw_limits_rad, spec.outer_pitch_limits_rad, spec.insertion_limits_m)
    )


def transform_points(
    points: torch.Tensor, spec: PSMSpec = _DEFAULT_SPEC, *, inverse: bool = False
) -> torch.Tensor:
    """Transform [..., 3] meters rcm -> base, or base -> rcm with inverse=True."""
    rotation = points.new_tensor(spec.rcm_to_base_rotation)
    translation = points.new_tensor(spec.rcm_to_base_translation_m)
    return (points - translation) @ rotation if inverse else points @ rotation.T + translation
