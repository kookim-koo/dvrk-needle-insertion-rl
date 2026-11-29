"""Batched lateral travel and the plan's individual reward terms."""

import math

import pytest
import torch

from common.reward import compute_reward, lateral_displacement
from common.task_spec import RewardSpec


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lateral_displacement(dtype):
    previous_tissue = torch.tensor([[0.01, -0.02, 0.03]], dtype=dtype).expand(4, -1)
    step_tissue = torch.tensor(
        [[0, 0, 0.002], [0.002, 0, 0], [0.002, 0, 0.002], [0.001, -0.001, 0]], dtype=dtype
    )
    direction_tissue = torch.tensor(
        [[0, 0, 1]] * 3 + [[1 / math.sqrt(2), 1 / math.sqrt(2), 0]], dtype=dtype
    )
    result = lateral_displacement(previous_tissue, previous_tissue + step_tissue, direction_tissue)
    assert result.shape == (4,)
    assert result.dtype == dtype
    torch.testing.assert_close(
        result, torch.tensor([0, 0.002, 0.002, math.sqrt(2) * 0.001], dtype=dtype)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reward_maximum_and_bonus(dtype):
    spec = RewardSpec()
    zeros = torch.zeros(2, 3, dtype=dtype)
    result = compute_reward(
        spec, zeros, zeros, zeros[:, 0], zeros, zeros, torch.tensor([True, False])
    )
    assert result.shape == (2,)
    assert result.dtype == dtype
    torch.testing.assert_close(result, torch.tensor([spec.hold_inside_bonus, 0], dtype=dtype))


@pytest.mark.parametrize("penalty", ["waypoint", "lateral", "action", "action_change"])
def test_reward_penalties(penalty):
    spec = RewardSpec()
    levels = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    zeros = torch.zeros(3, 3, dtype=levels.dtype)
    waypoint_rcm, action, previous = (zeros.clone() for _ in range(3))
    lateral = torch.zeros_like(levels)
    if penalty == "waypoint":
        waypoint_rcm[:, 0] = levels * spec.waypoint_scale_m
        expected_penalty = spec.waypoint_weight * levels
    elif penalty == "lateral":
        lateral = levels * spec.lateral_scale_m
        expected_penalty = spec.lateral_weight * levels
    elif penalty == "action":
        action[:, 0] = levels
        previous = action.clone()
        expected_penalty = spec.action_weight * levels.square()
    else:
        previous[:, 0] = levels
        expected_penalty = spec.action_change_weight * levels.square()
    result = compute_reward(
        spec, waypoint_rcm, zeros, lateral, action, previous, torch.ones(3, dtype=torch.bool)
    )
    torch.testing.assert_close(result, spec.hold_inside_bonus - expected_penalty)
    assert torch.all(result[1:] < result[:-1])


def test_reward_uses_configured_weights_and_sums_action_axes():
    spec = RewardSpec(2.0, 0.02, 3.0, 0.002, 0.2, 0.4, 5.0)
    tip_rcm = torch.zeros(1, 3)
    waypoint_rcm = torch.tensor([[0.0, 0.0, 0.02]])
    action = torch.tensor([[1.0, 2.0, 3.0]])
    previous = torch.tensor([[0.0, 1.0, 2.0]])
    result = compute_reward(
        spec, waypoint_rcm, tip_rcm, torch.tensor([0.002]), action, previous, torch.tensor([True])
    )
    torch.testing.assert_close(result, torch.tensor([-2 - 3 - 0.2 * 14 - 0.4 * 3 + 5]))
