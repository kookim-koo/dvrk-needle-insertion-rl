"""Observation column contracts, SI scaling, and independent history rows."""

import pytest
import torch

from common.observation import OBS_LAYOUT, HistoryBuffer, build_step_obs
from common.task_spec import ControlSpec


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("column_progress", [False, True])
def test_step_observation(dtype, column_progress):
    spec = ControlSpec()
    tip_rcm = torch.tensor([[0.01, 0.02, 0.03], [-0.02, 0.01, 0.04]], dtype=dtype)
    delta_rcm = torch.tensor([[1, 2, 3], [-1, -2, -3]], dtype=dtype)
    direction_rcm = torch.tensor([[0, 0, 1], [0, 1, 0]], dtype=dtype)
    velocity_scaled = delta_rcm * 2
    action = delta_rcm / 4
    progress = torch.tensor([0.2, 0.8], dtype=dtype)
    obs = build_step_obs(
        tip_rcm + delta_rcm * spec.pos_scale_m,
        tip_rcm,
        direction_rcm,
        velocity_scaled * spec.vel_scale_mps,
        action,
        progress[:, None] if column_progress else progress,
    )
    assert obs.shape == (2, spec.obs_dim)
    assert obs.dtype == dtype
    assert obs.device == tip_rcm.device
    columns = [i for section in OBS_LAYOUT.values() for i in range(*section.indices(spec.obs_dim))]
    assert columns == list(range(spec.obs_dim))
    expected = {
        "waypoint_delta_rcm": delta_rcm,
        "path_dir_obs_rcm": direction_rcm,
        "tip_vel_rcm": velocity_scaled,
        "prev_action_norm": action,
        "progress": progress[:, None],
    }
    for name, values in expected.items():
        torch.testing.assert_close(obs[:, OBS_LAYOUT[name]], values)


def test_history_order_and_partial_reset():
    spec = ControlSpec()
    history = HistoryBuffer(3, spec.history_len, spec.obs_dim, "cpu")
    assert history.get().shape == (3, spec.history_len, spec.obs_dim)
    assert history.get().dtype == torch.float32
    assert torch.count_nonzero(history.get()) == 0
    for step in range(1, spec.history_len + 3):
        history.push(torch.full((3, spec.obs_dim), float(step)))
    expected = torch.arange(3, spec.history_len + 3, dtype=torch.float32)
    torch.testing.assert_close(history.get(), expected[None, :, None].expand_as(history.get()))
    untouched = history.get()[1].clone()
    fill = torch.stack((torch.arange(spec.obs_dim), -torch.arange(spec.obs_dim))).float()
    history.reset(torch.tensor([0, 2]), fill)
    torch.testing.assert_close(history.get()[[0, 2]], fill[:, None].expand(2, spec.history_len, -1))
    torch.testing.assert_close(history.get()[1], untouched)
    history.reset(torch.tensor([0]))
    assert torch.count_nonzero(history.get()[0]) == 0
    torch.testing.assert_close(history.get()[2], fill[1].expand(spec.history_len, -1))
    history.reset(fill=torch.ones(3, spec.obs_dim))
    assert torch.all(history.get() == 1)
    history.reset()
    assert torch.count_nonzero(history.get()) == 0


def test_single_step_history():
    history = HistoryBuffer(2, 1, 3, "cpu")
    history.push(torch.ones(2, 3))
    torch.testing.assert_close(history.get(), torch.ones(2, 1, 3))
