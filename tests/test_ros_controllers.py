"""NumPy controller, kinematics and safety regression checks."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from needle_assist_ros.logic import psm_joints
from needle_assist_ros.logic.controllers import PID, PIDKalman
from needle_assist_ros.logic.safety import filter_command

from baselines import load_controller
from common.task_spec import MotionSpec, PSMSpec, TaskSpec
from isaac_task import psm_mapping


@pytest.mark.parametrize(("name", "controller"), [("pid", PID), ("pid_kalman", PIDKalman)])
def test_actions_match_baselines(name, controller):
    spec = replace(TaskSpec(), motion=MotionSpec.imaging("us_standard"))
    reference = load_controller(name, spec)
    gains = {key: getattr(reference, key) for key in ("kp", "ki", "kd", "integral_limit_m_s")}
    if name == "pid_kalman":
        gains.update(
            process_noise=reference.filter.process_noise,
            measurement_noise=reference.filter.measurement_noise,
        )
    actual = controller(spec, **gains)
    rng = np.random.default_rng(42)
    c = spec.control
    for step in range(100):
        if step == 50:
            reference.reset(None)
            actual.reset()
        obs = rng.normal(0, 0.2, (c.history_len, c.obs_dim)).astype(np.float32)
        tip_rcm = rng.normal(0, c.pos_scale_m, c.action_dim).astype(np.float32)
        expected = reference.act(
            torch.from_numpy(obs[None]), {"tip_rcm": torch.from_numpy(tip_rcm[None])}
        )
        np.testing.assert_allclose(
            actual.act(obs, {"tip_rcm": tip_rcm}), expected[0], atol=1e-5, rtol=0
        )


def test_joints_match_isaac_and_round_trip():
    spec = replace(PSMSpec(), tool_tip_offset_m=TaskSpec().control.pos_scale_m)
    rng = np.random.default_rng(42)
    limits = psm_joints.joint_limits(np.empty(0), spec)
    values = np.zeros((100, 6))
    values[:, :3] = rng.uniform(limits[:, 0], limits[:, 1], (len(values), 3))
    tip_rcm = psm_mapping.joints_to_tip(torch.from_numpy(values), spec)
    actual = psm_joints.tip_to_joints(tip_rcm.numpy(), spec)
    np.testing.assert_allclose(actual, psm_mapping.tip_to_joints(tip_rcm, spec), atol=1e-9, rtol=0)
    np.testing.assert_allclose(psm_joints.joints_to_tip(actual, spec), tip_rcm, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(limits, psm_mapping.joint_limits(tip_rcm, spec))


def test_safety_filters_step_box_radius_and_joints():
    spec = TaskSpec()
    step = spec.control.step_limit_m
    _, z_max = spec.workspace.z_range_m
    current_rcm = np.array([0, 0, z_max - step])
    far_rcm = current_rcm + np.array([step * 10, 0, 0])
    tip_rcm, _, clamped, too_large = filter_command(current_rcm, far_rcm, spec)
    assert clamped and too_large
    np.testing.assert_allclose(tip_rcm - current_rcm, [step, 0, 0], atol=1e-12, rtol=0)

    for radius, insertion_limit in [
        (z_max * 2, z_max * 2),
        (z_max - step / 2, z_max * 2),
        (z_max * 2, z_max - step / 2),
    ]:
        workspace = replace(spec.workspace, insertion_range_m=(0, radius))
        psm = replace(PSMSpec(), insertion_limits_m=(0, insertion_limit))
        command_rcm = np.array([0, 0, z_max + step / 4 if radius == insertion_limit else z_max])
        current_rcm = np.array([0, 0, z_max - step / 2])
        tip_rcm, joints, clamped, too_large = filter_command(
            current_rcm, command_rcm, replace(spec, workspace=workspace), psm
        )
        assert clamped and not too_large
        np.testing.assert_allclose(tip_rcm, [0, 0, min(z_max, radius, insertion_limit)], atol=1e-12)
        limits = psm_joints.joint_limits(joints, psm)
        assert np.all((limits[:, 0] <= joints[:3]) & (joints[:3] <= limits[:, 1]))
