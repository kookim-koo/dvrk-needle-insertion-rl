"""Classical baseline accuracy, isolation, batching and evaluator integration."""

from dataclasses import replace

import pytest
import torch

from baselines import load_controller
from baselines.kalman import ConstantVelocityKalman
from common.observation import OBS_LAYOUT
from common.scenario import load_scenario
from common.task_spec import TaskSpec
from evaluation.controller import make_controller
from evaluation.evaluate import evaluate


def observation(error_rcm):
    obs = torch.zeros(len(error_rcm), 25, 13)
    obs[:, -1, OBS_LAYOUT["waypoint_delta_rcm"]] = error_rcm / TaskSpec().control.pos_scale_m
    return obs


def test_pid_static_target():
    spec = TaskSpec()
    agent = load_controller("pid", spec)
    error = torch.tensor([[0.01, -0.005, 0.003], [-0.004, 0.002, 0.001]])
    for _ in range(100):
        error -= agent.act(observation(error), {}) * spec.control.step_limit_m
    assert (error.norm(dim=1) < 0.0005).all()
    assert (agent.integral.abs() <= agent.integral_limit_m_s).all()


def test_kalman_constant_velocity():
    filter_ = ConstantVelocityKalman(0.04, 0.01, 0.0000005)
    velocity = torch.tensor([[0.003, -0.002, 0.001], [-0.004, 0.001, 0.002]], dtype=torch.float64)
    for step in range(300):
        position = velocity * step * 0.04
        _, estimated = filter_.update(position)
    assert ((estimated - velocity).abs() / velocity.abs() < 0.01).all()
    assert (filter_.predict() - (position + velocity * 0.04)).abs().max() < 1e-6


@pytest.mark.parametrize("name", ["pid", "pid_kalman", "gating"])
def test_no_target_truth_and_newest_history(name):
    spec = TaskSpec()
    obs = observation(torch.tensor([[0.004, 0.001, -0.002], [0.001, 0.003, 0.002]]))
    agents = [make_controller(name, spec) for _ in range(3)]
    tip = torch.tensor([[0.0, 0.0, 0.1], [0.01, 0.0, 0.12]])
    for _ in range(5):
        results = []
        for index, agent in enumerate(agents):
            info = {"tip_rcm": tip}
            if index == 1:
                info["waypoint_true_rcm"] = torch.full_like(tip, float("nan"))
            history = obs.clone()
            if index == 2:
                history[:, :-1] = float("nan")
            result = agent.act(history, info)
            results.append(result if agent.uses_gate else (result,))
        for result in results:
            assert torch.isfinite(result[0]).all()
            assert (result[0].abs() <= 1).all()
            for actual, expected in zip(result, results[0], strict=True):
                torch.testing.assert_close(actual, expected)
    agents[0].reset(torch.tensor([0]))
    fresh = make_controller(name, spec)
    actual = agents[0].act(obs, {"tip_rcm": tip})
    expected = fresh.act(obs, {"tip_rcm": tip})
    actual = actual if agents[0].uses_gate else (actual,)
    expected = expected if fresh.uses_gate else (expected,)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a[0], b[0])


def test_delay_derived_from_spec():
    spec = TaskSpec()
    spec = replace(spec, motion=replace(spec.motion, delay_steps=(3, 5)))
    assert make_controller("pid_kalman", spec).delay_steps == 4


def test_gating_fast_motion_then_end_exhale():
    agent = make_controller("gating", TaskSpec())
    tip = torch.tensor([[0.0, 0.0, 0.11]])
    gates = []
    # Descend rapidly toward end exhale, then remain there.
    for step in range(150):
        x = max(0.0, 0.04 - step * 0.001)
        error = torch.tensor([[x, 0.0, 0.0]])
        _, gate = agent.act(observation(error), {"tip_rcm": tip})
        gates.append(gate.item())
    assert not any(gates[10:35])
    assert all(gates[-20:])
    assert agent.history.shape[1] == round(TaskSpec().motion.period_s[1] / TaskSpec().control.dt)


@pytest.mark.parametrize("name", ["pid", "pid_kalman", "gating"])
def test_train_success(name):
    df = evaluate(name, load_scenario("scenarios/liver_biopsy.yaml"), TaskSpec(), episodes=32)
    assert df.success.mean() > 0


@pytest.mark.slow
def test_tuner(tmp_path):
    import yaml

    from baselines.tune_gains import tune_gains

    out = tmp_path / "gains.yaml"
    result = tune_gains(out)
    assert yaml.safe_load(out.read_text())["optimistic"] == result
    assert set(result) == {"pid", "pid_kalman", "gating"}


def test_integral_clamp_and_partial_reset():
    from baselines.pid import PIDController

    agent = PIDController(TaskSpec(), kp=0.0, ki=1.0, kd=0.0, integral_limit_m_s=0.001)
    error = torch.ones(2, 3)
    agent.command(error, torch.zeros_like(error))
    torch.testing.assert_close(agent.integral, torch.full_like(error, 0.001))
    agent.reset(torch.tensor([0]))
    assert not agent.integral[0].any()
    torch.testing.assert_close(agent.integral[1], torch.full((3,), 0.001))
    assert agent.valid[1].all()
    agent.reset(None)
    assert not agent.integral.any()
    assert not agent.valid.any()


@pytest.mark.parametrize("period_s", [3.0, 6.0])
def test_gating_opens_each_periodic_cycle(period_s):
    import math

    spec = TaskSpec()
    agent = make_controller("gating", spec)
    tip_rcm = torch.tensor([[0.0, 0.0, 0.11]])
    steps = round(period_s / spec.control.dt)
    for cycle in range(5):
        gates = []
        for step in range(steps):
            time_s = (cycle * steps + step) * spec.control.dt
            x_m = 0.005 * (1 - math.cos(2 * math.pi * time_s / period_s))
            _, gate = agent.act(observation(torch.tensor([[x_m, 0.0, 0.0]])), {"tip_rcm": tip_rcm})
            gates.append(gate.item())
        assert any(gates), f"gate stayed closed for cycle {cycle}"


def test_gating_position_correction_window_and_reset():
    spec = TaskSpec()
    agent = make_controller("gating", spec)
    tip_rcm = torch.tensor([[0.0, 0.0, 0.11], [0.0, 0.0, 0.11]])
    obs = observation(torch.zeros(2, 3))
    obs[:, -1, OBS_LAYOUT["path_dir_obs_rcm"]] = torch.tensor([1.0, 0.0, 0.0])
    insertion_step_m = spec.phase.gated_insert_speed_mps * spec.control.dt

    # Isolate the gate from Kalman lag, and deliberately bias velocity to detect integration.
    def estimate(obs, info):
        position_rcm = tip_rcm.clone()
        position_rcm[:, 0] = step * insertion_step_m
        velocity_rcm = torch.full_like(position_rcm, agent.speed_threshold_mps / 10)
        agent.filter.update(position_rcm)
        return position_rcm, velocity_rcm

    agent.estimate = estimate
    for step in range(agent.window_steps * 2):
        obs[:, -1, OBS_LAYOUT["progress"]] = step / (agent.window_steps * 2)
        agent.act(obs, {"tip_rcm": tip_rcm})
        if step == 1:
            # A lifetime minimum would retain this obsolete low position forever.
            agent.history.fill_(-1.0)
    assert agent.window_steps == round(spec.motion.period_s[1] / spec.control.dt)
    torch.testing.assert_close(agent.history, torch.zeros_like(agent.history), atol=1e-6, rtol=0)
    saved = agent.history[1].clone()
    agent.reset(torch.tensor([0]))
    assert agent.history[0].isinf().all()
    assert agent.insertion_x[0] == 0
    torch.testing.assert_close(agent.history[1], saved)


def test_tuning_objective_nan_safe():
    import pandas as pd

    from baselines.tune_gains import tuning_objective

    episodes = pd.DataFrame(
        {"target_error_mm": [1.0, float("nan"), 3.0], "success": [True, False, False]}
    )
    assert tuning_objective(episodes, 12.0) == pytest.approx(2.0 + 8.0)
    assert tuning_objective(episodes.iloc[[1]], 12.0) == float("inf")


@pytest.mark.parametrize("name", ["pid_kalman", "gating"])
def test_predicted_target_motion_not_counted_twice(name):
    """Track next-step RCM position (m) from noiseless, known-delay imaging."""
    spec = TaskSpec()
    agent = make_controller(name, spec)
    agent.kp, agent.ki, agent.kd = 1 / spec.control.dt, 0.0, 0.0
    velocity_rcm = torch.tensor([[0.01, -0.005, 0.002], [-0.005, 0.01, -0.002]])
    origin_rcm = torch.tensor([[0.0, 0.0, 0.11], [0.01, 0.0, 0.12]])
    tip_rcm = origin_rcm.clone()
    for step in range(300):
        observed_rcm = origin_rcm + velocity_rcm * (step - agent.delay_steps) * spec.control.dt
        obs = observation(observed_rcm - tip_rcm)
        result = agent.act(obs, {"tip_rcm": tip_rcm})
        action = result[0] if agent.uses_gate else result
        tip_rcm += action * spec.control.step_limit_m
        target_rcm = origin_rcm + velocity_rcm * (step + 1) * spec.control.dt
        if step >= 250:
            assert (tip_rcm - target_rcm).norm(dim=1).max() < 1e-4


@pytest.mark.parametrize(
    ("profile", "gain_profile"),
    [
        ("optimistic", "optimistic"),
        ("realistic", "realistic"),
        ("degraded", "realistic"),
        ("em", "optimistic"),
        ("us_fast", "realistic"),
        ("us_standard", "realistic"),
        ("us_3d", "realistic"),
    ],
)
@pytest.mark.parametrize("name", ["pid", "pid_kalman", "gating"])
def test_profile_gains(profile, gain_profile, name):
    from pathlib import Path

    import yaml

    from common.task_spec import MotionSpec

    spec = replace(TaskSpec(), motion=MotionSpec.imaging(profile))
    agent = load_controller(name, spec)
    gains = yaml.safe_load(Path("baselines/gains.yaml").read_text())
    expected = gains[gain_profile][name]
    assert (agent.kp, agent.kd) == (expected["kp"], expected["kd"])
    if name != "pid":
        assert agent.filter.measurement_noise == pytest.approx(
            (sum(spec.motion.observation_noise_std_m) / 2) ** 2
        )
        assert agent.delay_steps == round(sum(spec.motion.delay_steps) / 2)
