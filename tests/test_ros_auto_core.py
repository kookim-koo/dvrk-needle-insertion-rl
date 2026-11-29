"""Compare a full automatic episode against the batched light environment."""

from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from needle_assist_ros.logic.auto_core import AutoCore
from needle_assist_ros.logic.motion import DelayedNoisyObserver, MotionParameters, RespiratoryMotion
from needle_assist_ros.logic.observation import OBS_LAYOUT

from common.scenario import load_scenario
from common.task_spec import MotionSpec, TaskSpec
from light_env.needle_env import NeedleInsertionEnv
from light_env.oracle import OracleController


@pytest.mark.parametrize(("profile", "gate"), [("em", None), ("us_standard", 0.5)])
def test_auto_episode_matches_light_env(profile, gate):
    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    spec = replace(TaskSpec(), motion=MotionSpec.imaging(profile))
    env = NeedleInsertionEnv(scenario, spec, num_envs=1, seed=42, retract=True)
    env.enable_trajectory_recording()
    noise_rng = env._step_generator.clone_state()
    real_observe = env.observer.observe

    # Use the same fixed-size noise draws for reset and control steps.
    with patch.object(
        env.observer,
        "observe",
        side_effect=lambda points, time: real_observe(
            points, time, step_generator=env._step_generator
        ),
    ):
        expected = env.reset()
    params = {}
    for field in fields(MotionParameters):
        value = getattr(env.motion, field.name)[0]
        params[field.name] = value.item() if value.ndim == 0 else value.numpy().copy()
    rng = np.random.default_rng(42)
    motion = RespiratoryMotion(spec.motion, rng, scenario, parameters=MotionParameters(**params))
    observer = DelayedNoisyObserver(
        spec.motion, env.observer.buffer.shape[-1], rng, spec.control.dt
    )
    delay, noise_std = env.observer.delay.item(), env.observer.noise_std.item()
    observe, reset = observer.observe, observer.reset

    def reset_observer(points):
        reset(points)
        observer.delay, observer.noise_std = delay, noise_std
        if not observer.every_step:
            observer.interval = env.observer.interval.item()
            # Reset samples at time zero only if that frame is already due.
            next_frame = env.observer.next_frame.item()
            observer.next_frame = 0 if next_frame == observer.interval else next_frame

    def observe_frame(points, time):
        noise = torch.randn(1, len(points), generator=noise_rng)[0].numpy()
        return observe(points, time, noise=noise)

    observer.reset, observer.observe = reset_observer, observe_frame
    core = AutoCore(scenario, spec, env.lesion_id.item(), motion, observer)
    actual_tip = env.tip_rcm[0].numpy().copy()
    core.reset(actual_tip)
    np.testing.assert_allclose(core.history.get(), expected[0], atol=1e-5, rtol=0)
    oracle = OracleController(spec)
    phases = ("ALIGN", "INSERT", "HOLD", "RETRACT")
    seen = set()
    for _ in range(round(spec.motion.horizon_s / spec.control.dt)):
        now_s = env.time_s.item()
        action = oracle.act(expected, env.state_info())
        insert_gate = None if gate is None else torch.tensor([gate])
        actual_tip, obs, phase, waypoint_rcm, done = core.step(
            actual_tip, action[0].numpy(), now_s, gate
        )
        # Keep the terminal sample that the reference normally overwrites on auto-reset.
        with patch.object(env, "reset"):
            expected, _, terminated, truncated, info = env.step(action, insert_gate)
        seen.add(phase)
        assert phase == phases[info["phase"].item()]
        assert done == (terminated | truncated).item()
        np.testing.assert_allclose(actual_tip, info["tip_rcm"][0], atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            waypoint_rcm, info["waypoint_measured_rcm"][0], atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(obs, expected[0, -1], atol=1e-5, rtol=0)
        assert obs[OBS_LAYOUT["progress"]].item() == pytest.approx(
            env._observed_progress.item(), abs=1e-5
        )
        assert core.progress == pytest.approx(env.progress.item(), abs=1e-5)
        if done:
            assert info["final_metrics"]["retract_complete"].item()
            break
    assert done and seen == set(phases)
