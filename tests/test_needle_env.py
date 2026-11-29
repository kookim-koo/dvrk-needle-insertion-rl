"""CPU environment contracts and scripted safety behavior."""

from dataclasses import replace

import pytest
import torch

from common.scenario import load_scenario
from common.task_spec import MotionSpec, TaskSpec
from light_env import NeedleInsertionEnv
from light_env.oracle import OracleController


def make_env(n=64, **kwargs):
    return NeedleInsertionEnv(load_scenario("scenarios/liver_biopsy.yaml"), TaskSpec(), n, **kwargs)


def static_motion(**changes):
    return replace(MotionSpec(), main_peak_to_peak_m=(0, 0), cardiac_amplitude_m=(0, 0), **changes)


def oracle_info(env):
    _, waypoint = env._geometry()
    return {"waypoint_true_rcm": waypoint, "tip_rcm": env.tip_rcm.clone()}


def test_random_shapes_determinism_and_safety():
    a, b = make_env(), make_env()
    rng = torch.Generator().manual_seed(10)
    for _ in range(1000):
        action = torch.randn(64, 3, generator=rng)
        result = a.step(action)
        other = b.step(action)
        for x, y in zip(result[:4], other[:4], strict=True):
            assert torch.equal(x, y)
        obs, reward, terminated, truncated, info = result
        assert obs.shape == (64, 25, 13) and obs.dtype == torch.float32
        assert reward.shape == terminated.shape == truncated.shape == (64,)
        assert terminated.dtype == truncated.dtype == torch.bool
        assert obs.device == torch.device("cpu") and torch.isfinite(obs).all()
        assert torch.isfinite(reward).all()
        tip = info["tip_rcm"]
        assert ((tip >= a.box[:, 0]) & (tip <= a.box[:, 1])).all()
        radius = tip.norm(dim=1)
        assert (radius <= a.spec.workspace.insertion_range_m[1]).all()
        direction = tip / radius[:, None]
        torch.testing.assert_close(direction.norm(dim=1), torch.ones(64))
    assert not torch.equal(a.reset(), make_env(seed=1).reset())


def test_reset_subset_and_start_distance():
    env = make_env(motion_spec=static_motion(), lesion_ids=[2])
    _, waypoint = env._geometry()
    distance = (waypoint - env.tip_rcm).norm(dim=1)
    low, high = env.spec.phase.start_distance_m
    assert ((distance >= low) & (distance <= high)).all()
    assert (env.lesion_id == 2).all()
    before = env.reset().clone()
    env.reset([0])
    torch.testing.assert_close(env.history.get()[1:], before[1:])


def test_clamp_termination():
    env = make_env(n=1, motion_spec=static_motion())
    env.tip_rcm[:, 0] = env.box[0, 1]
    action = torch.tensor([[1.0, 0.0, 0.0]])
    for i in range(env.spec.workspace.clamp_termination_steps):
        _, _, done, _, info = env.step(action)
        assert done.item() == (i == env.spec.workspace.clamp_termination_steps - 1)
    assert not info["final_metrics"]["success"].item()


def test_gate_and_horizon():
    env = make_env(n=1)
    oracle = OracleController()
    env.phase[:] = env.INSERT
    steps = 0
    while True:
        obs, _, _, truncated, info = env.step(
            oracle.act(None, oracle_info(env)), torch.zeros(1, dtype=torch.bool)
        )
        steps += 1
        assert env.progress.item() == 0
        if truncated.item():
            assert not info["final_metrics"]["success"].item()
            assert (
                abs(
                    info["final_metrics"]["time_s"].item()
                    - (env.motion_spec.horizon_s - env.spec.control.dt)
                )
                <= env.spec.control.dt
            )
            break
        assert steps <= env.motion_spec.horizon_s / env.spec.control.dt
    normal, gated = (
        make_env(n=1, motion_spec=static_motion()),
        make_env(n=1, motion_spec=static_motion()),
    )
    for model in (normal, gated):
        model.phase[:] = model.INSERT
    elapsed = []
    for model, gate in ((normal, None), (gated, torch.ones(1, dtype=torch.bool))):
        steps = 0
        while model.phase.item() == model.INSERT:
            model.step(oracle.act(obs, oracle_info(model)), gate)
            steps += 1
        elapsed.append(steps)
    assert elapsed[1] < elapsed[0]


def test_observation_reset_noise_and_hold_failure_metrics():
    env = make_env(n=1, motion_spec=static_motion(), lesion_ids=[1])
    _, waypoint = env._geometry()
    observed_delta = env.history.get()[:, -1, :3]
    true_delta = (waypoint - env.tip_rcm) / env.spec.control.pos_scale_m
    assert not torch.equal(observed_delta, true_delta)
    env.phase[:] = env.HOLD
    env.progress[:] = 1
    env.tip_rcm[:] = env.surface_rcm + env.center_tissue
    env.tip_rcm[:, 0] += env.radius_m * 2
    env.step(torch.zeros(1, 3))
    env.step(torch.tensor([[-1.0, 0.0, 0.0]]))
    for _ in range(100):
        _, _, _, truncated, info = env.step(torch.zeros(1, 3))
        if truncated.item():
            metrics = info["final_metrics"]
            assert not metrics["success"].item()
            assert metrics["target_error_mm"].item() > 0
            assert metrics["damage_mm"].item() > 0
            break
    else:
        raise AssertionError("HOLD did not finish")


def test_motion_uses_spec_horizon():
    env = make_env(n=1)
    assert env.motion.max_time_s == env.motion_spec.horizon_s == 90.0
    with pytest.raises(ValueError, match="horizon"):
        env.motion.offset(torch.tensor([90.1]))


def test_state_info_snapshots_and_auto_reset():
    env = make_env(n=1, motion_spec=static_motion())
    initial = env.state_info()
    torch.testing.assert_close(initial["tip_rcm"], env.tip_rcm)
    assert not initial["inside_tissue"].item()
    # Check the whole tissue block, including lateral and lower boundaries.
    origin_rcm = env.surface_rcm
    for point, expected in (
        (origin_rcm + env.center_tissue[0], True),
        (origin_rcm + env.size_tissue, False),
    ):
        env.tip_rcm[:] = point
        assert env.state_info()["inside_tissue"].item() == expected
    env.phase[:] = env.HOLD
    env.phase_time_s[:] = env.spec.phase.hold_s
    env.progress[:] = 1
    before = env.state_info()
    _, _, _, done, info = env.step(torch.zeros(1, env.spec.control.action_dim))
    assert done.item()
    for key in before.keys() - {"waypoint_measured_rcm"}:
        torch.testing.assert_close(info[key], before[key])
    torch.testing.assert_close(info["waypoint_measured_rcm"], info["waypoint_obs_rcm"])
    current = env.state_info()
    assert current["phase"].item() == env.ALIGN
    torch.testing.assert_close(current["tip_rcm"], env.tip_rcm)
    assert not current["inside_tissue"].item()
    torch.testing.assert_close(before["phase"], torch.tensor([env.HOLD]))


@pytest.mark.parametrize("gate", [None, False])
def test_retract_oracle_cycle_geometry_and_static_metrics(gate):
    env = make_env(n=8, motion_spec=static_motion(), retract=True)
    baseline = make_env(n=8, motion_spec=static_motion())
    oracle = OracleController()
    sequences = [[] for _ in range(env.num_envs)]
    finished, baseline_finished = {}, {}
    depths = env.depth_m.clone()
    entries, directions = env.entry_tissue.clone(), env.direction_tissue.clone()
    for _ in range(int(env.motion_spec.horizon_s / env.spec.control.dt)):
        for model, records in ((env, finished), (baseline, baseline_finished)):
            if len(records) == model.num_envs:
                continue
            # A false gate during withdrawal must not pause the waypoint.
            insert_gate = None
            if model is env and gate is False:
                insert_gate = model.phase != model.RETRACT
            action = oracle.act(None, oracle_info(model))
            if model is env:
                for slot, phase in enumerate(model.phase.tolist()):
                    if slot not in finished and (
                        not sequences[slot] or sequences[slot][-1] != phase
                    ):
                        sequences[slot].append(phase)
            _, _, terminated, _, info = model.step(action, insert_gate)
            assert not terminated.any()
            metrics = info["final_metrics"]
            for row, slot in enumerate(metrics["env_ids"].tolist()):
                if slot in records:
                    continue
                records[slot] = {key: value[row].item() for key, value in metrics.items()}
                if model is env:
                    assert info["phase"][slot] == env.RETRACT
                    assert not info["inside_tissue"][slot]
                    clearance_rcm = (
                        env.surface_rcm
                        + entries[slot]
                        - env.spec.phase.retract_clearance_m * directions[slot]
                    )
                    assert (
                        info["tip_rcm"][slot] - clearance_rcm
                    ).norm() <= env.spec.phase.align_tol_m
                    assert env.phase[slot] == env.ALIGN
                    assert env.retract_damage_m[slot] == 0
        if len(finished) == len(baseline_finished) == env.num_envs:
            break
    assert len(finished) == len(baseline_finished) == env.num_envs
    for slot, metrics in finished.items():
        assert sequences[slot] == [env.ALIGN, env.INSERT, env.HOLD, env.RETRACT]
        assert metrics["success"] and metrics["retract_complete"]
        assert metrics["damage_mm"] == pytest.approx(0, abs=1e-3)
        assert metrics["retract_damage_mm"] == pytest.approx(0, abs=1e-3)
        expected = (depths[slot] + env.spec.phase.retract_clearance_m).item()
        expected /= env.spec.phase.retract_speed_mps
        # Gating also selects the existing faster insertion speed.
        if gate is None:
            assert metrics["time_s"] - baseline_finished[slot]["time_s"] == pytest.approx(
                expected, abs=env.spec.control.dt * 2
            )


def test_default_and_explicit_false_retract_match():
    default, explicit = make_env(n=4), make_env(n=4, retract=False)
    oracle = OracleController()
    for _ in range(int(default.motion_spec.horizon_s / default.spec.control.dt)):
        a = default.step(oracle.act(None, oracle_info(default)))
        b = explicit.step(oracle.act(None, oracle_info(explicit)))
        for x, y in zip(a[:4], b[:4], strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for key in a[-1]["final_metrics"]:
            torch.testing.assert_close(
                a[-1]["final_metrics"][key],
                b[-1]["final_metrics"][key],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
        assert not a[-1]["final_metrics"]["retract_complete"].any()
        assert not a[-1]["final_metrics"]["retract_damage_mm"].any()


@pytest.mark.parametrize("success", [True, False])
def test_retract_timeout_preserves_hold_success(success):
    env = make_env(n=2, motion_spec=static_motion(), retract=True)
    env.phase[:] = env.RETRACT
    env.progress[:] = 1
    env.hold_steps[:] = 1
    env.success[:] = success
    env.tip_rcm[:] = env.surface_rcm + env.center_tissue
    env.time_s[:] = env.motion_spec.horizon_s - env.spec.control.dt
    env.tip_rcm[:, 0] += env.spec.phase.align_tol_m
    _, reward, _, truncated, info = env.step(torch.zeros(2, 3))
    metrics = info["final_metrics"]
    assert truncated.all()
    assert (metrics["success"] == success).all()
    assert not metrics["retract_complete"].any()
    assert (reward <= 0).all()  # No HOLD bonus during RETRACT.


def test_retract_damage_is_phase_specific_and_waypoint_tracks_tissue():
    env = make_env(n=2, retract=True)
    env.phase[:] = torch.tensor([env.HOLD, env.RETRACT])
    env.progress[:] = 1
    origin, waypoint = env._geometry()
    env.tip_rcm[:] = waypoint
    before = env.tip_rcm.clone()
    previous_progress = env.progress.clone()
    action = torch.zeros(2, 3)
    action[:, 0] = 1
    env.step(action, torch.zeros(2, dtype=torch.bool))
    assert env.retract_damage_m[0] == 0
    assert env.retract_damage_m[1] > 0
    torch.testing.assert_close(env.retract_damage_m[1], env.damage_m[1])
    from common.reward import lateral_displacement

    new_origin, new_waypoint = env._geometry()
    expected = lateral_displacement(before - origin, env.tip_rcm - new_origin, env.direction_tissue)
    torch.testing.assert_close(env.retract_damage_m[1], expected[1])
    assert env.progress[1] < previous_progress[1]
    torch.testing.assert_close(
        new_waypoint - new_origin,
        env.entry_tissue + env.direction_tissue * (env.progress * env.depth_m)[:, None],
    )


@pytest.mark.parametrize("retract", [False, True])
def test_workspace_penalty_only_on_termination_step(retract):
    penalized = make_env(n=4, motion_spec=static_motion(), retract=retract)
    baseline = make_env(n=4, motion_spec=static_motion(), retract=retract)
    baseline.spec = replace(
        baseline.spec, reward=replace(baseline.spec.reward, termination_penalty=0)
    )
    for env in (penalized, baseline):
        # Slots: workspace exit, horizon timeout, task completion, ongoing episode.
        env.tip_rcm[0, 0] = env.box[0, 1]
        env.clamp_steps[0] = env.spec.workspace.clamp_termination_steps - 1
        env.time_s[1] = env.motion_spec.horizon_s - env.spec.control.dt
        env.phase[2] = env.RETRACT if retract else env.HOLD
        env.phase_time_s[2] = env.spec.phase.hold_s
        if retract:
            env.progress[2] = -env.spec.phase.retract_clearance_m / env.depth_m[2]
            env.tip_rcm[2] = (
                env.surface_rcm
                + env.entry_tissue[2]
                - env.spec.phase.retract_clearance_m * env.direction_tissue[2]
            )
    action = torch.zeros(4, penalized.spec.control.action_dim)
    action[0, 0] = 1
    _, reward, terminated, truncated, _ = penalized.step(action)
    _, reference, _, _, _ = baseline.step(action)
    assert terminated.tolist() == [True, False, False, False]
    assert truncated.tolist() == [False, True, True, False]
    torch.testing.assert_close(
        reference - reward, terminated.float() * penalized.spec.reward.termination_penalty
    )
    # Auto-reset clears the terminal state; no second charge on the next step.
    action.zero_()
    torch.testing.assert_close(penalized.step(action)[1], baseline.step(action)[1])


def test_reset_explicit_lesions_and_tips_in_selected_slots():
    env = make_env(n=3)
    tips_rcm = env.tip_rcm[[2, 0]].clone()
    previous_rcm = env.tip_rcm[1].clone()
    previous_obs = env.history.get()[1].clone()
    env.time_s[:] = env.spec.control.dt
    origin_rcm, _ = env._geometry()
    obs = env.reset([2, 0], lesion_id=[4, 2], initial_tip_rcm=tips_rcm, continue_motion=True)
    assert env.lesion_id[[2, 0]].tolist() == [4, 2]
    torch.testing.assert_close(env.tip_rcm[[2, 0]], tips_rcm)
    torch.testing.assert_close(env.tip_rcm[1], previous_rcm)
    torch.testing.assert_close(obs[1], previous_obs)
    torch.testing.assert_close(env._geometry()[0], origin_rcm)
    with pytest.raises(ValueError, match="lesion_id"):
        env.reset([0], lesion_id=-1)
