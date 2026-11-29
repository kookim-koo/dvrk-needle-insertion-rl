"""Evaluation contracts, controller lifecycle and missing-crossing statistics."""

from dataclasses import fields, replace

import pandas as pd
import pytest
import torch

from common.scenario import load_scenario
from common.task_spec import MotionSpec, TaskSpec
from evaluation.controller import make_controller, register
from evaluation.evaluate import COLUMNS, evaluate, summarize
from light_env.needle_env import NeedleInsertionEnv
from light_env.oracle import OracleController


@pytest.fixture
def scenario():
    return load_scenario("scenarios/liver_biopsy.yaml")


def test_oracle_rows_csv_and_determinism(scenario, tmp_path):
    df = evaluate("oracle", scenario, TaskSpec(), episodes=100)
    assert len(df) == 100
    assert list(df.columns) == COLUMNS
    assert df.success.mean() >= 0.95
    assert set(df.lesion_id) == {lesion.id for lesion in scenario.lesions}
    path = tmp_path / "episodes.csv"
    df.to_csv(path, index=False)
    pd.testing.assert_frame_equal(df, pd.read_csv(path), check_dtype=False)
    repeat = evaluate("oracle", scenario, TaskSpec(), episodes=100)
    pd.testing.assert_frame_equal(df, repeat)


@pytest.mark.parametrize(
    "condition,field",
    [
        ("fast_breath", "period_s"),
        ("large", "main_peak_to_peak_m"),
        ("irregular", "variation"),
        ("cough", "cough_enabled"),
    ],
)
def test_heldout_changes_only_intended_field(condition, field, scenario, monkeypatch):
    base, heldout = MotionSpec(), MotionSpec.heldout(condition)
    assert getattr(base, field) != getattr(heldout, field)
    for item in fields(base):
        if item.name != field:
            assert getattr(base, item.name) == getattr(heldout, item.name)
    import evaluation.evaluate as module

    actual_env = module.NeedleInsertionEnv
    selected = []

    def capture(*args, **kwargs):
        selected.append(kwargs["motion_spec"])
        return actual_env(*args, **kwargs)

    monkeypatch.setattr(module, "NeedleInsertionEnv", capture)
    assert len(evaluate("oracle", scenario, TaskSpec(), episodes=1, condition=condition)) == 1
    assert selected == [heldout]


def test_no_crossing_and_summary(scenario):
    spec = TaskSpec()
    motion = replace(
        spec.motion,
        main_peak_to_peak_m=(0, 0),
        cardiac_amplitude_m=(0, 0),
        horizon_s=spec.control.dt * 2,
    )
    env = NeedleInsertionEnv(scenario, spec, 1, motion_spec=motion)
    _, _, _, done, info = env.step(torch.zeros(1, spec.control.action_dim))
    assert done.item()
    assert torch.isnan(info["final_metrics"]["entry_error_mm"]).all()
    assert torch.isnan(info["final_metrics"]["target_error_mm"]).all()
    df = evaluate("oracle", scenario, replace(spec, motion=motion), episodes=3)
    assert df.entry_error_mm.isna().all()
    assert df.jitter_mm.isna().all()
    assert df.target_error_mm.isna().all()
    summary = summarize(df)
    assert summary.crossed.sum() == 0
    assert summary.jitter_mm_mean.isna().all()
    assert summary.reached_hold.sum() == 0
    assert summary.target_error_mm_mean.isna().all()
    assert summary.target_error_mm_std.isna().all()
    assert summary.entry_error_mm_mean.isna().all()
    # Missing crossings and HOLD samples must not bias error statistics.
    mixed = pd.concat([df.iloc[[0]]] * 3, ignore_index=True)
    mixed.loc[0, "entry_error_mm"] = 1.0
    mixed.loc[1, "entry_error_mm"] = 3.0
    mixed.loc[0, "target_error_mm"] = 2.0
    mixed.loc[1, "target_error_mm"] = 4.0
    row = summarize(mixed).iloc[0]
    assert row.episodes == 3 and row.crossed == 2
    assert row.reached_hold == 2
    assert row.target_error_mm_mean == 3.0
    assert row.target_error_mm_std == pytest.approx(2**0.5)
    assert row.entry_error_mm_mean == 2.0
    assert row.entry_error_mm_std == pytest.approx(2**0.5)


def test_registry_gate_resets_and_last_batch_order(scenario, monkeypatch):
    import evaluation.controller as registry

    monkeypatch.setattr(registry, "_FACTORIES", registry._FACTORIES.copy())

    class GatedOracle(OracleController):
        uses_gate = True

        def __init__(self, spec):
            super().__init__(spec)
            self.resets = []

        def reset(self, env_ids):
            self.resets.append(None if env_ids is None else env_ids.clone())

        def act(self, obs, info):
            return super().act(obs, info), torch.ones(obs.shape[0], dtype=torch.bool)

    register("test_gate", GatedOracle)
    with pytest.raises(ValueError, match="already registered"):
        register("test_gate", GatedOracle)
    with pytest.raises(ValueError, match="Unknown controller"):
        make_controller("missing", TaskSpec())
    spec = TaskSpec()
    # All slots timeout on the same step; each final batch must keep lowest ids.
    spec = replace(spec, motion=replace(spec.motion, horizon_s=spec.control.dt * 2))
    agent = make_controller("test_gate", spec)
    df = evaluate(agent, scenario, spec, episodes=5, num_envs=4)
    assert len(df) == 5
    assert agent.resets[0] is None
    assert len(agent.resets) == 3
    for ids in agent.resets[1:]:
        torch.testing.assert_close(ids, torch.arange(4))
    env = NeedleInsertionEnv(scenario, spec, 4)
    expected = []
    for _ in range(2):
        _, _, _, _, info = env.step(torch.zeros(4, spec.control.action_dim))
        expected.extend(info["final_metrics"]["lesion_id"].tolist())
    assert df.lesion_id.tolist() == expected[:5]


@pytest.mark.parametrize("kwargs", [{"episodes": 0}, {"num_envs": 0}, {"condition": "bad"}])
def test_invalid_inputs(scenario, kwargs):
    with pytest.raises(ValueError):
        evaluate("oracle", scenario, TaskSpec(), **kwargs)


@pytest.mark.parametrize("episodes", [2, 6])
def test_slot_quotas_include_slow_episodes(scenario, monkeypatch, episodes):
    import evaluation.evaluate as module

    finishes = []

    class TaggedEnv(NeedleInsertionEnv):
        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            metrics = result[-1]["final_metrics"]
            ids = metrics["env_ids"]
            # Expose slot ids in the test CSV without changing production columns.
            metrics["lesion_id"] = ids.clone()
            finishes.extend(ids.tolist())
            return result

    class SlotGate(OracleController):
        uses_gate = True

        def act(self, obs, info):
            gate = torch.arange(len(obs)) % 2 == 0
            return super().act(obs, info), gate

    monkeypatch.setattr(module, "NeedleInsertionEnv", TaggedEnv)
    df = evaluate(SlotGate(), scenario, TaskSpec(), episodes=episodes, num_envs=4)
    q, r = divmod(episodes, 4)
    quotas = [q + (slot < r) for slot in range(4)]
    assert len(df) == episodes
    assert df.groupby("lesion_id").size().reindex(range(4), fill_value=0).tolist() == quotas
    # Fast slots finish repeatedly while odd slots wait for the horizon.
    assert finishes.count(0) > quotas[0]
    assert not df.loc[df.lesion_id % 2 == 1, "success"].any()
    remaining, expected = quotas.copy(), []
    for slot in finishes:
        if remaining[slot]:
            expected.append(slot)
            remaining[slot] -= 1
    assert df.lesion_id.tolist() == expected


def test_retract_evaluation_csv_and_summary(scenario, tmp_path):
    spec = TaskSpec()
    spec = replace(
        spec,
        motion=replace(spec.motion, main_peak_to_peak_m=(0, 0), cardiac_amplitude_m=(0, 0)),
    )
    df = evaluate("oracle", scenario, spec, episodes=8, num_envs=8, retract=True)
    assert list(df.columns) == COLUMNS
    assert df.success.all() and df.retract_complete.all()
    assert (df.retract_damage_mm <= df.damage_mm).all()
    path = tmp_path / "retract.csv"
    df.to_csv(path, index=False)
    pd.testing.assert_frame_equal(df, pd.read_csv(path), check_dtype=False)
    summary = summarize(df)
    assert (summary.retract_completion_rate == 1).all()
    assert (summary.retract_damage_mm_mean < 1e-3).all()


def test_full_success_requires_success_and_retract(scenario):
    without = evaluate("oracle", scenario, TaskSpec(), episodes=4, num_envs=4)
    assert without.success.any() and not without.full_success.any()
    assert (summarize(without).full_success_rate == 0).all()
    with_retract = evaluate("oracle", scenario, TaskSpec(), episodes=4, num_envs=4, retract=True)
    pd.testing.assert_series_equal(
        with_retract.full_success,
        (with_retract.success & with_retract.retract_complete).rename("full_success"),
    )
    # Synthetic combinations exercise both failure cases independently of dynamics.
    rows = pd.concat([with_retract.iloc[[0]]] * 4, ignore_index=True)
    rows["success"] = [True, True, False, False]
    rows["retract_complete"] = [True, False, True, False]
    rows["full_success"] = rows.success & rows.retract_complete
    assert summarize(rows).iloc[0].full_success_rate == 0.25


@pytest.mark.parametrize("imaging", ["optimistic", "realistic", "degraded"])
def test_evaluation_imaging(imaging, scenario):
    spec = TaskSpec()
    spec = replace(spec, motion=replace(spec.motion, horizon_s=spec.control.dt * 2))
    rows = evaluate(
        "pid_kalman",
        scenario,
        spec,
        episodes=2,
        num_envs=2,
        imaging=imaging,
        condition="cough",
        retract=True,
    )
    assert set(rows.imaging) == {imaging} and set(rows.condition) == {"cough"}
    assert set(summarize(rows).imaging) == {imaging}
    mixed = pd.concat([rows, rows.assign(imaging="another")])
    assert set(summarize(mixed).imaging) == {imaging, "another"}
