"""Oracle acceptance measurements, one complete episode per environment."""

import pytest
import torch

from light_env.oracle import OracleController
from tests.test_needle_env import make_env, oracle_info, static_motion


@pytest.mark.parametrize("static", [True, False], ids=["static", "default_motion"])
def test_oracle(static):
    env = make_env(motion_spec=static_motion() if static else None)
    oracle = OracleController()
    finished = torch.zeros(64, dtype=torch.bool)
    records = []
    phases = set()
    obs = env.history.get()
    info = oracle_info(env)
    previous_phase = env.phase.clone()
    for _ in range(1000):
        obs, _, terminated, truncated, info = env.step(oracle.act(obs, info))
        assert ((info["phase"][~finished] - previous_phase[~finished]).abs() <= 1).all()
        assert (info["phase"][~finished] >= previous_phase[~finished]).all()
        previous_phase = info["phase"].clone()
        phases.update(info["phase"].tolist())
        final = info["final_metrics"]
        ids = final["env_ids"]
        fresh = ~finished[ids]
        records.append({key: value[fresh] for key, value in final.items()})
        finished[ids] = True
        if finished.all():
            break
    assert finished.all()
    assert phases == {env.ALIGN, env.INSERT, env.HOLD}
    assert (env.phase[terminated | truncated] == env.ALIGN).all()
    success = torch.cat([r["success"] for r in records]).float().mean().item()
    error_mm = torch.cat([r["target_error_mm"] for r in records]).mean().item()
    damage_mm = torch.cat([r["damage_mm"] for r in records])
    print(
        f"\n{'static' if static else 'default motion'}: success={success:.6f}, "
        f"mean target error={error_mm:.6f} mm"
    )
    assert success >= (1.0 if static else 0.95)
    if static:
        assert error_mm < 0.5
        torch.testing.assert_close(damage_mm, torch.zeros_like(damage_mm), atol=1e-3, rtol=0)
