from pathlib import Path

import torch

from common.scenario import load_scenario, path_geometry, plan_paths
from common.task_spec import RandomizationSpec, TaskSpec
from light_env.needle_env import NeedleInsertionEnv

SCENARIO = load_scenario(Path("scenarios/liver_biopsy.yaml"))


def test_explicit_none_matches_fixed_resets():
    original = NeedleInsertionEnv(SCENARIO, TaskSpec(), 8, seed=48)
    fixed = NeedleInsertionEnv(SCENARIO, TaskSpec(), 8, seed=48, randomization=None)
    for ids in (None, [1, 6]):
        assert torch.equal(original.reset(ids), fixed.reset(ids))
        assert torch.equal(original.generator.get_state(), fixed.generator.get_state())
        for name, value in original.state_info().items():
            assert torch.equal(value, fixed.state_info()[name])


def test_randomized_reset_geometry_and_seed():
    spec = RandomizationSpec()
    options = dict(num_envs=128, seed=48, randomization=spec)
    env = NeedleInsertionEnv(SCENARIO, TaskSpec(), **options)
    repeat = NeedleInsertionEnv(SCENARIO, TaskSpec(), **options)
    for ids in (None, [1, 6]):
        assert torch.equal(env.reset(ids), repeat.reset(ids))
        origin_rcm = env.state_info()["tissue_origin_rcm"]
        delta_rcm = env.tip_rcm - (origin_rcm + env.entry_tissue)
        assert (delta_rcm.norm(dim=1) <= spec.start_radius_m + 1e-8).all()
        assert (delta_rcm[:, 2] < 0).all()
        assert env.surface_rcm.shape == (env.num_envs, 3)
        offsets_rcm = env.surface_rcm - torch.tensor(SCENARIO.surface_center_rcm)
        assert (offsets_rcm[:, :2].abs() <= spec.tissue_offset_xy_m).all()
        assert (offsets_rcm[:, 2] == 0).all()
        clearance = env.radius_m + spec.lesion_margin_m
        assert (
            env.center_tissue[:, :2].abs() + clearance[:, None] <= env.size_tissue[:2] / 2
        ).all()
        z = env.center_tissue[:, 2]
        assert (z >= clearance).all() and (z + clearance <= env.size_tissue[2]).all()
        assert ((z >= spec.lesion_depth_m[0]) & (z <= spec.lesion_depth_m[1])).all()
        diameter = 2 * env.radius_m
        assert (
            (diameter >= spec.lesion_diameter_m[0]) & (diameter <= spec.lesion_diameter_m[1])
        ).all()
        assert (env.lesion_id == 0).all() and (env.entry_tissue[:, 2] == 0).all()
        center_rcm = env.surface_rcm + env.center_tissue
        cross = torch.linalg.cross(env.direction_tissue, center_rcm)
        torch.testing.assert_close(cross, torch.zeros_like(cross), atol=1e-8, rtol=0)
        for name in ("surface_rcm", "center_tissue", "tip_rcm", "radius_m"):
            value = getattr(env, name)
            assert torch.equal(value, getattr(repeat, name))
            assert not torch.equal(value[0], value[1])


def test_batched_paths_match_fixed_planner():
    paths = plan_paths(SCENARIO)
    centers_tissue = torch.tensor([x.center_tissue for x in SCENARIO.lesions])
    surface_rcm = torch.tensor(SCENARIO.surface_center_rcm).expand_as(centers_tissue)
    batched = path_geometry(surface_rcm, centers_tissue, lambda points: points.norm(dim=-1))
    for actual, field in zip(batched, ("entry_tissue", "direction_tissue", "depth_m"), strict=True):
        torch.testing.assert_close(
            actual, torch.tensor([getattr(path, field) for path in paths], dtype=actual.dtype)
        )
