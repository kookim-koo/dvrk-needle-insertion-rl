"""PSM mapping contracts; Isaac is never imported by these CPU tests."""

from dataclasses import replace

import torch

from common.scenario import load_scenario, plan_paths
from common.task_spec import PSMSpec, TaskSpec
from isaac_task.psm_mapping import joint_limits, joints_to_tip, tip_to_joints, transform_points
from light_env.needle_env import NeedleInsertionEnv


def test_workspace_round_trip():
    generator = torch.Generator().manual_seed(12)
    box = torch.tensor(
        [
            TaskSpec().workspace.x_range_m,
            TaskSpec().workspace.y_range_m,
            TaskSpec().workspace.z_range_m,
        ],
        dtype=torch.float64,
    )
    tip_rcm = box[:, 0] + torch.rand(4096, 3, generator=generator, dtype=torch.float64) * (
        box[:, 1] - box[:, 0]
    )
    for spec in (PSMSpec(), replace(PSMSpec(), tool_tip_offset_m=0.01)):
        joints = tip_to_joints(tip_rcm, spec)
        torch.testing.assert_close(joints_to_tip(joints, spec), tip_rcm, atol=1e-9, rtol=0)
        assert torch.count_nonzero(joints[:, 3:]) == 0


def test_all_planned_paths_within_limits():
    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    for path in plan_paths(scenario):
        distance = torch.linspace(
            -TaskSpec().phase.start_distance_m[1], path.depth_m, 128, dtype=torch.float64
        )
        tip_rcm = (
            torch.tensor(scenario.surface_center_rcm)
            + torch.tensor(path.entry_tissue)
            + distance[:, None] * torch.tensor(path.direction_tissue)
        )
        joints = tip_to_joints(tip_rcm)[:, :3]
        limits = joint_limits(joints)
        assert ((joints >= limits[:, 0]) & (joints <= limits[:, 1])).all()


def test_light_geometry_agreement():
    env = NeedleInsertionEnv(load_scenario("scenarios/liver_biopsy.yaml"), TaskSpec(), 16, seed=12)
    reconstructed_rcm = joints_to_tip(tip_to_joints(env.tip_rcm))
    torch.testing.assert_close(
        torch.nn.functional.normalize(reconstructed_rcm, dim=1),
        torch.nn.functional.normalize(env.tip_rcm, dim=1),
    )


def test_base_transform_round_trip():
    spec = replace(
        PSMSpec(),
        rcm_to_base_rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        rcm_to_base_translation_m=(0.1, -0.2, 0.3),
    )
    points_rcm = torch.tensor([[0.01, 0.02, 0.12]], dtype=torch.float64)
    points_base = transform_points(points_rcm, spec)
    torch.testing.assert_close(
        points_base, torch.tensor([[0.08, -0.19, 0.42]], dtype=torch.float64)
    )
    torch.testing.assert_close(transform_points(points_base, spec, inverse=True), points_rcm)


def test_evaluation_factory_matches_default():
    from evaluation.evaluate import evaluate

    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    calls = []

    def factory(*args, **kwargs):
        calls.append(kwargs)
        return NeedleInsertionEnv(*args, **kwargs)

    expected = evaluate("oracle", scenario, TaskSpec(), episodes=1, num_envs=1)
    actual = evaluate("oracle", scenario, TaskSpec(), episodes=1, num_envs=1, env_factory=factory)
    assert actual.equals(expected)
    assert calls == [{"motion_spec": TaskSpec().motion, "retract": False}]
