from dataclasses import replace

import numpy as np
from needle_assist_ros.logic.incision import tissue_to_image
from needle_assist_ros.logic.liver import place_liver
from needle_assist_ros.logic.scene import HandParser, Scene

from common.scenario import load_scenario, plan_paths
from common.task_spec import MotionSpec, SceneSpec
from hand_tracker.messages import VERSION, encode


def frame(t=0, gesture="none", events=(), tip=(0.5, 0.5, 0.0)):
    return dict(
        version=VERSION,
        timestamp=t,
        hand_present=True,
        gesture=gesture,
        events=list(events),
        index_tip=list(tip),
    )


def test_bridge_validation():
    parser = HandParser()
    message = frame()
    assert parser.parse(encode(message)) == message
    for payload in (b"garbage", b"{}", b"\xff", encode(message).replace(b"0.5", b"NaN")):
        assert parser.parse(payload) is None
    assert parser.invalid == 4


def test_scene_reveal_and_clear():
    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    spec = SceneSpec()
    scene = Scene(scenario, MotionSpec.imaging("us_fast"), spec, "file:///liver.stl", np.eye(4))

    def anatomy():
        return [m for m in scene.markers() if m.kind in {"MESH_RESOURCE", "SPHERE"}]

    assert not anatomy()
    draw_incision(scene)
    assert not anatomy()
    scene.hand(frame(10, "open_palm", ("confirm",)))
    assert scene.procedure.selection.accepted
    for name, rgba in (("tissue_true", spec.true_rgba), ("tissue_estimated", spec.estimated_rgba)):
        markers = [m for m in anatomy() if m.frame == name]
        assert sum(m.kind == "SPHERE" for m in markers) == len(scenario.lesions)
        assert [m.mesh_uri for m in markers if m.kind == "MESH_RESOURCE"] == ["file:///liver.stl"]
        assert all(m.rgba == rgba for m in markers)
    scene.hand(frame(11, "fist", ("clear",)))
    assert not anatomy()


def draw_incision(scene):
    entry_tissue = np.array(plan_paths(scene.scenario)[0].entry_tissue)
    for i, x_m in enumerate(np.linspace(-0.004, 0.004, 9)):
        xy = tissue_to_image(entry_tissue + [x_m, 0, 0], scene.scenario)
        scene.hand(frame(i, "pinch", ("pinch_start",) if i == 0 else (), (*xy, 0)))
    assert len(next(m.points for m in scene.markers() if m.name == "stroke")) > 1
    scene.hand(frame(9, events=("pinch_end",)))


def test_liver_marker_pose_matches_placement():
    scenario = load_scenario("scenarios/liver_biopsy.yaml")
    spec = replace(SceneSpec(), mesh_rotation_xyz_rad=(2.9, 0.23, -0.45))
    triangles_mesh = np.array([[[0.04, 0.03, 0.01], [0.12, 0.03, 0.01], [0.08, 0.11, 0.01]]])
    transform = place_liver(triangles_mesh, spec)
    scene = Scene(scenario, MotionSpec.imaging("us_fast"), spec, "file:///liver.stl", transform)
    draw_incision(scene)
    scene.hand(frame(10, "open_palm", ("confirm",)))
    meshes = [m for m in scene.markers() if m.kind == "MESH_RESOURCE"]
    assert len(meshes) == 2
    for marker in meshes:
        q_xyz = np.array(marker.quaternion[:3])
        q_w = marker.quaternion[3]
        np.testing.assert_allclose(np.linalg.norm(marker.quaternion), 1.0)
        cross = 2 * np.cross(q_xyz, triangles_mesh)
        posed_tissue = triangles_mesh + q_w * cross + np.cross(q_xyz, cross) + marker.position
        expected_tissue = triangles_mesh @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(posed_tissue, expected_tissue, atol=1e-12)


def test_frame_delay():
    profile = MotionSpec.imaging("us_fast")
    delay = profile.delay_steps[0]
    motion = replace(
        profile,
        delay_steps=(delay, delay),
        observation_noise_std_m=(0, 0),
        frame_rate_hz=(1 / Scene.dt, 1 / Scene.dt),
    )
    scene = Scene(load_scenario("scenarios/liver_biopsy.yaml"), motion)
    previous = []
    for step in range(delay + 2):
        scene.advance()
        previous.append(scene.true_rcm)
        if step >= delay:
            np.testing.assert_allclose(scene.estimated_rcm, previous[step - delay])
            assert not np.array_equal(scene.true_rcm, scene.estimated_rcm)
