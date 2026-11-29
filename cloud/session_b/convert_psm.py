"""Convert a flattened dvrk_model PSM URDF to a fixed-base USD."""

import argparse
import json
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

from common.task_spec import PSMSpec
from isaac_task.urdf_kinematics import URDFKinematics

OUTPUT = Path("outputs/session_b")


def write_json(path: Path, data: dict) -> None:
    """Publish a completed JSON output atomically."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@contextmanager
def launch_isaac(*, enable_cameras: bool = False):
    """Keep the headless application alive while callers use Isaac APIs."""
    from isaaclab.app import AppLauncher

    # TODO(T-27): verify on cloud: headless launch and optional cameras.
    app = AppLauncher(headless=True, enable_cameras=enable_cameras).app
    try:
        yield app
    except SystemExit as stop:
        # Keep the caller's exit status; closing the app could replace it with 0.
        if stop.code not in (None, 0):
            print(stop.code, file=sys.stderr, flush=True)
        os._exit(0 if stop.code in (None, 0) else 1)
    except BaseException:
        # Print and exit nonzero here: SimulationApp.close() can block, or end the process
        # with status 0, which would hide the error and mark the step as done.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    _release_stop_handler()
    app.close()


def _release_stop_handler() -> None:
    """Stop Isaac Lab from rendering forever when the timeline stops during app close."""
    try:
        from isaaclab.sim import SimulationContext
    except ImportError:
        return
    sim = SimulationContext.instance()
    if sim is not None:
        sim._disable_app_control_on_stop_handle = True


def main(argv: list[str] | None = None) -> None:
    """Resolve mesh paths, convert, and record names and SI limits and gains."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--meshes", type=Path, required=True, help="Copied dvrk_model share root")
    parser.add_argument("--out", type=Path, default=OUTPUT / "psm")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    manifest, usd = out / "psm_asset.json", out / "psm.usd"
    if manifest.is_file() and usd.is_file():
        return
    root = ET.parse(args.urdf)
    for mesh in root.iter("mesh"):
        name = mesh.attrib["filename"]
        base = args.meshes if name.startswith("package://dvrk_model/") else args.urdf.parent
        path = base / name.removeprefix("package://dvrk_model/").removeprefix("file://")
        if not path.is_file():
            parser.error(f"Missing mesh {path}. Check --meshes and the URDF mesh URIs.")
        mesh.set("filename", str(path.resolve()))
    robot = URDFKinematics(args.urdf)
    out.mkdir(parents=True, exist_ok=True)
    resolved = out / "resolved.urdf"
    root.write(resolved)
    # TODO(T-27): verify on cloud: converter, USD prim names and physics properties.
    with launch_isaac():
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
        from pxr import PhysxSchema, Tf, Usd, UsdPhysics

        drive = UrdfConverterCfg.JointDriveCfg
        spec = PSMSpec()
        gains = dict(stiffness=spec.drive_stiffness, damping=spec.drive_damping)
        UrdfConverter(
            UrdfConverterCfg(
                asset_path=str(resolved),
                usd_dir=str(out),
                usd_file_name=usd.name,
                force_usd_conversion=True,
                fix_base=True,
                merge_fixed_joints=False,
                self_collision=False,
                joint_drive=drive(target_type="position", gains=drive.PDGainsCfg(**gains)),
            )
        )
        stage = Usd.Stage.Open(str(usd))
        bodies, joints = set(), set()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies.add(prim.GetName())
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            if prim.IsA(UsdPhysics.Joint):
                joints.add(prim.GetName())
        stage.GetRootLayer().Save()
        names = {name: Tf.MakeValidIdentifier(name) for name in robot.actuated_joints}
        if set(names.values()) - joints or len(set(names.values())) != len(names):
            raise ValueError(f"Could not match URDF joints to USD joints: {sorted(joints)}")
        links = {link: Tf.MakeValidIdentifier(link) for link in sorted(robot.links)}
        write_json(
            manifest,
            dict(
                usd_path=usd.name,
                joint_names=list(names.values()),
                urdf_to_usd_joints=names,
                body_names=sorted(bodies),
                urdf_to_usd_bodies=links,
                body_joint_chains={
                    link: [joint.name for joint in robot.chain(link) if joint.name in names]
                    for link in links
                },
                joint_limits={name: robot.joints[src].limits for src, name in names.items()},
                drive_gains=gains,
            ),
        )


if __name__ == "__main__":
    main()


def stop_timeline_released() -> None:
    """Stop the timeline without Isaac Lab's stop handler waiting for play again."""
    _release_stop_handler()
    try:
        import omni.timeline
    except ImportError:
        return
    omni.timeline.get_timeline_interface().stop()


@contextmanager
def no_stop_wait():
    """Skip Isaac Lab's wait-for-play loop while a new SimulationContext stops the timeline.

    The base constructor calls ``stop()`` after Isaac Lab subscribes its stop handler, so a
    second environment in one running app would otherwise render forever.
    """
    try:
        from isaaclab.sim import SimulationContext
    except ImportError:
        yield
        return
    original = SimulationContext._app_control_on_stop_handle_fn
    SimulationContext._app_control_on_stop_handle_fn = lambda self, *args: None
    try:
        yield
    finally:
        SimulationContext._app_control_on_stop_handle_fn = original
