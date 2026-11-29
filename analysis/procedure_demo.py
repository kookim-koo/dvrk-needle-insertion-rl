"""Run a scripted or recorded webcam procedure (python -m analysis.procedure_demo)."""

import argparse
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from common.scenario import Scenario, load_scenario, plan_paths
from common.target_motion import DelayedNoisyObserver
from common.task_spec import HandSpec, IncisionSpec, MotionSpec, ProcedureSpec, TaskSpec
from evaluation.controller import make_controller
from hand_tracker.gestures import GestureTracker
from hand_tracker.messages import VERSION
from hand_tracker.recording import replay
from light_env.needle_env import NeedleInsertionEnv
from ros2_ws.src.needle_assist_ros.needle_assist_ros.logic.incision import tissue_to_image
from ros2_ws.src.needle_assist_ros.needle_assist_ros.logic.procedure import Procedure, State

PHASES = ("ALIGN", "INSERT", "HOLD", "RETRACT")


def hand_message(time_s: float, gesture: str = "none", tip_image=None, *events: str) -> dict:
    """Build a T-13 message with normalized image XYZ and a timestamp in seconds."""
    return dict(
        version=VERSION,
        timestamp=time_s,
        gesture=gesture,
        events=list(events),
        hand_present=tip_image is not None,
        index_tip=tip_image,
    )


def scripted_messages(scenario: Scenario, spec: TaskSpec) -> Iterator[dict]:
    """Select the first lesion and clutch forward from just beyond arming range."""
    incision, procedure, hand = IncisionSpec(), ProcedureSpec(), HandSpec()
    path = plan_paths(scenario)[0]
    dt = spec.control.dt
    yield hand_message(0)
    offsets_m = np.arange(
        -incision.min_length_m,
        incision.min_length_m + incision.resample_spacing_m,
        incision.resample_spacing_m,
    )
    for i, offset_m in enumerate(offsets_m, 1):
        xy_image = tissue_to_image(np.asarray(path.entry_tissue) + (offset_m, 0, 0), scenario)
        yield hand_message(i * dt, "pinch", [*xy_image, 0], *(("pinch_start",) if i == 1 else ()))
    now = (len(offsets_m) + 1) * dt
    yield hand_message(now, "open_palm", [*xy_image, 0], "pinch_end")
    for wait_s in np.arange(dt, hand.confirm_hold_s, dt):
        yield hand_message(now + wait_s, "open_palm", [*xy_image, 0])
    now += hand.confirm_hold_s
    yield hand_message(now, "open_palm", [*xy_image, 0], "confirm")
    now += dt
    yield hand_message(now, "pinch", [*xy_image, 0], "pinch_start")
    travel_m = max(spec.phase.start_distance_m)
    for distance_m in np.linspace(0, travel_m, math.ceil(travel_m / spec.control.step_limit_m) + 1)[
        1:
    ]:
        now += dt
        yield hand_message(now, "pinch", [*xy_image, distance_m / procedure.approach_scale])
    now += dt
    yield hand_message(now, "thumbs_up", [*xy_image, 0], "pinch_end")
    for wait_s in np.arange(dt, hand.start_hold_s, dt):
        yield hand_message(now + wait_s, "thumbs_up", [*xy_image, 0])
    yield hand_message(now + hand.start_hold_s, "thumbs_up", [*xy_image, 0], "start")


def recorded_messages(path: Path) -> Iterator[dict]:
    """Replay a T-13 landmark recording through the original gesture tracker."""
    tracker = GestureTracker()
    with path.open() as stream:
        for frame in replay(stream):
            gesture, tip_image, events = tracker.update(frame)
            yield hand_message(
                frame.timestamp, gesture, None if tip_image is None else list(tip_image), *events
            )


@torch.no_grad()
def run_demo(
    scenario: Scenario,
    controller: str = "pid_kalman",
    imaging: str = "realistic",
    messages: Iterable[dict] | None = None,
    *,
    seed: int = 0,
) -> dict:
    """Return timestamped transitions and tissue-frame metrics for one session."""
    spec = TaskSpec()
    spec = replace(spec, motion=MotionSpec.imaging(imaging, spec.motion))
    procedure = Procedure(scenario, phase=spec.phase)
    env = NeedleInsertionEnv(scenario, spec, 1, seed=seed, retract=True)
    agent = make_controller(controller, spec)
    agent.reset(None)
    dt = spec.control.dt
    ids = torch.arange(env.num_envs)
    entries_tissue = env.entry_table
    guides = DelayedNoisyObserver(
        spec.motion, 1, entries_tissue.numel(), env.device, torch.Generator().manual_seed(seed), dt
    )
    origin_rcm, _ = env._geometry()
    guides.reset(ids, (entries_tissue + origin_rcm).reshape(1, -1))
    if messages is None:
        env.tip_rcm[:] = origin_rcm + entries_tissue[0]
        env.tip_rcm[:, 2] -= procedure.spec.arm_distance_m + spec.phase.start_distance_m[0]
    frames = iter(scripted_messages(scenario, spec) if messages is None else messages)
    start_s = None
    for message in frames:
        now = message["timestamp"]
        start_s = now if start_s is None else start_s
        env.time_s.fill_(min(now - start_s, spec.motion.horizon_s - dt))
        origin_rcm, _ = env._geometry()
        observed_rcm = guides.observe((entries_tissue + origin_rcm).reshape(1, -1), env.time_s)
        estimated_tissue = observed_rcm.reshape_as(entries_tissue) - origin_rcm
        estimated_tissue[:, 2] = 0
        output = procedure.update(
            message,
            env.tip_rcm[0].numpy(),
            origin_rcm[0].numpy(),
            estimated_entries_tissue=dict(
                zip(env.lesion_table.tolist(), estimated_tissue.numpy(), strict=True)
            ),
        )
        if output.auto_active:
            obs = env.reset(
                lesion_id=procedure.selection.lesion_id,
                initial_tip_rcm=env.tip_rcm.clone(),
                continue_motion=True,
            )
            break
        action = (
            torch.as_tensor(output.delta_rcm, dtype=env.tip_rcm.dtype)[None]
            / spec.control.step_limit_m
        )
        env.tip_rcm = env._move_tip(action / action.norm(dim=1, keepdim=True).clamp_min(1))

    final = {}
    if procedure.state == State.AUTO:
        auto_start_s, elapsed_origin_s = now, env.time_s.item()
        pending = next(frames, None)

        def events_through(time_s: float) -> list[str]:
            nonlocal pending
            events = []
            while pending is not None and pending["timestamp"] <= time_s:
                events.extend(pending["events"])
                pending = next(frames, None)
            return events

        while procedure.state == State.AUTO:
            origin_rcm, _ = env._geometry()
            output = procedure.update(
                hand_message(now, "none", None, *events_through(now)),
                env.tip_rcm[0].numpy(),
                origin_rcm[0].numpy(),
                PHASES[int(env.phase[0])],
            )
            if not output.auto_active:
                break
            action = agent.act(obs, env.state_info())
            obs, _, terminated, truncated, info = env.step(
                *(action if agent.uses_gate else (action,))
            )
            now += dt
            if terminated[0] or truncated[0]:
                final = info["final_metrics"]
                procedure.update(
                    hand_message(now),
                    info["tip_rcm"][0].numpy(),
                    origin_rcm[0].numpy(),
                    PHASES[int(info["phase"][0])],
                    retracted=bool(final["retract_complete"][0]),
                    failed=True,
                )

        if not final:
            final = env.episode_metrics(ids)
            withdrawn = output.retract_target_rcm is not None
            while procedure.retract_target_tissue is not None:
                now += dt
                motion_s = min(elapsed_origin_s + now - auto_start_s, spec.motion.horizon_s)
                origin_rcm = env.surface_rcm + env.motion.offset(torch.tensor([motion_s]))
                output = procedure.update(
                    hand_message(now, "none", None, *events_through(now)),
                    env.tip_rcm[0].numpy(),
                    origin_rcm[0].numpy(),
                )
                env.tip_rcm[0] = torch.as_tensor(output.retract_target_rcm)
            final.update(success=torch.tensor([False]), retract_complete=torch.tensor([withdrawn]))
        final["time_s"] = torch.tensor([now - auto_start_s])
        remaining = frames if pending is None else chain((pending,), frames)
        for message in remaining:
            if message["events"]:
                # Pending frames at a terminal control tick can precede the tick itself.
                message = dict(message, timestamp=max(now, message["timestamp"]))
                procedure.update(message, env.tip_rcm[0].numpy(), origin_rcm[0].numpy())

    metrics = dict(procedure.metrics, interventions=procedure.metrics["aborts"])
    for key, value in final.items():
        if key != "env_ids":
            item = value.item()
            metrics[key] = item if math.isfinite(item) else None
    metrics.setdefault("target_error_mm", None)
    metrics.setdefault("entry_error_mm", None)
    metrics.setdefault("damage_mm", 0.0)
    metrics.setdefault("time_s", None)
    metrics.setdefault("success", False)
    metrics.setdefault("retract_complete", False)
    return dict(
        controller=controller,
        imaging=imaging,
        state=procedure.state,
        lesion_id=(
            procedure.selection.lesion_id
            if procedure.selection is not None and procedure.selection.accepted
            else None
        ),
        transitions=procedure.transitions,
        ignored_events=procedure.ignored,
        metrics=metrics,
    )


def main() -> None:
    """Write the JSON session log and print its path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default="pid_kalman")
    parser.add_argument(
        "--imaging", default="realistic", choices=("optimistic", "realistic", "degraded")
    )
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/liver_biopsy.yaml"))
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/procedure_demo.json"))
    args = parser.parse_args()
    messages = None if args.recording is None else recorded_messages(args.recording)
    result = run_demo(
        load_scenario(args.scenario), args.controller, args.imaging, messages, seed=args.seed
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
