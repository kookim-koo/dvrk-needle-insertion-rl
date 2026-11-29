"""Scripted needle insertion; all positions are meters in the named frame."""

from dataclasses import replace

import torch

from common.observation import HistoryBuffer, build_step_obs
from common.reward import compute_reward, lateral_displacement
from common.scenario import Scenario, path_geometry, plan_paths
from common.target_motion import DelayedNoisyObserver, RespiratoryMotion
from common.task_spec import ControlSpec, MotionSpec, RandomizationSpec, TaskSpec
from light_env.liver_table import LiverTable


class NeedleInsertionEnv:
    """Batched RCM-constrained tip model with ALIGN, INSERT, HOLD and optional RETRACT phases."""

    ALIGN, INSERT, HOLD, RETRACT = range(4)
    observation_shape = (TaskSpec().control.history_len, TaskSpec().control.obs_dim)
    privileged_state_shape = (14,)
    action_shape = (TaskSpec().control.action_dim,)

    def __init__(
        self,
        scenario: Scenario,
        spec: TaskSpec,
        num_envs: int,
        device: torch.device | str = "cpu",
        seed: int = 0,
        lesion_ids: list[int] | None = None,
        motion_spec: MotionSpec | None = None,
        retract: bool = False,
        randomization: RandomizationSpec | LiverTable | None = None,
    ) -> None:
        self.spec, self.num_envs, self.device = spec, num_envs, torch.device(device)
        self.retract = retract
        self.motion_spec = motion_spec or spec.motion
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.observation_shape = (spec.control.history_len, spec.control.obs_dim)
        self.action_shape = (spec.control.action_dim,)

        def tensor(value):
            return torch.tensor(value, device=self.device, dtype=torch.float32)

        self.randomization = randomization
        self._nominal_surface_rcm = tensor(scenario.surface_center_rcm)
        self.surface_rcm = self._nominal_surface_rcm
        self.size_tissue = tensor(scenario.tissue_size_m)
        if randomization is None:
            lesions = [x for x in scenario.lesions if lesion_ids is None or x.id in lesion_ids]
            if not lesions or (
                lesion_ids is not None and set(lesion_ids) != {x.id for x in lesions}
            ):
                raise ValueError("lesion_ids must select existing lesions")
            paths = {p.lesion_id: p for p in plan_paths(scenario)}
            self.lesion_table = torch.tensor([x.id for x in lesions], device=self.device)
            self.center_table = tensor([x.center_tissue for x in lesions])
            self.entry_table = tensor([paths[x.id].entry_tissue for x in lesions])
            self.direction_table = tensor([paths[x.id].direction_tissue for x in lesions])
            self.depth_table = tensor([paths[x.id].depth_m for x in lesions])
            self.radius_table = tensor([x.diameter_m / 2 for x in lesions])
        else:
            if lesion_ids is not None:
                raise ValueError("lesion_ids selects fixed scenario lesions only")
            if isinstance(randomization, LiverTable):
                offsets = randomization.entry_offset_m.to(self._nominal_surface_rcm)
                centers = randomization.center_tissue.to(self._nominal_surface_rcm)
                radii = randomization.radius_m.to(self._nominal_surface_rcm)
                self.randomization = replace(
                    randomization, entry_offset_m=offsets, center_tissue=centers, radius_m=radii
                )
                self.entry_offset_rcm_m = tensor([0.0, 0.0, 0.0]).expand(num_envs, -1).clone()
                clearance = radii + randomization.spec.lesion_margin_m
                if not (
                    (self._nominal_surface_rcm[2] + offsets[:, 2] > 0).all()
                    and (
                        centers[:, :2].abs() + clearance[:, None] <= self.size_tissue[:2] / 2 + 1e-8
                    ).all()
                    and (centers[:, 2] >= clearance - 1e-8).all()
                    and (centers[:, 2] + clearance <= self.size_tissue[2] + 1e-8).all()
                ):
                    raise ValueError("Liver table must fit the tissue block ahead of the RCM")
                randomization = randomization.spec
            self._validate_randomization(scenario, randomization)
            self.surface_rcm = self.surface_rcm.expand(num_envs, -1).clone()
        w = spec.workspace
        self.box = tensor([w.x_range_m, w.y_range_m, w.z_range_m])
        self.motion = RespiratoryMotion(self.motion_spec, num_envs, device, self.generator)
        # Imaging measures entry and target points; their difference estimates path direction.
        self.observer = DelayedNoisyObserver(
            self.motion_spec, num_envs, 6, device, self.generator, spec.control.dt
        )
        self.history = HistoryBuffer(num_envs, *self.observation_shape, device)
        for name in ("tip_rcm", "prev_action", "entry_tissue", "center_tissue", "direction_tissue"):
            setattr(self, name, torch.zeros(num_envs, 3, device=device))
        for name in (
            "time_s",
            "phase_time_s",
            "align_time_s",
            "progress",
            "depth_m",
            "radius_m",
            "damage_m",
            "retract_damage_m",
            "entry_error_m",
            "hold_error_m",
            "hold_steps",
            "clamp_steps",
        ):
            setattr(self, name, torch.zeros(num_envs, device=device))
        self._observed_delta_rcm = torch.zeros_like(self.tip_rcm)
        self._observed_progress = torch.zeros_like(self.progress)
        self._previous_displacement_rcm = torch.zeros_like(self.tip_rcm)
        self._previous_inside = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._jitter_m = torch.zeros_like(self.progress)
        self._jitter_pairs = torch.zeros_like(self.progress)
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.lesion_id = self.phase.clone()
        self.success = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.crossed = ~self.success
        self._step_generator: torch.Generator | None = None
        self.waypoint_measured_rcm = torch.zeros_like(self.tip_rcm)
        self.reset()

    @staticmethod
    def _validate_randomization(scenario: Scenario, spec: RandomizationSpec) -> None:
        diameter_lo, diameter_hi = spec.lesion_diameter_m
        depth_lo, depth_hi = spec.lesion_depth_m
        clearance = spec.lesion_margin_m + diameter_hi / 2
        lx, ly, lz = scenario.tissue_size_m
        if not (
            spec.start_radius_m > 0
            and spec.tissue_offset_xy_m >= 0
            and spec.lesion_margin_m >= 0
            and 0 < diameter_lo <= diameter_hi
            and max(depth_lo, clearance) <= min(depth_hi, lz - clearance)
            and 2 * clearance <= min(lx, ly)
            and scenario.surface_center_rcm[2] > 0
        ):
            raise ValueError("Randomization ranges must fit the tissue block ahead of the RCM")

    def _sample_block(
        self, ids: torch.Tensor, spec: RandomizationSpec
    ) -> tuple[torch.Tensor, torch.Tensor]:
        draws = torch.rand((len(ids), 6), device=self.device, generator=self.generator)
        self.surface_rcm[ids, :2] = (
            self._nominal_surface_rcm[:2] + (2 * draws[:, :2] - 1) * spec.tissue_offset_xy_m
        )
        diameter_lo, diameter_hi = spec.lesion_diameter_m
        radius_m = (diameter_lo + (diameter_hi - diameter_lo) * draws[:, 2]) / 2
        clearance_m = radius_m + spec.lesion_margin_m
        half_width_m = self.size_tissue[:2] / 2 - clearance_m[:, None]
        depth_lo, depth_hi = spec.lesion_depth_m
        z_min = clearance_m.clamp_min(depth_lo)
        z_max = (self.size_tissue[2] - clearance_m).clamp_max(depth_hi)
        center_tissue = torch.cat(
            (
                (2 * draws[:, 3:5] - 1) * half_width_m,
                (z_min + (z_max - z_min) * draws[:, 5])[:, None],
            ),
            dim=1,
        )
        return center_tissue, radius_m

    def _randomize_geometry(
        self, ids: torch.Tensor, spec: RandomizationSpec | LiverTable
    ) -> torch.Tensor:
        if isinstance(spec, LiverTable):
            rows = torch.randint(
                len(spec.radius_m), (len(ids),), device=self.device, generator=self.generator
            )
            self.entry_offset_rcm_m[ids] = spec.entry_offset_m[rows]
            self.surface_rcm[ids] = self._nominal_surface_rcm + self.entry_offset_rcm_m[ids]
            center_tissue, radius_m = spec.center_tissue[rows], spec.radius_m[rows]
            spec = spec.spec
        else:
            center_tissue, radius_m = self._sample_block(ids, spec)
        entry, direction, depth = path_geometry(
            self.surface_rcm[ids], center_tissue, lambda points: points.norm(dim=-1)
        )
        self.lesion_id[ids] = 0
        self.center_tissue[ids], self.radius_m[ids] = center_tissue, radius_m
        self.entry_tissue[ids], self.direction_tissue[ids], self.depth_m[ids] = (
            entry,
            direction,
            depth,
        )
        unit_rcm = torch.nn.functional.normalize(
            torch.randn((len(ids), 3), device=self.device, generator=self.generator), dim=1
        )
        unit_rcm[:, 2] = -unit_rcm[:, 2].abs()
        radii = torch.rand((len(ids), 1), device=self.device, generator=self.generator)
        return unit_rcm * (spec.start_radius_m * radii.pow(1 / 3))

    def enable_trajectory_recording(self) -> None:
        """Isolate fixed-size control-step imaging draws from all reset draws."""
        self._step_generator = torch.Generator(device=self.device)
        self._step_generator.set_state(self.generator.get_state())

    def _geometry(self):
        origin_rcm = self.surface_rcm + self.motion.offset(self.time_s)
        waypoint_rcm = (
            origin_rcm
            + self.entry_tissue
            + (self.direction_tissue * (self.progress * self.depth_m)[:, None])
        )
        return origin_rcm, waypoint_rcm

    def state_info(self) -> dict[str, torch.Tensor]:
        """Snapshot current state, including reset slots; positions are meters in rcm.

        Imaging perturbs the waypoint; the observation uses the tip directly.
        inside_tissue tests the tip against the tissue-frame block bounds.
        """
        origin_rcm, waypoint_rcm = self._geometry()
        tip_tissue = self.tip_rcm - origin_rcm
        return dict(
            phase=self.phase.clone(),
            tip_rcm=self.tip_rcm.clone(),
            tissue_origin_rcm=origin_rcm,
            tip_measured_rcm=self.tip_rcm.clone(),
            waypoint_measured_rcm=self.waypoint_measured_rcm.clone(),
            waypoint_true_rcm=waypoint_rcm,
            inside_tissue=(
                (tip_tissue[:, :2].abs() <= self.size_tissue[:2] / 2).all(1)
                & (tip_tissue[:, 2] >= 0)
                & (tip_tissue[:, 2] <= self.size_tissue[2])
            ),
        )

    def privileged_state(self) -> torch.Tensor:
        """Return [N, 14] aligned with the newest history sample, in dimensionless units.

        Layout: true waypoint minus tip in rcm / position scale (m), true tissue
        translation velocity in rcm / velocity scale (m/s), true unit path
        direction in rcm, current ALIGN/INSERT/HOLD/RETRACT one-hot, and raw
        progress at the history sample. The current phase governs the next action
        and may advance after sampling. Velocity uses a backward control-step
        difference, or a forward one at time zero.
        """
        control = ControlSpec()
        dt = self.spec.control.dt
        start = (self.time_s - dt).clamp_min(0)
        end = torch.where(self.time_s > 0, self.time_s, min(dt, self.motion_spec.horizon_s))
        velocity_rcm = (self.motion.offset(end) - self.motion.offset(start)) / (end - start)[
            :, None
        ]
        return torch.cat(
            (
                self._observed_delta_rcm / control.pos_scale_m,
                velocity_rcm / control.vel_scale_mps,
                self.direction_tissue,  # Tissue and rcm axes coincide.
                torch.nn.functional.one_hot(self.phase, num_classes=self.RETRACT + 1),
                self._observed_progress[:, None],
            ),
            dim=1,
        )

    def trajectory_state(self) -> dict[str, torch.Tensor]:
        """Return time (s), accumulated distances (m), and normalized action."""
        return dict(
            time_s=self.time_s.clone(),
            damage_m=self.damage_m.clone(),
            retract_damage_m=self.retract_damage_m.clone(),
            action_norm=self.prev_action.clone(),
        )

    def _observe(self, waypoint_rcm, velocity_rcm, *, step_generator=None):
        # A second point one full planned depth away avoids a degenerate ALIGN direction.
        points = torch.cat(
            (waypoint_rcm, waypoint_rcm + self.direction_tissue * self.depth_m[:, None]), 1
        )
        if step_generator is None:
            observed = self.observer.observe(points, self.time_s)
        else:
            observed = self.observer.observe(points, self.time_s, step_generator=step_generator)
        direction = torch.nn.functional.normalize(observed[:, 3:] - observed[:, :3], dim=1)
        obs = build_step_obs(
            observed[:, :3], self.tip_rcm, direction, velocity_rcm, self.prev_action, self.progress
        )
        return obs, observed[:, :3]

    def reset(
        self,
        env_ids: torch.Tensor | list[int] | None = None,
        *,
        lesion_id: int | list[int] | torch.Tensor | None = None,
        initial_tip_rcm: torch.Tensor | None = None,
        continue_motion: bool = False,
    ) -> torch.Tensor:
        """Reset selected slots; broadcast a lesion ID or supply one per slot.

        Initial tips are meters in rcm, [3] or [selected N, 3]. Continuing motion
        keeps the current respiratory realization and clock for a manual handover.
        """
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        if self.randomization is None:
            choices = torch.randint(
                len(self.lesion_table), (len(ids),), device=self.device, generator=self.generator
            )
            if lesion_id is not None:
                requested = torch.broadcast_to(
                    torch.as_tensor(lesion_id, device=self.device), ids.shape
                )
                matches = requested[:, None] == self.lesion_table
                if not matches.any(dim=1).all():
                    raise ValueError("lesion_id must select existing enabled lesions")
                choices = matches.long().argmax(dim=1)
        elif lesion_id is not None and not (torch.as_tensor(lesion_id) == 0).all():
            raise ValueError("Randomized lesions use lesion_id 0")
        if initial_tip_rcm is not None:
            initial_tip_rcm = torch.broadcast_to(
                torch.as_tensor(initial_tip_rcm, device=self.device, dtype=self.tip_rcm.dtype),
                (len(ids), 3),
            )
            if not initial_tip_rcm.isfinite().all():
                raise ValueError("initial_tip_rcm must be finite")
        if not continue_motion:
            self.motion.reset(ids)
            self.time_s[ids] = 0
        for name in (
            "phase_time_s",
            "align_time_s",
            "progress",
            "damage_m",
            "retract_damage_m",
            "entry_error_m",
            "hold_error_m",
            "hold_steps",
            "clamp_steps",
        ):
            getattr(self, name)[ids] = 0
        self.phase[ids] = self.ALIGN
        self.success[ids], self.crossed[ids] = True, False
        self.prev_action[ids] = 0
        self._previous_inside[ids] = False
        self._jitter_m[ids] = 0
        self._jitter_pairs[ids] = 0
        if self.randomization is None:
            for name, table in (
                ("lesion_id", "lesion_table"),
                ("entry_tissue", "entry_table"),
                ("center_tissue", "center_table"),
                ("direction_tissue", "direction_table"),
                ("depth_m", "depth_table"),
                ("radius_m", "radius_table"),
            ):
                getattr(self, name)[ids] = getattr(self, table)[choices]
            _, waypoint = self._geometry()
            low, high = self.spec.phase.start_distance_m
            distance = low + (high - low) * torch.rand(
                len(ids), device=self.device, generator=self.generator
            )
            self.tip_rcm[ids] = waypoint[ids] - distance[:, None] * self.direction_tissue[ids]
        else:
            delta_rcm = self._randomize_geometry(ids, self.randomization)
            _, waypoint = self._geometry()
            self.tip_rcm[ids] = waypoint[ids] + delta_rcm
            # Keep the tip strictly outside even if addition rounds onto the surface.
            surface_z = waypoint[ids, 2]
            self.tip_rcm[ids, 2] = self.tip_rcm[ids, 2].minimum(
                torch.nextafter(surface_z, torch.full_like(surface_z, -torch.inf))
            )
        if initial_tip_rcm is not None:
            self.tip_rcm[ids] = initial_tip_rcm
        points = torch.cat((waypoint, waypoint + self.direction_tissue * self.depth_m[:, None]), 1)
        self.observer.reset(ids, points[ids])
        # Sample reset imaging through the shared observer without advancing the
        # delay ring for ongoing episodes during a partial auto-reset. Their
        # unchanged timestamps prevent duplicate low-rate frames.
        cursor = self.observer.cursor
        saved = self.observer.buffer[cursor].clone()
        fill, observed = self._observe(waypoint, torch.zeros_like(self.tip_rcm))
        self.waypoint_measured_rcm[ids] = observed[ids]
        self.observer.buffer[cursor] = saved
        self.observer.cursor = cursor
        self.history.reset(ids, fill[ids])
        self._observed_delta_rcm[ids] = waypoint[ids] - self.tip_rcm[ids]
        self._observed_progress[ids] = self.progress[ids]
        return self.history.get().clone()

    def _move_tip(self, action: torch.Tensor) -> torch.Tensor:
        """Return workspace-bounded tip position in rcm (m) for normalized actions."""
        proposed = self.tip_rcm + action * self.spec.control.step_limit_m
        bounded = proposed.clamp(self.box[:, 0], self.box[:, 1])
        radius = bounded.norm(dim=1, keepdim=True)
        bounded = bounded * (
            radius.clamp(*self.spec.workspace.insertion_range_m)
            / radius.clamp_min(torch.finfo(radius.dtype).eps)
        )
        return bounded

    def _is_clamped(self, proposed: torch.Tensor, bounded: torch.Tensor) -> torch.Tensor:
        return (bounded != proposed).any(1)

    def episode_metrics(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return episode metrics in millimeters and seconds for selected slots.

        Jitter averages changes in applied rcm displacement for consecutive steps
        whose end tips both lie inside tissue. It is NaN without an eligible pair.
        """
        return dict(
            env_ids=ids,
            lesion_id=self.lesion_id[ids].clone(),
            target_error_mm=torch.where(
                self.hold_steps[ids] > 0,
                self.hold_error_m[ids] / self.hold_steps[ids].clamp_min(1) * 1000,
                float("nan"),
            ),
            success=(self.success & (self.hold_steps > 0))[ids],
            entry_error_mm=torch.where(
                self.crossed[ids], self.entry_error_m[ids] * 1000, float("nan")
            ),
            damage_mm=self.damage_m[ids] * 1000,
            retract_damage_mm=self.retract_damage_m[ids] * 1000,
            jitter_mm=torch.where(
                self._jitter_pairs[ids] > 0,
                self._jitter_m[ids] / self._jitter_pairs[ids].clamp_min(1) * 1000,
                float("nan"),
            ),
            time_s=self.time_s[ids].clone(),
        )

    def step(self, action: torch.Tensor, insert_gate: torch.Tensor | None = None) -> tuple:
        """Apply normalized displacements; return auto-reset observations and terminal metrics."""
        c, p = self.spec.control, self.spec.phase
        origin_prev, _ = self._geometry()
        previous = self.tip_rcm.clone()
        action = action.to(self.device).clamp(-1, 1)
        action = action / action.norm(dim=1, keepdim=True).clamp_min(1)
        proposed = previous + action * c.step_limit_m
        bounded = self._move_tip(action)
        clamped = self._is_clamped(proposed, bounded)
        self.clamp_steps = torch.where(clamped, self.clamp_steps + 1, 0)
        self.tip_rcm = bounded
        self.time_s = (self.time_s + c.dt).clamp_max(self.motion_spec.horizon_s - c.dt)
        self.phase_time_s += c.dt
        origin, waypoint = self._geometry()
        tip_tissue, prev_tissue = bounded - origin, previous - origin_prev
        info = self.state_info()
        inside = info["inside_tissue"]
        displacement_rcm = bounded - previous
        inside_pair = inside & self._previous_inside
        self._jitter_m += (displacement_rcm - self._previous_displacement_rcm).norm(
            dim=1
        ) * inside_pair
        self._jitter_pairs += inside_pair
        self._previous_displacement_rcm, self._previous_inside = displacement_rcm, inside.clone()
        lateral = lateral_displacement(prev_tissue, tip_tissue, self.direction_tissue) * inside
        self.damage_m += lateral
        retracting = self.phase == self.RETRACT
        self.retract_damage_m += lateral * retracting
        crossing = ~self.crossed & (prev_tissue[:, 2] < 0) & (tip_tissue[:, 2] >= 0)
        fraction = -prev_tissue[:, 2] / (tip_tissue[:, 2] - prev_tissue[:, 2]).clamp_min(
            torch.finfo(action.dtype).eps
        )
        crossing_tissue = prev_tissue + fraction[:, None] * (tip_tissue - prev_tissue)
        self.entry_error_m = torch.where(
            crossing, (crossing_tissue - self.entry_tissue).norm(dim=1), self.entry_error_m
        )
        self.crossed |= crossing
        hold = self.phase == self.HOLD
        error = (tip_tissue - self.center_tissue).norm(dim=1)
        in_lesion = error <= self.radius_m
        self.hold_error_m += error * hold
        self.hold_steps += hold
        self.success &= ~hold | in_lesion
        reward = compute_reward(
            self.spec.reward, waypoint, bounded, lateral, action, self.prev_action, hold & in_lesion
        )
        self.prev_action = action
        # The phase script advances after sampling; pair the critic with this sample.
        self._observed_delta_rcm = waypoint - bounded
        self._observed_progress.copy_(self.progress)
        obs, observed = self._observe(
            waypoint, displacement_rcm / c.dt, step_generator=self._step_generator
        )
        self.waypoint_measured_rcm.copy_(observed)
        info["waypoint_measured_rcm"] = observed
        if self._step_generator is not None:
            info.update(self.trajectory_state())
        self.history.push(obs)
        info["waypoint_obs_rcm"] = observed
        near = (bounded - origin - self.entry_tissue).norm(dim=1) <= p.align_tol_m
        self.align_time_s = torch.where(near, self.align_time_s + c.dt, 0)
        aligned = (self.phase == self.ALIGN) & (
            (self.align_time_s >= p.align_hold_s) | (self.phase_time_s >= p.align_timeout_s)
        )
        inserting = self.phase == self.INSERT
        speed = p.insert_speed_mps if insert_gate is None else p.gated_insert_speed_mps
        gate = 1 if insert_gate is None else insert_gate.to(self.device)
        self.progress = (self.progress + inserting * gate * speed * c.dt / self.depth_m).clamp_max(
            1
        )
        inserted = inserting & (self.progress >= 1)
        terminated = self.clamp_steps >= self.spec.workspace.clamp_termination_steps
        reward = reward - self.spec.reward.termination_penalty * terminated
        timeout = self.time_s >= self.motion_spec.horizon_s - c.dt
        held = hold & (self.phase_time_s >= p.hold_s)
        clearance_progress = -p.retract_clearance_m / self.depth_m
        if self.retract:
            self.progress = torch.where(
                retracting,
                (self.progress - p.retract_speed_mps * c.dt / self.depth_m).maximum(
                    clearance_progress
                ),
                self.progress,
            )
        # Require the tip to reach the clearance waypoint, not just the script.
        clearance_rcm = origin + self.entry_tissue - p.retract_clearance_m * self.direction_tissue
        retracted = (
            retracting
            & (self.progress <= clearance_progress)
            & ((bounded - clearance_rcm).norm(dim=1) <= p.align_tol_m)
            & ~inside
        )
        truncated = (retracted if self.retract else held) | timeout
        done = terminated | truncated
        ids = done.nonzero().flatten()
        info["final_metrics"] = self.episode_metrics(ids)
        final = info["final_metrics"]
        final["success"] &= (~(timeout | terminated) | retracting)[ids]
        final["retract_complete"] = (retracted & ~terminated)[ids]
        self.phase[aligned], self.phase[inserted] = self.INSERT, self.HOLD
        withdrawing = held & self.retract
        self.phase[withdrawing] = self.RETRACT
        self.phase_time_s[aligned | inserted | withdrawing] = 0
        if ids.numel():
            self.reset(ids)
        return self.history.get().clone(), reward, terminated, truncated, info
