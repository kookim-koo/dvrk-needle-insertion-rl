"""Direct workflow with measured tool feedback and the light task's exact phase core."""

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import quat_apply, quat_from_matrix

from common.scenario import Scenario, load_scenario
from common.task_spec import MotionSpec, RandomizationSpec, TaskSpec, VideoSpec
from isaac_task.liver_visual import LiverVisual
from isaac_task.needle_task_cfg import NeedleTaskCfg
from isaac_task.psm_mapping import joint_limits, tip_to_joints, transform_points
from isaac_task.tissue_wireframe import tissue_edge_layout
from light_env.liver_table import LiverTable
from light_env.needle_env import NeedleInsertionEnv


class _MeasuredCore(NeedleInsertionEnv):
    def _is_clamped(self, proposed: torch.Tensor, bounded: torch.Tensor) -> torch.Tensor:
        # Servo tracking error alone is not a workspace violation.
        outside = ((bounded < self.box[:, 0]) | (bounded > self.box[:, 1])).any(1)
        radius = bounded.norm(dim=1)
        low, high = self.spec.workspace.insertion_range_m
        return outside | (radius < low) | (radius > high) | self.joint_clamped

    def _move_tip(self, action: torch.Tensor) -> torch.Tensor:
        return self.measured_tip_rcm


class NeedleTask(DirectRLEnv):
    """Position targets drive the PSM; metrics use the fixed tool-frame needle tip."""

    cfg: NeedleTaskCfg

    def __init__(self, cfg: NeedleTaskCfg, render_mode: str | None = None, **kwargs) -> None:
        from isaaclab.sim import CuboidCfg, PreviewSurfaceCfg, SphereCfg

        super().__init__(cfg, render_mode, **kwargs)
        self.psm = cfg.psm
        self.core = _MeasuredCore(
            load_scenario(cfg.scenario_path),
            TaskSpec(),
            self.num_envs,
            self.device,
            cfg.seed,
            randomization=cfg.randomization,
        )
        self.joint_ids, _ = self.robot.find_joints(cfg.joint_names, preserve_order=True)
        self.tool_ids, _ = self.robot.find_bodies(cfg.tool_body_name)
        if len(self.joint_ids) != 6 or len(self.tool_ids) != 1:
            raise ValueError("Verify converted PSM joint and tool body names")
        self.pending = None
        scenario = load_scenario(cfg.scenario_path)
        video = VideoSpec()
        self.liver = None
        if cfg.liver_mesh_path is not None:
            if cfg.liver_table is None:
                raise ValueError("The liver mesh requires a liver table")
            self.liver = LiverVisual(
                self.sim.stage, cfg.liver_mesh_path, cfg.liver_table, self.psm, self.num_envs
            )
        else:
            # TODO(T-27): verify on cloud: marker orientation under the calibrated frame.
            rotation_rcm_to_base = torch.tensor(self.psm.rcm_to_base_rotation, device=self.device)
            tissue_orientation_base = quat_from_matrix(rotation_rcm_to_base).expand(
                self.num_envs, -1
            )
            # Markers have no collision or rigid-body physics. Prototype order matches edge indices.
            lx_m, ly_m, lz_m = scenario.tissue_size_m
            width_m = video.tissue_edge_width_m
            self.tissue = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/Tissue",
                    markers={
                        axis: CuboidCfg(
                            size=size_m,
                            visual_material=PreviewSurfaceCfg(diffuse_color=video.tissue_color_rgb),
                        )
                        for axis, size_m in (
                            ("x", (lx_m, width_m, width_m)),
                            ("y", (width_m, ly_m, width_m)),
                            ("z", (width_m, width_m, lz_m)),
                        )
                    },
                )
            )
            offsets_tissue_m, self.tissue_edge_indices = tissue_edge_layout(
                self.core.size_tissue, self.num_envs
            )
            edges_per_env = offsets_tissue_m.shape[0] // self.num_envs
            self.tissue_edge_orientations_base = tissue_orientation_base.repeat_interleave(
                edges_per_env, dim=0
            )
            self.tissue_edge_offsets_base_m = quat_apply(
                self.tissue_edge_orientations_base, offsets_tissue_m
            ).reshape(self.num_envs, edges_per_env, 3)
        radii_m = (
            {"active": 1.0}  # Unit-radius prototype scaled by each active lesion's radius.
            if cfg.randomization is not None
            else {f"lesion_{x.id}": x.diameter_m / 2 for x in scenario.lesions}
        )
        self.lesions = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/Lesions"
                if cfg.randomization is None
                else "/Visuals/ActiveLesions",
                markers={
                    name: SphereCfg(
                        radius=radius_m,
                        visual_material=PreviewSurfaceCfg(
                            diffuse_color=video.lesion_color_rgb,
                            emissive_color=video.lesion_color_rgb,
                        ),
                    )
                    for name, radius_m in radii_m.items()
                },
            )
        )
        self.centers_tissue = torch.tensor(
            [x.center_tissue for x in scenario.lesions], device=self.device
        )

    def _setup_scene(self) -> None:
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["psm"] = self.robot
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clamp(-1, 1)
        self.actions /= self.actions.norm(dim=1, keepdim=True).clamp_min(1)
        desired_rcm = NeedleInsertionEnv._move_tip(self.core, self.actions)
        self.targets = tip_to_joints(desired_rcm, self.psm)
        limits = joint_limits(self.targets, self.psm)
        self.core.joint_clamped = (
            (self.targets[:, :3] < limits[:, 0]) | (self.targets[:, :3] > limits[:, 1])
        ).any(1)
        self.targets[:, :3] = self.targets[:, :3].clamp(limits[:, 0], limits[:, 1])

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(
            self.targets * self.targets.new_tensor(self.cfg.joint_signs), joint_ids=self.joint_ids
        )

    def measured_tip_rcm(self) -> torch.Tensor:
        """Return the offset tool-body tip in RCM coordinates (m)."""
        # TODO(T-12): verify on Isaac Lab 2.3: tool body pose convention and fixed offset axis.
        pose = self.robot.data.body_state_w[:, self.tool_ids[0], :7]
        offset_tool = torch.zeros_like(pose[:, :3])
        offset_tool[:, 2] = (
            self.psm.tool_tip_offset_m
            if self.cfg.needle_extension_m is None
            else self.cfg.needle_extension_m
        )
        tip_base = pose[:, :3] + quat_apply(pose[:, 3:7], offset_tool) - self.scene.env_origins
        return transform_points(tip_base, self.psm, inverse=True)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.core.measured_tip_rcm = self.measured_tip_rcm()
        # TODO(T-12): verify on Isaac Lab 2.3: DirectRLEnv calls dones before rewards/reset.
        self.pending = self.core.step(self.actions, getattr(self, "insert_gate", None))
        return self.pending[2], self.pending[3]

    def _get_rewards(self) -> torch.Tensor:
        return self.pending[1]

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self.extras["task_info"] = {} if self.pending is None else self.pending[4]
        origin_rcm, _ = self.core._geometry()
        if self.liver is not None:
            entry_offset_rcm_m = (
                self.core.entry_offset_rcm_m
                if isinstance(self.core.randomization, LiverTable)
                else torch.zeros_like(origin_rcm)
            )
            self.liver.update(origin_rcm, entry_offset_rcm_m, self.scene.env_origins)
        else:
            center_rcm = origin_rcm.clone()
            center_rcm[:, 2] += self.core.size_tissue[2] / 2
            center_world_m = transform_points(center_rcm, self.psm) + self.scene.env_origins
            self.tissue.visualize(
                (center_world_m[:, None] + self.tissue_edge_offsets_base_m).reshape(-1, 3),
                orientations=self.tissue_edge_orientations_base,
                marker_indices=self.tissue_edge_indices,
            )
        if self.core.randomization is not None:
            centers_base = transform_points(origin_rcm + self.core.center_tissue, self.psm)
            self.lesions.visualize(
                centers_base + self.scene.env_origins,
                scales=self.core.radius_m[:, None].repeat(1, 3),
                marker_indices=torch.zeros_like(self.core.lesion_id),
            )
        else:
            centers_rcm = origin_rcm[:, None] + self.centers_tissue
            self.lesions.visualize(
                (transform_points(centers_rcm, self.psm) + self.scene.env_origins[:, None]).reshape(
                    -1, 3
                ),
                marker_indices=torch.arange(len(self.centers_tissue), device=self.device).repeat(
                    self.num_envs
                ),
            )
        return {"policy": self.core.history.get().clone().flatten(1)}

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        if not hasattr(self, "core"):
            return
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        # The shared core already resets terminal slots and preserves their final metrics.
        done_ids = (
            torch.empty(0, device=self.device, dtype=torch.long)
            if self.pending is None
            else self.pending[4]["final_metrics"]["env_ids"]
        )
        fresh = ids[~torch.isin(ids, done_ids)]
        if fresh.numel():
            self.core.reset(fresh, lesion_id=self.cfg.reset_lesion_id)
        joints = tip_to_joints(self.core.tip_rcm[ids], self.psm)
        joints *= joints.new_tensor(self.cfg.joint_signs)
        self.robot.write_joint_state_to_sim(
            joints, torch.zeros_like(joints), joint_ids=self.joint_ids, env_ids=ids
        )
        self.robot.set_joint_position_target(joints, joint_ids=self.joint_ids, env_ids=ids)


class EvaluationAdapter:
    """Expose the evaluation interface for an already launched/reset Isaac task."""

    def __init__(self, task: NeedleTask) -> None:
        self.task = task

    def factory(
        self,
        scenario: Scenario,
        spec: TaskSpec,
        num_envs: int,
        device: torch.device | str,
        seed: int,
        *,
        motion_spec: MotionSpec,
        retract: bool = False,
        randomization: RandomizationSpec | LiverTable | None = None,
    ) -> "EvaluationAdapter":
        """Reset a matching live task for evaluation's requested SI scenario and seed."""
        if num_envs != self.task.num_envs or torch.device(device) != torch.device(self.task.device):
            raise ValueError("Evaluation batch size/device must match the live Isaac task")
        if scenario != load_scenario(self.task.cfg.scenario_path):
            raise ValueError("Evaluation scenario must match the live marker geometry")
        if type(randomization) is not type(self.task.cfg.randomization):
            raise ValueError("Evaluation randomization mode must match the live marker layout")
        self.task.core = _MeasuredCore(
            scenario,
            spec,
            num_envs,
            device,
            seed,
            motion_spec=motion_spec,
            retract=retract,
            randomization=randomization,
        )
        self.task.pending = None
        self.task.reset()
        return self

    def __getattr__(self, name: str):
        return getattr(self.task.core, name)

    def state_info(self) -> dict[str, torch.Tensor]:
        """Return current rcm geometry in meters, including auto-reset slots."""
        return self.task.core.state_info()

    def step(self, action: torch.Tensor, insert_gate: torch.Tensor | None = None) -> tuple:
        """Advance physics once and return light-compatible history and terminal metrics."""
        self.task.insert_gate = insert_gate
        self.task.step(action)
        _, reward, terminated, truncated, info = self.task.pending
        return self.history.get().clone(), reward, terminated, truncated, info
