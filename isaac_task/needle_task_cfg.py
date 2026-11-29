"""Isaac Lab 2.3 DirectRLEnv configuration; launch Sim before importing."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from common.task_spec import PSMSpec, RandomizationSpec, TaskSpec
from light_env.liver_table import LiverTable


@configclass
class NeedleTaskCfg(DirectRLEnvCfg):
    """Supply a converted USD and verify joint/body names before cloud use."""

    decimation = 1
    episode_length_s = TaskSpec().motion.horizon_s
    action_space = TaskSpec().control.action_dim
    observation_space = TaskSpec().control.history_len * TaskSpec().control.obs_dim
    state_space = 0
    sim = sim_utils.SimulationCfg(dt=TaskSpec().control.dt, gravity=(0.0, 0.0, 0.0))
    scene = InteractiveSceneCfg(num_envs=32, env_spacing=1.0, replicate_physics=True)
    scenario_path = "scenarios/liver_biopsy.yaml"
    # Isaac Lab defaults to None; every random process needs an explicit seed (AGENTS.md).
    seed = 0
    # TODO(T-12): verify on Isaac Lab 2.3: converted USD joint/body names and actuator gains.
    joint_names = [
        "outer_yaw",
        "outer_pitch",
        "insertion",
        "outer_roll",
        "wrist_pitch",
        "wrist_yaw",
    ]
    tool_body_name = "tool"
    psm: PSMSpec = PSMSpec()
    joint_signs: tuple[int, ...] = (1, 1, 1, 1, 1, 1)
    needle_extension_m: float | None = None
    randomization: RandomizationSpec | LiverTable | None = None
    liver_table: LiverTable | None = None
    liver_mesh_path: str | None = None
    reset_lesion_id: int | None = None
    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/PSM",
        spawn=sim_utils.UsdFileCfg(usd_path="", activate_contact_sensors=False),
        actuators={
            "joints": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=PSMSpec().drive_stiffness,
                damping=PSMSpec().drive_damping,
            )
        },
    )
