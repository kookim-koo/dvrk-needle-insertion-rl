# Cloud-only PSM task

Use an RTX cloud host with Isaac Sim **5.1** and Isaac Lab **2.3** installed
following their release installation instructions. Install this repository's pinned
training dependencies in that environment. Never install or launch Isaac on the Mac
or import `needle_task*` in CPU tests. `isaac_task` itself and `psm_mapping` are safe.

Obtain the PSM URDF and meshes from `dvrk_model` on the Ubuntu machine. Transfer
through an approved asset channel; do not commit generated USD or meshes here.
In Isaac Sim's URDF importer, resolve mesh paths, fix the base, disable self
collisions and gravity, retain the articulation and position drives, and export USD.
Inspect joint order, axes, units and zero configuration before using it. Set
`cfg.robot.spawn.usd_path` to the absolute USD path. Set `cfg.joint_names` and
`cfg.tool_body_name` from the converted asset. Verify every PSMSpec calibration
against the actual model: rcm -> base transform, yaw/pitch signs, insertion zero,
limits and tool-tip offset along local tool +z. Wrists are held at zero.

Launch via `isaaclab.app.AppLauncher` **before** importing `NeedleTask` and
`NeedleTaskCfg`. Instantiate `cfg = NeedleTaskCfg()`, set `cfg.seed`, USD path and
`cfg.scene.num_envs`, then `task = NeedleTask(cfg)` and `task.reset()`.
For training, `task.step(action)` returns the DirectRLEnv tuple and a flattened
`policy` observation; reshape to `[N,25,13]` for existing encoders. Actions remain
normalized tip displacements. Wrap with Isaac Lab's skrl direct-env wrapper for
PPO/SAC; validate wrapper compatibility on 2.3 before the smoke run.

For the shared evaluator, after launch/reset:

```python
from evaluation.evaluate import evaluate
from isaac_task.needle_task import EvaluationAdapter

adapter = EvaluationAdapter(task)
results = evaluate(
    "oracle",
    scenario,
    task.core.spec,
    num_envs=task.num_envs,
    device=task.device,
    env_factory=adapter.factory,
)
```

The adapter factory applies the requested seed, motion condition and retract setting,
and rejects mismatched batch size, device or scenario. Close the task and simulation
application after each run.

Shared light logic handles phases, noisy history, reward, auto-reset and metrics.
Only the movement hook differs: actual tool-body pose plus fixed needle offset
feeds metrics; desired tip positions are workspace bounded and converted to
joint-limit-clamped position targets. Tissue and all lesion markers have no
contact physics. Position-drive tracking errors therefore affect success.

Use one visible environment first. Inspect RCM pivot, zero wrists, marker motion,
entry/lesion alignment, target tracking and reset behavior. Then run oracle
metrics and a **180-second** PPO smoke run with multiple environments; report
transitions/second, environment count, GPU, software versions and oracle success.
Cloud execution and API/calibration verification remain human acceptance steps.
