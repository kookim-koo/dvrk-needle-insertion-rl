# Respiratory-motion-compensated needle insertion with the dVRK

Learning-based needle insertion for the da Vinci Research Kit (dVRK) patient side
manipulator (PSM), in simulation. A lesion sits inside liver tissue that moves with
breathing; the controller sees it only through a delayed, noisy imaging device. A human
brings the instrument to within about 2 cm of the entry point, and the controller takes over:
it aligns the needle, inserts it into the lesion, holds for 2 s and withdraws, while
compensating respiratory motion.

Classical controllers (PID with a Kalman filter, respiratory gating) are compared with PPO
policies using MLP, GRU, LSTM, TCN, CfC and Transformer encoders. Policies are trained in a
batched PyTorch environment and in NVIDIA Isaac Lab with the full PSM model, then exported
to ONNX for a ROS 2 / RViz demo driven by webcam hand tracking.

<p align="center">
  <img src="docs/media/pid_vs_tcn_us_fast.gif" width="720"
       alt="PID-Kalman and TCN policy inserting a needle under fast-ultrasound imaging"><br>
  <em>Same episode under delayed ultrasound imaging (2x speed): both reach the lesion, the
  TCN policy with about 40% less lateral tissue damage.</em>
</p>

<p align="center">
  <img src="docs/media/grid_liver_random_start.gif" width="600"
       alt="16 parallel Isaac Lab environments with a real-size liver and randomized start poses"><br>
  <em>16 of the parallel Isaac Lab environments with a real-size liver, each starting from a
  different tool pose near the entry point.</em>
</p>

## Highlights

- **Batched-first environment.** One PyTorch core (`light_env/`) with a leading environment
  dimension runs on CPU, a local GPU and inside Isaac Lab (`isaac_task/`), so the light
  environment and the Isaac task share the same reset, reward and metric code.
- **Realistic sensing.** Respiratory motion with breath-to-breath variation and cardiac
  ripple; imaging profiles from electromagnetic tracking (`em`) to fast 2D ultrasound
  (`us_fast`) and slow 3D ultrasound, each with its own noise, frame rate and latency.
- **Isaac Lab with the real PSM.** dVRK PSM URDF converted to USD, calibrated against the
  kinematic model, RTX-rendered recordings and a 16-environment grid shot.
- **Generalization tests.** Randomized start pose, tissue position and lesions; resets
  sampled from a real-size liver surface mesh (entry points on the upper surface, lesions
  fully inside the liver).
- **Deployment path.** ONNX export with equivalence checks, ROS 2 Humble nodes that run the
  policy through ONNX Runtime (no PyTorch on the robot side), RViz scene and a webcam
  hand-tracking shared controller.

## Results

Isaac Lab, full PSM model, seeds 0 to 2, 100 episodes per seed.
- *Success*: the mean distance from the needle tip to the lesion center during the 2 s hold
  is within the lesion radius (2.5 to 4 mm).
- *Strict success*: the tip stays inside the lesion at every step of the hold; a momentary
  excursion counts as a failure.
- *Damage*: the accumulated lateral displacement of the needle inside tissue.

| Imaging | Controller | Success | Strict success | Mean target error | Mean damage |
|---|---|---|---|---|---|
| em (low latency) | PID-Kalman | 100% | 95% | 0.80 mm | 93 mm |
| em | PPO + TCN | 100% | 90% | 1.09 mm | 88 mm |
| em | PPO + MLP | 92% | 56% | 2.01 mm | 78 mm |
| us_fast (delayed) | PID-Kalman | 92% | 26% | 2.06 mm | 250 mm |
| us_fast | PPO + TCN | 86% | 34% | 2.17 mm | **141 mm** |
| us_fast | PPO + MLP | 80% | 24% | 2.43 mm | 130 mm |
| us_standard (slower) | PID-Kalman | 58% | 3% | 3.06 mm | 343 mm |
| us_standard | PPO + TCN | 61% | 15% | 3.00 mm | **148 mm** |

With randomized start poses (light environment, same resets for every controller), the TCN
policy reaches 100% success under `em`. Under `us_fast` it reaches 86% success against
PID-Kalman's 90%, with about 45% less damage (115 vs 208 mm).

Takeaways:
- With low-latency imaging a classical PID with a Kalman filter is hard to beat.
- With delayed imaging, a temporal encoder (TCN) cuts tissue damage by about 45 to 55% at
  similar accuracy; a memoryless MLP is less accurate.
- Most strict-success failures are brief excursions out of the lesion during the hold, not
  missed lesions.
- Adding an explicit Kalman filter in front of the TCN did not help.
- Slow 3D ultrasound is out of reach for every controller tested (at most 13% success).

## Repository layout

| Path | Contents |
|---|---|
| `common/` | Task constants (`task_spec.py`), scenario, motion and imaging models, reward, liver mesh utilities (Python 3.10, shared with ROS) |
| `light_env/` | Batched PyTorch environment |
| `training/`, `evaluation/`, `export/` | skrl PPO/SAC training, evaluation and metrics, ONNX export |
| `baselines/` | PID, PID-Kalman and gating controllers |
| `isaac_task/`, `cloud/` | Isaac Lab task, PSM conversion and calibration, cloud training and recording scripts |
| `ros2_ws/` | ROS 2 Humble package: motion, scene and shared-controller nodes |
| `hand_tracker/` | Webcam hand tracking |
| `analysis/` | Port placement, imaging maps, liver reset table |
| `docs/` | Design (`plan.md`), progress, setup and the work orders in `docs/tasks/` |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements/train.txt   # see requirements/ for the other environments
pytest -m "not slow"
python -m training.train --config training/configs/ppo_tcn.yaml --seed 0 --device cpu \
    --out outputs/runs/ppo_tcn
python -m evaluation.evaluate --controller policy:outputs/runs/ppo_tcn/policy.pt \
    --imaging us_fast --retract --randomize --out outputs/eval/ppo_tcn.csv
```

Isaac Lab runs only on an RTX cloud host; see `cloud/session_b/README.md`. The ROS 2 demo
setup is in `docs/setup_ubuntu.md`.

## How it was built

Development followed a reviewer/implementer workflow with AI coding agents: design in
`docs/plan.md`, one work order per change in `docs/tasks/`, implementation by an agent on its
own branch, and review against the work order and CI before merge. `AGENTS.md` and
`CLAUDE.md` hold the rules every agent followed.

## License

MIT, see `LICENSE`. Third-party components (dVRK models, Isaac Sim, Isaac Lab and others)
keep their own licenses and are not redistributed here. The liver surface mesh used for
liver-shaped resets is not included; tools take its path as an argument.
