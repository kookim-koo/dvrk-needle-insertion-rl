# Design plan

Source of truth for the design. Work orders in `docs/tasks/` refine sections of this file.
Numbers marked *(tune)* are starting values to be adjusted by experiment; numbers marked
*(verify)* must be checked against dVRK on the Ubuntu machine before they are relied on.

## 1. Goal and research question

Straight-needle insertion into a lesion inside tissue that moves with breathing, using the
dVRK patient side manipulator (PSM) in kinematic simulation. The organ is not visible. On a
webcam view the system shows guide regions where an incision is feasible; the human draws
the incision line there with a finger, then guides the needle toward the entry point with
hand tracking. Near the entry point a hand gesture hands over to an automatic controller
that, using only the imaging device (section 4), aligns, inserts, holds and withdraws the
needle while compensating breathing motion (procedure in section 5a, decided 2026-11-20).

Questions:
1. Does assisted tracking beat the unassisted hand and respiratory gating on target error
   and tissue damage?
2. Among learned controllers, do memory-based encoders (LSTM, GRU, Transformer) beat an
   MLP when the target velocity is not observed and observations are noisy and delayed?
3. Do controller rankings in the lightweight point-model environment carry over to the
   full PSM model in Isaac Lab?
4. Does a learned policy that also decides when to advance the needle (section 9a, E1)
   reduce tissue damage compared with fixed-speed tracking and respiratory gating, and at
   what cost in time?
5. Does placing the RCM (port) so that the needle path is aligned with the dominant
   breathing direction reduce tissue damage for the same controller (section 9a, E2)?
6. How good must imaging be (noise and latency) for each controller to reach a given
   success rate (section 9a, E3)?
7. Does training with privileged information (a critic that sees the true state, or an
   auxiliary loss that predicts it) make the policy react less to imaging noise and cut
   damage without losing success (section 9a, E4)?

Clinical anchor: liver tumor respiratory motion is largest superior-inferior, around
10 mm on average, with breathing periods of roughly 3 to 6 seconds. References:
- Liver tumor motion during stereotactic radiotherapy (mean 9.9 mm superior-inferior):
  https://journals.viamedica.pl/rpor/article/download/73708/53797
- Liver and lung tumor amplitudes and breathing periods (Radiation Oncology 2023, Table 1):
  https://doi.org/10.1186/s13014-023-02341-1
- Respiratory waveform model `cos^(2n)`: Lujan et al., Medical Physics 1999.

## 2. Kinematic model and remote center of motion

The PSM shaft always passes through the remote center of motion (RCM). The needle is
modeled as a straight extension of the shaft, so the needle tip position `tip_rcm`
determines the needle direction `tip_rcm / |tip_rcm|`. Consequences:

- The action is the tip displacement only (3 values).
- The first three PSM joints (outer yaw, outer pitch, insertion) follow from the spherical
  coordinates of `tip_rcm`; wrist joints are held at zero. This replaces inverse
  kinematics in both the light environment and Isaac Lab.
- Once inserted, the needle pivots about the RCM; lateral tissue motion cannot be followed
  perfectly. Minimizing that mismatch is the core control problem.

Joint limits and the exact mapping from `rcm` to the dVRK PSM base frame: *(verify)*.

## 3. Scene (scenario file `scenarios/liver_biopsy.yaml`)

- Tissue block 0.060 x 0.060 x 0.040 m. Top surface center at `[0, 0, 0.110]` in `rcm`
  at end of exhale *(verify reachability)*. Tissue frame axes parallel to `rcm`.
- Four lesions (spheres), positions in `tissue` frame:

| id | position (m) | diameter (m) | note |
|---|---|---|---|
| 1 | (-0.010, 0.008, 0.015) | 0.008 | shallow, large |
| 2 | (0.008, -0.006, 0.025) | 0.006 | medium |
| 3 | (0.022, 0.015, 0.030) | 0.006 | near edge, oblique path |
| 4 | (-0.004, -0.018, 0.035) | 0.005 | deep, small |

- Planned path per lesion: the line from the RCM to the lesion center at end of exhale.
  The entry point is its intersection with the tissue top surface. Planned paths are fixed
  in the `tissue` frame and move with the tissue.

## 4. Motion model (tissue frame relative to `rcm`, rigid translation)

Version 1 is translation only; small tilts are a stretch goal.

| quantity | training range | held-out test |
|---|---|---|
| main axis (x, superior-inferior analog), peak to peak | 5 to 20 mm | 25 mm |
| secondary axis (z, anterior-posterior analog) | 20 to 40 % of main | |
| tertiary axis (y, left-right analog) | 10 to 25 % of main | |
| breathing period | 3 to 6 s | 2.5 s |
| breath-to-breath variation of amplitude and period | +-15 to 25 % | irregular pattern |
| waveform | `cos^(2n)` respiratory model, `n` in {1, 2, 3} | |
| cardiac component | 0.5 to 1.0 mm amplitude, 1.0 to 1.3 Hz | |
| cough event | none | sudden 10 mm step |

Observation model (simulated imaging). The organ and lesion are inside the body and not
visible to a camera; their positions come only from ultrasound imaging (reference modality,
decided 2026-11-14). Three imaging profiles (T-20):

| profile | noise std per axis | delay | frame rate | use |
|---|---|---|---|---|
| `optimistic` | 0.3 to 1.0 mm | 1 to 3 steps (40 to 120 ms) | 25 Hz | train and evaluate; good 2D tracking |
| `realistic` | 0.5 to 1.5 mm | 2 to 5 steps (80 to 200 ms) | 10 to 25 Hz | train and evaluate; primary result |
| `degraded` | 2.5 mm | 10 steps (400 ms) | 6 Hz | evaluation only |

Device-based profiles (added 2026-11-27, T-36), used for the main comparison from batch 13
on; the three profiles above stay for comparison with earlier results:

| profile | noise std per axis | delay | frame rate | device and source |
|---|---|---|---|---|
| `em` | 0.2 to 0.45 mm | 0 to 40 ms | 25 Hz | EM tracking (NDI Aurora, 0.3 to 0.7 mm, 40 to 68 Hz) |
| `us_fast` | 0.7 to 1.1 mm | 120 to 160 ms | 15 to 25 Hz | fast 2D liver ultrasound tracker (41 ms, 1.4 mm; Luca et al. 2018) plus system latency |
| `us_standard` | 0.4 to 0.7 mm | 240 to 400 ms | 10 to 20 Hz | accurate tracker (228 ms, 0.9 mm; Luca et al. 2018) plus system latency |
| `us_3d` | 1.6 to 2.9 mm | 320 to 480 ms | 4 to 8 Hz | 3D ultrasound tracking (2.6 to 4.6 mm; CLUST 2014); evaluation only |

Sources: Luca et al., Medical Physics 2018 (MICCAI 2015 liver ultrasound tracking challenge),
https://pulselab.jhu.edu/wp-content/uploads/2018/09/Luca_et_al-2018-Medical_Physics.pdf;
NDI Aurora, https://ndigital.com/em-optical-brochure.

Between frames the last measurement is held. The controller never sees the true target or
the target velocity. Basis *(verify)*: liver ultrasound tracking benchmarks report mean
errors of 1.4 to 2.1 mm (2D) and 2.6 to 4.6 mm (3D) and sequences at 6 to 25 Hz (CLUST 2014,
https://pmc.ncbi.nlm.nih.gov/articles/PMC5454593/); per-frame tracking run times are 2 to
100 ms, and total tracking-system latencies of 100 to 400 ms are commonly reported. A
per-axis std s gives a mean 3D error of about 1.6 s. Fusing a camera (surface) signal with
imaging is a stretch goal.

## 5. Task phases (per lesion)

1. APPROACH (human): hand tracking moves the tip toward the entry point.
2. ALIGN: starts when the human gives the start gesture within 20 mm of the entry point
   (section 5a); control switches to the automatic controller at once (no blending,
   decided 2026-11-20). Waypoint = entry point.
3. INSERT: after the tip stays within 1.5 mm of the entry point for 0.5 s (or 3 s elapsed),
   the waypoint advances along the planned path at 3 mm/s *(tune)* to the lesion center.
4. HOLD: waypoint = lesion center for 2 s. Success if the tip stays inside the lesion
   sphere for the whole hold.
5. RETRACT: waypoint returns along the path to 5 mm above the entry point.

During APPROACH, releasing the clutch (pinch) or a sudden hand motion (over 10 mm in one
frame) stops the tip. During ALIGN to RETRACT the abort gesture stops the automatic
controller; if the tip is below the tissue surface it then retracts along the path, never
sideways. The automatic controller only tracks a moving waypoint; phase logic and insertion
speed are scripted, except for the learned insertion gate of section 9a (E1).

## 5a. Procedure with the webcam (decided 2026-11-20)

Before CONFIRM the organ and lesions are not shown; their imaging estimates define where
an incision is feasible (guide circles). After the incision is accepted, RViz shows the
true liver and lesions (semi-transparent) and the imaging-estimated liver and lesions
(another color) together, so the gap between them shows the imaging delay (decided
2026-11-28). The liver is a real-size visual mesh (about 200 mm, supplied by the human at
run time, never committed); the physics stays the 60 x 60 x 40 mm tissue block, placed as
the procedure region with its top at the liver surface above the block center. The policy
runs live through ONNX Runtime; there is no replay.

| state | human | system |
|---|---|---|
| GUIDE | looks at the webcam view | overlays the tissue top surface on a fixed rectangle of the image and a guide circle (radius *(tune)*, 5 mm) around each planned entry point, estimated from imaging; overlays move with breathing |
| DRAW | pinch (thumb and index tip together) and move to draw; release to lift the pen | maps image points to the tissue top surface (`tissue` frame, fixed rectangle, no camera calibration), drops jumps, smooths and resamples the stroke |
| CONFIRM | open palm held 1 s confirms; fist held 1 s clears | selects the lesion whose guide circle the line crosses; accepted if exactly one circle is crossed and the planned entry is within 3 mm *(tune)* of the line, otherwise asks to redraw |
| APPROACH | pinch is the clutch; hand motion moves the tip (relative, scaled) | safety filter |
| ARMED | tip within 20 mm of the entry point | shows the start prompt |
| AUTO | thumbs-up held 1 s starts; the hand may then leave the view | ALIGN, INSERT, HOLD, RETRACT with the automatic controller (section 5) |
| DONE | | logs the procedure metrics (section 8) |

Abort: fist held 0.5 s during AUTO (section 5 rule). Losing the hand during AUTO does not
abort. Because of the RCM, the entry point for a lesion is fixed by geometry: the drawn line
selects the lesion and confirms consent; it does not move the entry point. Gestures are
classified from MediaPipe hand landmarks; hold times prevent accidental triggers. All
numbers live in `common/task_spec.py`.

## 6. Control interface (shared by all automatic controllers)

- Control rate 25 Hz (dt = 0.04 s).
- Action: tip displacement in `rcm`, norm clipped to 2 mm per step (50 mm/s).
- Observation per step, 13 values: observed waypoint minus tip (3), observed path direction
  unit vector (3), tip velocity (3), previous action normalized by the limit (3),
  insertion progress in [0, 1] (1).
- Policy input: the last 25 steps (1 s), shape `[N, 25, 13]`.
- Safety filter after every controller: step limit, workspace box, joint limits.

## 7. Reward (training only) *(tune)*

`r = -1.0 * |waypoint_true - tip| / 0.01 - 0.5 * lateral_inside / 0.001
     - 0.01 * |a|^2 - 0.05 * |a - a_prev|^2 + 1.0 * [HOLD and inside lesion]`

`lateral_inside`: tip displacement this step perpendicular to the planned path, measured in
the `tissue` frame, counted only while the tip is below the tissue surface. `a` is the
action normalized by its limit.

Episode: starts in ALIGN with the tip 5 to 20 mm from the entry point; about 15 s
(ALIGN up to 3 s, INSERT about 10 s, HOLD 2 s). Terminates early if the tip leaves the
workspace box; that step also receives `- termination_penalty` (`RewardSpec`, *(tune)*),
large enough that leaving the workspace is never cheaper than finishing the episode
(added 2026-11-17, T-21: with penalties only, SAC learned to exit early).

## 8. Metrics (all in the `tissue` frame)

| metric | definition |
|---|---|
| target error (mm) | mean distance from tip to lesion center during HOLD |
| success | tip inside the lesion sphere for the whole HOLD |
| entry error (mm) | distance between where the tip crossed the surface and the planned entry point |
| tissue damage proxy (mm) | sum of `lateral_inside` over the episode |
| time (s), interventions | from ALIGN start to HOLD end (to RETRACT end when evaluation runs RETRACT, T-18); number of human takeovers |
| procedure (demos, section 5a) | drawing time (s); distance from the drawn line to the planned entry (mm); redraws; handover time from ARMED to AUTO (s); unintended gesture triggers and aborts |

One evaluation tool (`evaluation/evaluate.py`) computes these for every controller.

## 9. Controllers compared

1. Hand only (no assistance).
2. Respiratory gating: wait for the slowest phase (end of exhale), then insert quickly.
3. PID on the observed waypoint error.
4. PID plus a constant-velocity Kalman filter that predicts the waypoint `delay + 1` steps
   ahead (feedforward).
5. Learned policies: {PPO, SAC} x {MLP, LSTM, GRU, Transformer}, each encoder mapping
   `[25, 13]` to 128 features with about 100k parameters; 3 seeds each.
6. Learned policy with an insertion gate (section 9a, E1): PPO+GRU, the best combination of
   the Mac session A pilot (decided 2026-11-23).
7. Batch 13 comparison (decided 2026-11-27): PPO with MLP, GRU, Transformer, TCN and CfC
   encoders, each with and without a Kalman-filter input (the filter estimate is appended
   to the policy input), trained on `em`, `us_fast` and `us_standard`, evaluated on all four
   device profiles. LSTM keeps its earlier results only. After the Mac results the human
   picks one temporal encoder as the representative; all results are reported.
8. Isaac comparison (sessions C and D): PID-Kalman, MLP, the representative temporal
   encoder, and the same encoder with Kalman input; each replayed with the same seed and
   recorded as a side-by-side video, plus 100-episode Isaac evaluations.

## 9a. Extensions (decided 2026-11-26)

Three experiments that use the structure of this task (RCM pivot, breathing, imaging). They
run in the light environment on the Mac first; the Isaac main experiment (sessions C and D)
repeats the ones that matter. Numbers marked *(tune)* live in `common/task_spec.py` or
scenario YAML files.

**E1. Learned insertion gate (when to advance).** Respiratory gating waits for a quiet
phase and then inserts; tracking follows the motion at a fixed insertion speed. E1 lets one
policy do both. The action gets a fourth value mapped to a gate in [0, 1]; during INSERT
the waypoint advances at `gate x maximum insertion speed` *(tune)* (the existing
`insert_gate` input of the light environment). ALIGN, HOLD and RETRACT are unchanged and the
observation is unchanged (insertion progress is already observed). Because a policy could
stop forever, the gated variant gets a small per-step time cost *(tune)*; the horizon
limit stays. Compare with fixed-speed PPO+GRU, gating and PID-Kalman on success, damage and
time, both imaging profiles.

**E2. RCM (port) placement aligned with breathing.** With the RCM fixed, the path to a
lesion is the line from the RCM to the lesion, so the entry point is set by geometry;
choosing the entry point means choosing the port (RCM) position before the procedure.
Tissue motion along the needle axis does not cut tissue; only the component perpendicular
to the path does (`lateral_inside`). For candidate RCM positions *(tune)*, expressed as
lateral offsets of the tissue relative to the RCM in scenario files and kept reachable
within the workspace and joint limits, compute the predicted lateral motion
`|m - (m . d) d|` over the breathing model (`m` motion, `d` path direction) and measure
damage and success with the same controllers. Report whether the prediction ranks the
candidates like the measurement does, and recommend a port per lesion. Showing the
recommendation in the webcam view is a later option, not part of E2.

**E3. Imaging requirement map.** Evaluate trained controllers (PID-Kalman, PPO+GRU and
the E1 policy) without retraining on a grid of imaging noise and delay *(tune)*, for
example noise std 0 to 2.5 mm and delay 0 to 10 steps at 25 Hz, RETRACT on, `train`
motion. Output heat maps of success and damage and, per controller, the region that
reaches a target success rate *(tune)*. Policies are trained on the `realistic` profile,
so cells far from it are out of distribution; state this in the report.

**E4. Less reaction to imaging noise (added 2026-11-26 after E1 to E3).** E3 showed that
damage comes mostly from the controller reacting to noisy measurements (PID-Kalman 21 mm
without noise and delay, 140 mm at 1 mm noise). Two training-only changes for PPO+GRU, the
deployed policy and its observation stay unchanged:
- E4a (T-33): asymmetric actor-critic; the critic also receives a privileged state from
  the simulator (true waypoint minus tip, true tissue velocity, path direction, phase).
- E4b (T-34): auxiliary loss; the encoder also predicts the true waypoint minus tip from
  the noisy history, weight *(tune)*.
A new metric, needle jitter (mean action change per step inside tissue, mm), measures
noise reaction directly. Compare with PPO+GRU on success, damage, target error and
jitter, then redraw the E3 map for the best variant.

## 10. Where things run and budget

| place | role |
|---|---|
| Mac | writing code (VS Code + Codex), pure Python tests, viewing (Lichtblick over `foxglove_bridge`) |
| Ubuntu 22.04, RTX 3070 | ROS 2 Humble, dVRK 2.4.0, RViz, webcam, demos, short smoke tests |
| Cloud | all real training and everything Isaac |
| GitHub | the only channel between machines |

Cloud sessions (credit cap 35 USD). Order decided 2026-11-26: session B is a short
scripted validation (T-26 to T-28: calibration, conversion, visual check, transfer of the
Mac PPO+GRU policy) on free credits and runs while the section 9a extensions are built on
the Mac; sessions C and D then include the E1 policy and the E2 scenarios.
- A. Light environment tuning and pilot, all 8 combinations (RunPod, non-RTX GPU is fine).
- B. Isaac visual check and short training (Brev free credits).
- C. Isaac setup and 3-minute smoke tests, measure throughput (RunPod RTX 4090).
- D. Isaac main experiment, 24 runs with automatic evaluation and ONNX export (RunPod RTX 4090).

Update 2026-11-27 (supersedes the C/D scope above): sessions C/D run the section 9 item 8
comparison only: `ppo_mlp`, `ppo_tcn`, `ppo_tcn_kf` (TCN picked as the representative
from batch 13) x 3 seeds = 9 runs, trained on `us_fast`, plus pid_kalman, with ONNX export
and 100-episode evaluation (T-43). E1 (the gate never learned to pause) and E2 (port
placement had no effect) are dropped from the cloud sessions.

Within one algorithm all encoders get the same number of environment steps; wall-clock time
is reported too. If Isaac fails at session B, the main experiment uses the light environment.

## 11. Repository layout

```
common/        task_spec, target_motion, observation, reward, networks
light_env/     batched PyTorch point-model environment with RCM constraint, oracle controller
baselines/     pid, pid_kalman, gating, gain tuning
evaluation/    evaluate.py (all controllers, CSV output)
training/      skrl models, train.py, configs/*.yaml, run_all.sh
isaac_task/    Isaac Lab task (robot loading, joint mapping, markers only)
export/        ONNX export and equivalence check
hand_tracker/  webcam hand tracking, gesture classifier, stroke drawing, recorder and
               replayer, UDP sender (runs on Mac or Ubuntu)
ros2_ws/src/needle_assist_ros/
  needle_assist_ros/logic/   pure Python: incision line, procedure state machine (5a),
                             safety filter, spherical joints,
                             observation builder, ONNX policy runner (Python 3.10, no torch)
  needle_assist_ros/nodes/   thin ROS 2 nodes: hand_udp_bridge, tissue_scene, shared_controller
scenarios/     scenario YAML files
scripts/       setup_ubuntu.sh, check_env.sh, run.sh
cloud/         setup scripts and checklists for sessions A to D
analysis/      tables and figures
tests/
```

## 12. Stages

| stage | days | content |
|---|---|---|
| 0 | 1-2 | repository tooling; Ubuntu setup script; dVRK + RViz check |
| 1 | 3-7 | task spec, motion model, observation and reward, light env, evaluation, classical baselines |
| 2 | 8-14 | encoders, training pipeline, ONNX export, Isaac task code; cloud A and B |
| 3 | 15-21 | cloud C and D; in parallel hand tracker and gestures, incision line, procedure state machine, UDP bridge, tissue scene node |
| 4 | 22-28 | shared controller: follow only, then PID, then ONNX policy, then gesture handover; demo recordings |
| 5 | 29-35 | analysis, video, slides, README |

Section 9a (E1 to E3) runs on the Mac during stage 3, before cloud sessions C and D.

## 13. Known limitations (state them in the report)

Rigid tissue (no deformation), no needle-tissue forces, straight needle along the shaft,
target position from simulated noisy imaging (ultrasound-like profiles, section 4).
