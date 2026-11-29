# Progress

Updated by Claude after each merge.

## Current stage
Stage 4: device imaging comparison done on the Mac (batch 13); Isaac sessions B to D and the
comparison video are ready to run on an RTX cloud host. (Stage 1 merged 2026-11-12.)

## Work orders

| id | title | stage | status |
|---|---|---|---|
| T-01 | Ubuntu setup scripts | 0 | merged (#9); Ubuntu check passed 2026-11-22 (no NVIDIA driver yet) |
| T-02 | Task specification and scenario geometry | 1 | merged (#10) |
| T-03 | Respiratory motion and observation model | 1 | merged (#13) |
| T-04 | Observation history, reward, damage measure | 1 | merged (#12) |
| T-05 | Lightweight environment and oracle | 1 | merged (#14) |
| T-06 | Evaluation tool | 1 | merged (#15) |
| T-07 | Classical baselines | 1 | merged (#18, #20) |
| T-18 | RETRACT phase in light environment and evaluation | 1 | merged (#20) |
| T-08 | History encoders (MLP, LSTM, GRU, Transformer) | 2 | merged (#23) |
| T-09 | skrl models, environment wrapper, train.py | 2 | merged (#27) |
| T-10 | ONNX export and equivalence check | 2 | merged (#29) |
| T-11 | Cloud session A scripts (light-environment pilot) | 2 | merged (#31) |
| T-12 | Isaac Lab task (code only; cloud session B) | 2 | merged (#24); verify on dVRK and session B |
| T-19 | Train with the RETRACT phase | 2 | merged (#28) |
| T-20 | Imaging profiles (optimistic, realistic, degraded) | 2 | merged (#33) |
| T-21 | Make SAC learn (diagnose and fix) | 2 | partial (#34): SAC still 0 %; continued in T-22 |
| T-22 | SAC exploration and critic (follow-up to T-21) | 2 | merged (#44): SAC-only reward scaling makes SAC learn (25 % full success at 2M) |
| T-25 | ONNX equivalence tolerance in the task spec (1e-4) | 2 | merged (#45) |
| T-26 | PSM calibration from the dVRK URDF (CPU) | 2 | merged (#47); run on the exported URDF pending |
| T-27 | Session B setup, conversion, PSM check, visual check | 2 | merged (#48); cloud acceptance pending |
| T-28 | Session B evaluation, throughput, one-command run | 2 | merged (#49); cloud acceptance pending |
| T-29 | Learned insertion gate (E1) | 3 | merged (#51): gate did not learn to pause |
| T-30 | RCM port placement (E2) | 3 | merged (#52): no useful effect in this scene |
| T-31 | Imaging requirement map (E3) | 3 | merged (#53): latency dominates |
| T-32 | Gate speed cap and per-config time cost (E1 retry) | 3 | merged (#54): still no pausing |
| T-33 | Privileged critic for PPO and jitter metric (E4a) | 3 | merged (#56): no gain on seed 0 |
| T-35 | dVRK joint names in calibration; PSM launch without SUJ | 2 | merged (#57, #58); Ubuntu check passed, homing open |
| T-36 | Device imaging profiles (em, us_fast, us_standard, us_3d) | 4 | merged (#62) |
| T-37 | TCN and CfC encoders | 4 | merged (#63) |
| T-38 | Kalman-filter features as policy input (`_kf`) | 4 | merged (#64) |
| T-39 | Colab runner for batch 13 | 4 | merged (#65, #66) |
| T-40 | Per-step trajectory recording (same seed) | 4 | merged (#67) |
| T-41 | Side-by-side comparison video (Mac) | 4 | merged (#69 into the T-40 branch, then #70) |
| T-42 | Session B on device profiles; Isaac comparison recording | 4 | merged (#71); cloud acceptance pending |
| T-43 | Isaac training sessions C/D (9 runs) | 4 | merged (#68); cloud acceptance pending |
| T-13 | Hand tracker and gesture classifier | 3 | merged (#39); Mac webcam check passed |
| T-23 | Incision line: guide regions, stroke mapping, lesion selection | 3 | merged (#38) |
| T-24 | Procedure state machine and end-to-end simulation | 3 | merged (#41) |
| T-14 | ROS logic part 1: motion, observer, observation, ONNX runner | 4 | work order written |
| T-44 | ROS logic part 2: phases, classical controllers, joints, safety | 4 | work order written |
| T-15 | ROS hand bridge and RViz scene with the liver mesh | 4 | work order written |
| T-16 | Shared controller with gesture handover (demo) | 4 | work order written |

Batches (Claude starts a batch when the human says so; work orders inside a batch run in
parallel; the next batch starts only after the previous one is merged):

| batch | work orders | human check before the next batch |
|---|---|---|
| 1 | T-01, T-02 | run T-01 scripts on the Ubuntu machine |
| 2 | T-03, T-04 | none |
| 3 | T-05 | none |
| 4 | T-06, then T-07 | stage 1 final review: evaluation table, progress summary |
| 5 | T-08, T-12 | none |
| 6 | T-09, then T-19 | none |
| 7 | T-10, then T-11, then T-20 and T-21 | run cloud session A (T-11 checklist); run cloud session B (T-12 checklist) |
| 8 | T-13 and T-23, then T-24 | try `hand_tracker/live.py` on the Mac webcam (T-13) |
| 9 | T-22, then session A on the Mac | session A tables |

Batch 14 (work orders written 2026-11-28): T-14 (ROS logic part 1: motion, observer,
observation, ONNX runner), then T-44 (part 2: phases, PID-Kalman, joints, safety) and T-15
(hand bridge, RViz scene with the liver mesh) in parallel, then T-16 (shared controller and
demo). T-17 analysis follows.

## Decisions log
- 2026-11-08: Scenario is straight-needle insertion into moving lesions (not suturing).
  Action is 3D tip displacement because of the RCM constraint.
- 2026-11-08: Ubuntu 22.04 with ROS 2 Humble (already installed). Isaac only in the cloud.
- 2026-11-08: Codex implements, Claude reviews and merges.
- 2026-11-11: Codex runs locally through the Claude Code Codex plugin; Claude commits,
  pushes and opens pull requests (GitHub `@codex` integration unavailable).
- 2026-11-11: One 90 s horizon (`MotionSpec.horizon_s`) for motion and episodes; timeout is
  a failure (T-03, T-05).
- 2026-11-11: Missing measurements are NaN, not 0: entry error without a surface crossing,
  target error without HOLD (T-06).
- 2026-11-11: Baselines may use tip proprioception, never target ground truth; PID plus
  Kalman has no separate feedforward (T-07). Baseline ordering on target error is a tie.
- 2026-11-11: Evaluation can run RETRACT (`--retract`, T-18); training ends after HOLD.
  With RETRACT, `time_s` and `damage_mm` include it.
- 2026-11-14: Comparison tables use evaluation with RETRACT as the primary result and
  report both insertion success (`success`) and full-cycle success (`full_success`);
  results without RETRACT are kept as a reference.
- 2026-11-14: Learned policies are trained with RETRACT (T-19), because RETRACT is part of
  the primary evaluation and policies trained only to HOLD withdrew poorly.
- 2026-11-14: Scenario framing: the organ and lesion are not visible; the target comes only
  from imaging, with ultrasound as the reference modality. Camera-plus-imaging fusion is a
  stretch goal.
- 2026-11-14: The original observation assumptions were optimistic against ultrasound
  literature; imaging becomes a profile (`optimistic`, `realistic` primary, `degraded`
  evaluation only), trained and evaluated under both training profiles (T-20).
- 2026-11-16: Session A fits on the Mac CPU (PPO+MLP 1M transitions in 43 s, SAC+MLP 2M in
  250 s); run it locally first and keep cloud credit for Isaac. SAC at default settings
  learned nothing (0 % success, episodes ending after about 2.2 s); fixed in T-21 before
  session A.
- 2026-11-17: Adding `MotionSpec.frame_rate_hz` may change the default `spec_hash` (T-20);
  default observation behavior stays the same.
- 2026-11-17: SAC still ended episodes after about 2 s once its actions were squashed: every
  reward term is a penalty and leaving the workspace cost nothing extra. A workspace
  termination penalty is added to the reward (plan section 7, T-21); PPO is retrained too.
- 2026-11-20: T-21 ended after three rounds without SAC learning (0 % success, exits after
  about 2.4 s). Squashing and the termination penalty are kept (#34); round 3 found no code
  bug but the critic ranks wall-directed actions above waypoint-directed ones. The human
  chose a partial merge and a follow-up (T-22) on exploration and critic training.
- 2026-11-20: Procedure with the webcam (plan section 5a): the human draws the incision line
  inside guide circles around the planned entry points; because of the RCM the line selects
  the lesion and does not move the entry point. Handover by a thumbs-up held 1 s within
  20 mm of the entry (no blending); the automatic controller then aligns, inserts, holds
  and retracts using imaging only. Drawing happens on the webcam view with a fixed
  image-to-tissue rectangle (no camera calibration). Batch 8 (T-13, T-23, T-24) runs
  before T-22.
- 2026-11-22: The T-13 webcam check passed on the Mac with the default thresholds; the
  thumbs-up must point straight up (a tilted thumb reads as a fist), accepted as the
  operating rule. The hand tracker gets its own environment (`.venv-hand`,
  `requirements/hand.txt`) because MediaPipe 0.10.21 conflicts with the training stack;
  training requirements are pinned to the tested Mac versions (PyTorch stays unpinned).
- 2026-11-22: Before batch 9 the human fills the open checks: session A runs on the Mac
  now (SAC rows are a reference until T-22), then the Ubuntu T-01 check, then session B.
- 2026-11-22: Ubuntu check (T-01) passed: setup is idempotent, all checks pass except
  `nvidia-smi` (RTX 3070 without a driver), RViz shows PSM1. dVRK 2.4.0 launch files break
  paths on Humble, so `run.sh dvrk` uses the repository's `scripts/dvrk_psm.launch.py`.
- 2026-11-22: Session A on the Mac runs PPO with all four encoders and SAC with MLP under
  both training profiles; SAC with GRU, LSTM and Transformer waits for T-22 (recurrent
  SAC is slow on the CPU and SAC does not learn yet).
- 2026-11-22: Mac session A pilot finished (4 h 17 min; seed 0, 100 episodes per cell,
  RETRACT, `train` motion). Success, realistic imaging: pid_kalman 35 %, PPO+GRU
  (realistic-trained) 38 % with damage 144 mm vs 259 mm, PPO Transformer 19 %, MLP 13 %,
  LSTM 0 to 9 %, SAC+MLP 0 % (exits at the wall after about 2.1 s). Optimistic imaging:
  pid_kalman 79 %, PPO+GRU 76 to 80 %. Degraded imaging: everything except the oracle
  0 to 1 %. PPO+GRU is the first candidate for session B. T-22 gains an option (SAC-only
  reward scaling) and may let session A resume when only the combo selection changes.
- 2026-11-23: Mac session A pilot complete for the chosen scope (T-22 and T-25 merged).
  Full success, `train` motion, RETRACT (optimistic / realistic imaging): pid_kalman 79 /
  35 %, PPO+GRU realistic-trained 76 / 38 %, SAC+MLP optimistic-trained 25 / 6 %, SAC+MLP
  realistic-trained 0 / 0 % (reaches HOLD but rarely completes RETRACT; most episodes
  time out at 90 s), SAC+GRU optimistic-trained 17 / 13 %. SAC with GRU, LSTM and
  Transformer is dropped from the Mac pilot: SAC+GRU took 5.7 h per combo on the CPU and
  trails PPO+GRU. PPO+GRU goes to session B as the first candidate.
- 2026-11-26: Scope extended with plan section 9a: E1 learned insertion gate, E2 RCM (port)
  placement aligned with breathing, E3 imaging requirement map (research questions 4 to
  6). Order: short session B (T-26 to T-28, free credits) in parallel with E1 to E3 on the
  Mac (batch 11); sessions C and D afterwards include E1 and E2.
- 2026-11-26: Batch 11 results (Mac, seed 0, RETRACT, `train`).
  E1 (T-29, T-32): the learned insertion gate never learned to pause with breathing. At
  15 mm/s it inserted in 1 to 2 s (realistic: success 18 %, damage 86 mm vs fixed-speed
  PPO+GRU 38 %, 144 mm); capped at 6 mm/s it advanced at about 4.4 mm/s without pausing
  (17 %, 123 mm; gate vs tissue speed correlation 0.08). Answer to question 4: faster
  insertion trades accuracy for damage; breath-synchronized gating did not emerge.
  E2 (T-30): within reachable ports (10 of 25 offsets, up to 30 mm) predicted lateral motion
  varies by under 5 % (6.7 to 7.0 mm RMS) because the main breathing axis is almost
  perpendicular to every near-vertical path; measured damage differences are within noise
  and rankings disagree. Answer to question 5: no useful effect in this scene.
  E3 (T-31): corrected 2026-11-26. Noise and delay hurt the controllers differently:
  PID-Kalman is noise-sensitive and delay-tolerant (delay only, 200 ms: 94 %; noise only,
  1.5 mm: 79 %); PPO+GRU is noise-tolerant and delay-sensitive (noise only, 1.0 mm: 95 %;
  delay only, 200 ms: 44 %). Combined they degrade sharply; for 50 % success at 1 mm noise,
  PID-Kalman needs delay <= 120 ms and PPO+GRU <= 80 ms. Without noise or delay PID-Kalman
  damages less (21 vs 73 mm); with noise PPO+GRU damages less. Around 1 mm noise the choice
  flips near 120 to 150 ms of delay.
- 2026-11-26: Ubuntu: the real PSM1 Classic URDF (`xacro urdf/Classic/PSM1.urdf.xacro`)
  calibrates with an RCM fit of 0.001 mm and a mapping error of 0.003 mm; `TOOL_LINK` is
  `PSM1_tool_tip_link`; URDF joint limits match the provisional `PSMSpec`. `run.sh dvrk`
  works after T-35 (#57, #58) with `ROS_LOCALHOST_ONLY` off; simulated homing stays open.
- 2026-11-26: E4a (T-33) privileged critic did not help on seed 0 (realistic: success 35 %
  vs 38 %, damage 143 vs 144 mm, jitter 0.41 vs 0.32 mm for PPO+GRU). New jitter metric:
  PID-Kalman 0.52 mm, PPO+GRU 0.32 mm per step inside tissue.
- 2026-11-27: Batch 13 (Colab and Mac, seed 0, RETRACT, `train`, success averaged over the
  five motion conditions): 5 encoders (MLP, GRU, Transformer, TCN, CfC), with and without
  Kalman input, trained on em, us_fast and us_standard, evaluated on all four device
  profiles (30 runs). Best on us_fast: PPO+TCN trained on us_fast (29.0 %), then PID
  (25.4 %), PPO+Transformer em (22.6 %), PID-Kalman (21.4 %). us_3d is near 0 % for every
  controller; it stays an evaluation-only profile.
- 2026-11-27: TCN chosen as the temporal encoder; seeds 1 and 2 added on the Mac for the six
  TCN combos (18 runs, `outputs/batch13_tcn_seeds/summary_tcn_seeds.csv`). Success mean ± std
  over 3 seeds, evaluated on the training profile: TCN em 60.9 ± 9.2 %, TCN+KF em
  80.3 ± 4.8 %; TCN us_fast 26.7 ± 2.8 %, TCN+KF us_fast 16.5 ± 14.9 %; TCN us_standard
  8.3 ± 3.1 %, TCN+KF us_standard 3.5 ± 2.6 %. Reference (seed 0): PID 25.4 / 9.4 %,
  PID-Kalman 21.4 / 4.6 % on us_fast / us_standard. TCN us_fast damages less than
  PID-Kalman on us_fast (166 vs 276 mm).
- 2026-11-27: Kalman input destabilizes learning under ultrasound. 2 of 9 TCN+KF runs
  collapsed (us_fast seed 0: 0 % everywhere, episodes end after 1.9 s; us_standard seed 1:
  0.4 % on em, stalls to 43.6 s) against 0 of 9 TCN runs. The surviving TCN+KF us_fast seeds
  (24.8 %) do not beat TCN (26.7 %). With clean EM measurements Kalman input helps (80 vs
  61 %, smaller spread). Story: Kalman features help when the measurement is clean and make
  the policy fragile when noise and delay are large.
- 2026-11-27: Plan section 10 updated (T-43): sessions C/D train ppo_mlp, ppo_tcn and
  ppo_tcn_kf on us_fast with 3 seeds (9 runs) plus matched PID-Kalman, evaluated on all
  four profiles; E1 and E2 are dropped from the cloud. Whether to add em training (18 runs,
  to test the clean-measurement half of the Kalman story in Isaac) is decided from
  `run_all.sh --estimate`. No RViz replay of recordings is needed; the comparison video is
  composed on the Mac (T-41) from Isaac frames (T-42).
- Decisions made during review are recorded in an "Amendments" section of the work order
  and here.

## Open questions
- Exact mapping from `rcm` to the dVRK PSM base frame and the joint limits (verify after T-01).
