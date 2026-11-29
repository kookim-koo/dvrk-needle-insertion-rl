# T-48: Randomized start, tissue position and lesions for training

Branch: `codex/T-48-randomized-start`. Stage 3/4. Plan sections 5, 9. Depends on T-47
(merged or stacked).

## Goal
Policies were trained with the tissue at one fixed place, five fixed lesions, and the tip
always starting on the RCM-to-lesion axis 5-20 mm before the entry point. In the webcam demo
(T-16) the hand leaves the tip anywhere within `ProcedureSpec.arm_distance_m` of the entry
point, and the liver/lesion placement varies. Train with that variety, in the light
environment and in Isaac (the Isaac core reuses the light environment), and show it in the
T-47 grid shot.

## Design
- New standalone `RandomizationSpec` in `common/task_spec.py` (every value *(tune)*), **not**
  a `TaskSpec` field, so `spec_hash` and existing ONNX sidecars stay valid:
  - `start_radius_m: float = 0.020` (equal to `ProcedureSpec().arm_distance_m`; reference it).
  - `tissue_offset_xy_m: float = 0.030` (uniform per env in `[-a, a]` on rcm x and y).
  - `lesion_margin_m: float = 0.008` (lesion surface to block faces),
    `lesion_depth_m: tuple = (0.012, 0.035)` (center depth below the top surface),
    `lesion_diameter_m: tuple = (0.005, 0.008)`.
- `light_env/needle_env.py`: optional `randomization: RandomizationSpec | None = None`
  (default `None` = today's behavior, bit-for-bit). When set, at each reset and per env:
  1. tissue surface center = scenario center + random xy offset (per-env `surface_rcm`,
     shape `(N, 3)`; keep motion offset added on top);
  2. lesion center sampled uniformly inside the block with the margin and depth range,
     diameter sampled; `lesion_id` = 0 for random lesions;
  3. path from the RCM through the lesion center exactly as `plan_paths` does, but batched
     in torch (entry on the top surface z=0, direction = unit rcm vector to the lesion, depth
     = entry-to-center distance); factor the math so `plan_paths` and the batched version
     agree (test it);
  4. start tip uniformly in the ball of `start_radius_m` around the entry point, restricted
     to the outside of the tissue (tissue z < 0; reflect samples that fall inside).
  All batched, explicit generator, no per-env Python loops.
- Every consumer of `surface_rcm` must handle `(N, 3)` (Isaac `needle_task.py` markers and
  tissue wireframe, `cloud/session_b/visual_check.py` already handles both). In Isaac draw
  only the active lesion per env (one sphere prototype scaled by the env's radius) when
  randomized; fixed mode unchanged.
- Training configs: `training/configs/ppo_tcn_rand.yaml` = `ppo_tcn.yaml` plus
  `randomize: true`; the trainer passes `RandomizationSpec()` to the env when the key is
  true. Evaluation gains `randomize` too, so a randomized policy can be evaluated on both
  the fixed scenario and randomized resets.
- Session C/D: `SessionCDSpec` stays; add `SessionRandSpec` (combos `("ppo_tcn_rand",)`,
  imaging `("us_fast", "em")`, seeds `(0, 1, 2)`) and `cloud/session_cd/run_all.sh --rand`
  writing to `outputs/session_rand/`, evaluating each job on the fixed scenario and on
  randomized resets (CSV column `randomized`), plus PID-Kalman on randomized resets.
- `record_isaac.py --grid --rand`: grid shot with the randomized env and a
  `ppo_tcn_rand` checkpoint (from `--isaac-out outputs/session_rand`).

## Tests
- `randomization=None` reproduces today's reset states exactly for a fixed seed.
- Randomized reset: start tip within `start_radius_m` of entry and outside the tissue;
  tissue offsets within bounds; lesion spheres fully inside the block with the margin; the
  path direction passes through the RCM (`cross(direction, lesion_center_rcm) ~ 0`); batched
  path math equals `plan_paths` on the fixed scenario.
- Different envs get different draws; same seed gives the same draws.
- A short PPO smoke run on `ppo_tcn_rand` (mark slow if over a few seconds).

## Human check (cloud)
`run_all.sh --rand` on the Isaac host, then `record_isaac --grid --rand --preview`: the 16
environments start from visibly different tip positions, tissue positions and lesions.

## Out of scope
Liver-shaped sampling (T-49), ROS changes.
