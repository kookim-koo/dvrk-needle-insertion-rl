# Session B: Isaac Sim 5.1 / Isaac Lab 2.3

- [ ] Install the exact releases on an RTX cloud host; record GPU and driver.
- [ ] Follow `isaac_task/README.md`; import dvrk_model PSM URDF, resolve meshes,
      fix base, disable gravity/self collision, export USD outside git.
- [ ] Verify PSMSpec transform, joint signs/limits, insertion zero and tip offset
      against dVRK. Verify converted joint/body names and position-drive gains.
- [ ] Launch AppLauncher first; instantiate NeedleTask with one visible environment.
- [ ] Verify all marked Isaac APIs, measured tip frame, RCM shaft pivot and zero wrists.
- [ ] Inspect breathing tissue/lesions, ALIGN -> INSERT -> HOLD and terminal reset;
      record video/screenshots. Confirm no tissue contact physics.
- [ ] Run evaluation.evaluate with EvaluationAdapter and oracle; paste success rate
      and per-lesion errors/damage. Use a fresh matching task per seed/condition.
- [ ] Run existing PPO encoder with policy history reshaped to [N,25,13] for 180 s;
      record environment count, steps, elapsed time, transitions/s and finite rewards.
- [ ] Paste versions, throughput, oracle CSV summary and visual evidence into PR.
      If acceptance fails, retain light environment for the main experiment.
