# RTX host acceptance

- [ ] Run `run_all.sh --smoke` and verify the checkpoint, ONNX equivalence and evaluation CSVs.
- [ ] Run `run_all.sh --estimate` and report the measured rate and projected training hours.
- [ ] Run `run_all.sh` and verify nine trained policies, three matched PID-Kalman runs and
      100 rows per evaluation profile in every CSV.
- [ ] Rerun and confirm completed stages are skipped. Download `outputs/session_cd/session_cd.tgz`.
