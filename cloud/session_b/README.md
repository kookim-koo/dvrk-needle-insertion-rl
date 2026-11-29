# Session B cloud run

On an RTX Linux host, follow NVIDIA's host prerequisites and accept the Isaac Sim terms.
Setup installs Sim 5.1.0, Lab v2.3.0, skrl, and the repository extras in one Python 3.11 venv. [NVIDIA quickstart](https://docs.nvidia.com/isaaclab/2.3/getting-started/quickstart-guide)

From the repo root, use the flattened PSM URDF and copied `dvrk_model` share from Ubuntu.
Select a needle-tip link with yaw, pitch, insertion, and three wrist joints in its chain.

```bash
bash cloud/session_b/setup.sh
source outputs/session_b/venv/bin/activate
python -m analysis.psm_calibration --urdf "$PSM_URDF" --tool-link "$TOOL_LINK" --out outputs/session_b/calibration
python -m cloud.session_b.convert_psm --urdf "$PSM_URDF" --meshes "$DVRK_MODEL_SHARE"
python -m cloud.session_b.check_psm --calibration outputs/session_b/calibration/calibration.json
python -m cloud.session_b.visual_check --calibration outputs/session_b/calibration/calibration.json
```

Use fresh output paths after changing inputs. A cached failed check exits nonzero.
Record versions, the asset manifest, measured and commanded tip errors, and the visual
CSV and PNGs against the [acceptance checklist](checklist.md).

## Full Session B run

Set `PSM_URDF`, `TOOL_LINK`, `DVRK_MODEL_SHARE` and `LIGHT_OUT` (default
`outputs/batch13`), then run `bash cloud/session_b/run_all.sh`. It runs setup,
calibration, conversion, PSM check, visual check, evaluation, PPO+GRU throughput,
and archive creation. Rerun with the same inputs to reuse successful steps and
completed episode CSVs. Use fresh outputs when inputs change.

The defaults are the seed-0 policies for `ppo_mlp_us_fast`, `ppo_tcn_us_fast` and
`ppo_tcn_kf_us_fast`. The batch runner writes each to
`$LIGHT_OUT/<combo>/<combo>_seed0/policy.pt`, with `config.yaml` and
`evaluations/retract/<profile>_train.csv` beside the checkpoint. Baseline CSVs
for `oracle` and `pid_kalman` come from the first combo's directory at
`$LIGHT_OUT/<combo>/<baseline>/evaluations/retract/<profile>_train.csv`.
Pass alternate checkpoint paths as positional arguments to the script.

Paste `comparison.csv` or `comparison.md`, `throughput.json`, and the listing of
`outputs/session_b.tar.gz` into the PR. The comparison weights seeds equally and
uses the mean settled tip-to-command error from the PSM check. If Isaac fails
acceptance, record why and use the light environment for the main experiment.


## Isaac comparison recording

On the cloud host, check the camera angle first.

```bash
python -m cloud.session_b.record_isaac --calibration outputs/session_b/calibration/calibration.json --preview
```

The preview writes `outputs/session_b/recordings/preview.png`. Omit `--preview`
and pass `--policy` followed by checkpoint paths to record PID-Kalman and the
supplied policies. Each controller gets `slot_0.npz`, its JSON sidecar, and
`slot_0_frames/step_00000.png` onward. Frame zero shows the reset state.

For camera framing, set `--eye DX DY DZ` and `--target DX DY DZ` as offsets
from the tissue top-surface center in world meters. Preview prints the resolved
eye and target. Try a few heights with separate preview files, then reuse the
chosen offsets for recording.

```bash
for dz in 0.12 0.18; do
  python -m cloud.session_b.record_isaac --calibration outputs/session_b/calibration/calibration.json \
    --preview --eye 0.15 0.15 "$dz" --target 0 0 0 --out "outputs/session_b/preview_${dz}"
done
```

Use `--grid` to show 16 PSM environments running one policy at once. Pass
`--isaac-out` to select its PPO-TCN checkpoint for the chosen imaging profile, or
pass the checkpoint directly with `--policy`. The command below writes
`grid_preview.png`. Check that all PSMs and tissues fit without overlapping,
then rerun without `--preview` to save the PNG sequence under `grid/frames/`.
Use `--eye` and `--target` to adjust the offsets from the grid center in world meters.

```bash
python -m cloud.session_b.record_isaac --calibration outputs/session_b/calibration/calibration.json \
  --isaac-out outputs/session_cd --grid --preview
```

Run `bash cloud/session_cd/run_all.sh --record` to add recording after full
training and evaluation. It uses the Isaac-trained seed-0 policies and includes
`recordings/` in `outputs/session_cd/session_cd.tgz`.

## Host prerequisites (verified on a Brev L40S, Ubuntu 22.04)

Install these before `run_all.sh`; `setup.sh` stops with the matching command if
one is missing.

```bash
sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt install -y python3.11 python3.11-venv
sudo apt install -y libglu1-mesa libxt6 libxrender1 libxi6 libsm6 libvulkan1 vulkan-tools
```

- `setup.sh` builds `flatdict==4.0.1` without build isolation because its sdist
  imports `pkg_resources`, which new setuptools no longer ships.
- RTX rendering (`visual_check`, `record_isaac`) crashed on NVIDIA driver 595
  (R590). Isaac Sim 5.1 is validated on the 580 branch (for example 580.65.06).
  The physics steps (check, evaluation, throughput) ran on 595.
- Each Isaac script writes its results before the app closes, because closing
  the app can end the process with exit code 0.
