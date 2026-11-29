# T-51: Hide the block wireframe with the liver; tolerate unrelated pip conflicts

Branch: `codex/T-51-liver-visual-fixes`. Stage 3/4. Plan sections 5a, 9. Depends on T-50.

## Goal
1. When the liver mesh is shown (`NeedleTaskCfg.liver_mesh_path` set), the 60 x 60 x 40 mm
   block wireframe pokes out of the curved liver surface and reads as a second object. The
   block is physics only; hide its wireframe whenever the liver is drawn. Without the liver,
   nothing changes.
2. On a fresh Brev host `cloud/session_b/setup.sh` failed at the final `python -m pip check`
   because of conflicts between packages the project never imports (`httpx2` / `idna`,
   `pytest` / `packaging`, `huggingface-hub` / `click`). Isaac itself ran fine. Fail only on
   conflicts that involve Isaac Sim, Isaac Lab, torch, skrl, numpy or the project's own
   requirements; print the others as warnings.

## Design
- `isaac_task/needle_task.py`: create the `/Visuals/Tissue` markers and call
  `self.tissue.visualize` only when `self.liver is None` (keep one code path; no dead
  attributes used later). Lesion markers unchanged.
- `cloud/session_b/setup.sh`: replace the bare `python -m pip check` with a filter: collect
  `pip check` output; fail if any line names a package in a short allow-list kept in the
  script (`isaacsim*`, `isaaclab*`, `torch*`, `skrl`, `numpy`, and the names in
  `requirements/isaac.txt`), otherwise echo the lines as `WARNING:` and continue.

## Tests
- A test that runs the `setup.sh` check function (factor it into a small shell function or
  a Python helper under `cloud/session_b/`) on canned `pip check` text: unrelated conflicts
  pass, an `isaacsim-...` or `torch ...` conflict fails.
- Existing tests keep passing. The wireframe change is verified on the cloud preview.

## Human check (cloud)
`record_isaac --liver --liver-mesh ... --preview` shows the liver without the box lines;
without `--liver-mesh` the box is still drawn.

## Out of scope
Liver size or transparency, camera changes.
