"""First-episode trajectories with positions in meters in rcm and times in seconds."""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.task_spec import VideoSpec
from isaac_task.psm_mapping import tip_to_joints

FIELD_UNITS = dict(
    step="index",
    time_s="s",
    phase="enum",
    tip_rcm="m",
    tissue_origin_rcm="m",
    waypoint_true_rcm="m",
    tip_measured_rcm="m",
    waypoint_measured_rcm="m",
    error_m="m",
    action_norm="dimensionless",
    damage_m="m",
    retract_damage_m="m",
    inside_tissue="bool",
    joint_pos=["rad", "rad", "m", "rad", "rad", "rad"],
)

SAMPLE_FIELDS = tuple(key for key in FIELD_UNITS if key not in ("step", "joint_pos", "error_m"))


def save_trajectory(path: Path | str, arrays: dict[str, np.ndarray], metadata: dict) -> None:
    """Write the SI trajectory NPZ and its adjacent JSON metadata."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = json.dumps(metadata, indent=2, allow_nan=False)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(sidecar + "\n", encoding="utf-8")


def load_trajectory(path: Path | str) -> tuple[dict[str, np.ndarray], dict]:
    """Load the SI trajectory arrays and adjacent JSON metadata."""
    path = Path(path).with_suffix(".npz")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    return arrays, json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


class TrajectoryRecorder:
    """Write the first episode of each selected evaluation slot, including step zero."""

    def __init__(
        self,
        directory: Path | str,
        episodes_to_record: int = VideoSpec().episodes_to_record,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        if episodes_to_record <= 0:
            raise ValueError("episodes_to_record must be positive")
        self.directory = Path(directory)
        self.episodes_to_record = episodes_to_record
        self.env_ids = None if env_ids is None else tuple(env_ids)

    def start(self, remaining: torch.Tensor, metadata: dict) -> None:
        """Initialize recording for slots that have an evaluation quota."""
        available = int((remaining > 0).sum())
        slots = self.env_ids
        if slots is None:
            slots = tuple(range(min(self.episodes_to_record, available)))
        if len(set(slots)) != len(slots) or any(slot < 0 or slot >= available for slot in slots):
            raise ValueError("env_ids must select distinct slots with evaluation episodes")
        self._slots = {slot: index for index, slot in enumerate(slots)}
        self._ids = torch.tensor(slots, device=remaining.device, dtype=torch.long)
        self._metadata = metadata
        self._samples: list[dict[str, np.ndarray]] = []

    def sample(self, info: dict[str, torch.Tensor]) -> None:
        """Capture one batched sample before any transition or auto-reset affects it."""
        if not self._slots:
            return
        fields = {key: info[key][self._ids] for key in SAMPLE_FIELDS}
        tip_rcm = fields["tip_rcm"]
        fields["joint_pos"] = tip_to_joints(tip_rcm)
        fields["error_m"] = (tip_rcm - fields["waypoint_true_rcm"]).norm(dim=1)
        self._samples.append({key: value.cpu().numpy() for key, value in fields.items()})

    def finish(self, slots: torch.Tensor, batch: pd.DataFrame) -> None:
        """Write completed first episodes with their evaluator metrics in mm and s."""
        if not self._slots:
            return
        for slot, row in zip(slots.tolist(), batch.to_dict("records"), strict=True):
            if slot not in self._slots:
                continue
            index = self._slots.pop(slot)
            arrays = {
                key: np.stack([sample[key][index] for sample in self._samples])
                for key in self._samples[0]
            }
            arrays["step"] = np.arange(len(self._samples))
            metrics = {
                key: None if isinstance(value, float) and math.isnan(value) else value
                for key, value in row.items()
            }
            metadata = dict(
                self._metadata,
                slot=slot,
                lesion_id=row["lesion_id"],
                final_metrics=metrics,
                field_units=FIELD_UNITS,
            )
            save_trajectory(self.directory / f"slot_{slot}.npz", arrays, metadata)
        if not self._slots:
            self._samples.clear()
