"""CPU inference for an exported deterministic displacement policy."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from common.task_spec import TaskSpec, spec_hash
from needle_assist_ros.logic.observation import OBS_LAYOUT


class PolicyRunner:
    """Load one ONNX policy and its adjacent JSON metadata."""

    def __init__(self, onnx_path: str | Path) -> None:
        metadata = json.loads(Path(f"{onnx_path}.json").read_text(encoding="utf-8"))
        spec = TaskSpec()
        if metadata.get("spec_hash") != spec_hash(spec, metadata.get("encoder")):
            raise ValueError("TaskSpec hash mismatch")
        layout = {key: [slot.start, slot.stop] for key, slot in OBS_LAYOUT.items()}
        if metadata.get("OBS_LAYOUT") != layout:
            raise ValueError("OBS_LAYOUT mismatch")
        for key in ("history_len", "pos_scale_m", "vel_scale_mps", "step_limit_m", "dt"):
            if metadata.get(key) != getattr(spec.control, key):
                raise ValueError(f"Policy metadata mismatch for {key}")
        self.history_len = metadata["history_len"]
        self.pos_scale_m = metadata["pos_scale_m"]
        self.vel_scale_mps = metadata["vel_scale_mps"]
        self.step_limit_m = metadata["step_limit_m"]
        self.dt = metadata["dt"]
        self._action_dim = spec.control.action_dim
        self._shape = (self.history_len, spec.control.obs_dim)
        self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def act(self, history: NDArray) -> NDArray:
        """Return a norm-limited rcm displacement divided by the step limit."""
        history = np.asarray(history, dtype=np.float32)
        if history.shape != self._shape:
            raise ValueError(f"Expected history shape {self._shape}, got {history.shape}")
        (action,) = self._session.run(["action"], {"history": history[None]})
        clipped = np.clip(action[0, : self._action_dim], -1, 1)
        return clipped / max(1, np.linalg.norm(clipped))
