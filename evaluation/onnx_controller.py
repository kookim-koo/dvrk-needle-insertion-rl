"""ONNX Runtime inference with NumPy; torch only bridges evaluation tensors."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from common.task_spec import TaskSpec, spec_hash
from training.insertion_gate import gate_scale, split_gate


class OnnxController:
    def __init__(self, path: str, spec: TaskSpec) -> None:
        metadata = json.loads(Path(path + ".json").read_text())
        if metadata["spec_hash"] != spec_hash(spec, metadata.get("encoder")):
            raise ValueError("ONNX TaskSpec hash mismatch: export and runtime specs differ")
        self.uses_gate = metadata.get("gated", False)
        self._gate_scale = (
            gate_scale(spec.phase, metadata.get("gate_max_speed_mps")) if self.uses_gate else 1.0
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            path, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """Full history inputs require no persistent episode state."""

    def act(
        self, obs: torch.Tensor, info: dict
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return normalized RCM displacement and, if enabled, a unitless gate."""
        actions = self.raw_action(obs)
        return split_gate(actions, self._gate_scale) if self.uses_gate else actions

    def raw_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Return normalized ONNX outputs on the observation device."""
        history = np.asarray(obs.detach().cpu().numpy(), dtype=np.float32)
        action = self.session.run(["action"], {"history": history})[0]
        return torch.from_numpy(action).to(obs.device)
