"""Export clipped deterministic RCM displacement policies with opset 17."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from common.observation import OBS_LAYOUT
from common.task_spec import TaskSpec, spec_hash
from training.models import resolve_kalman_params
from training.policy_controller import PolicyController


class DeterministicPolicy(nn.Module):
    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Return dimensionless actions; history contains normalized rcm observations."""
        return self.policy.compute({"observations": history.flatten(1)})[0].clamp(-1, 1)


def export_onnx(checkpoint: Path, out: Path, spec: TaskSpec | None = None) -> Path:
    """Write ONNX and <file>.json metadata for SI scales and rcm history layout."""
    spec = TaskSpec() if spec is None else spec
    checkpoint, out = Path(checkpoint), Path(out)
    controller = PolicyController(str(checkpoint), spec)
    history = torch.zeros(1, spec.control.history_len, spec.control.obs_dim)
    controller.raw_action(history)
    model = DeterministicPolicy(controller.policy).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        history,
        str(out),
        input_names=["history"],
        output_names=["action"],
        dynamic_axes={"history": {0: "N"}, "action": {0: "N"}},
        opset_version=17,
        dynamo=False,
    )
    config = controller.config
    metadata = {
        "encoder": config["encoder"],
        "algorithm": config["algorithm"],
        "OBS_LAYOUT": {k: [v.start, v.stop] for k, v in OBS_LAYOUT.items()},
        **{
            k: getattr(spec.control, k)
            for k in ("pos_scale_m", "vel_scale_mps", "step_limit_m", "history_len", "dt")
        },
        "spec_hash": spec_hash(spec, config["encoder"]),
    }
    if config.get("kalman_input", False):
        metadata.update(kalman_input=True, kalman_params=resolve_kalman_params(config, spec))
    if controller.uses_gate:
        metadata["gated"] = True
        if "gate_max_speed_mps" in config:
            metadata["gate_max_speed_mps"] = config["gate_max_speed_mps"]
    Path(str(out) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return out


def main() -> None:
    """Export a training checkpoint and its adjacent resolved config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export_onnx(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
