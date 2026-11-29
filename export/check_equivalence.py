"""Compare clipped PyTorch and ONNX actions on random and recorded histories."""

import argparse
from pathlib import Path

import torch

from common.scenario import load_scenario
from common.task_spec import TaskSpec
from evaluation.onnx_controller import OnnxController
from light_env.needle_env import NeedleInsertionEnv
from training.policy_controller import PolicyController


@torch.no_grad()
def check_equivalence(
    checkpoint: Path, onnx: Path, spec: TaskSpec | None = None, seed: int = 0
) -> dict[str, float]:
    """Check 1000 random windows and every window from five light episodes.

    Histories are dimensionless, oldest first, with rcm positions/directions.
    Raise if the maximum absolute difference between normalized actions or applied gates in either
    population exceeds spec.onnx_action_atol.
    """
    spec = TaskSpec() if spec is None else spec
    policy = PolicyController(str(checkpoint), spec)
    runtime = OnnxController(str(onnx), spec)

    def difference(history: torch.Tensor) -> float:
        expected = policy.act(history, {})
        actual = runtime.act(history, {})
        if isinstance(expected, tuple) != isinstance(actual, tuple):
            raise ValueError("ONNX equivalence failed: gated action layouts differ")
        if isinstance(expected, tuple) and isinstance(actual, tuple):
            gate_diff = (expected[1] - actual[1]).abs().max().item()
            raw_diff = policy.raw_action(history).clamp(-1, 1) - runtime.raw_action(history)
            return max(gate_diff, raw_diff.abs().max().item())
        return (expected.clamp(-1, 1) - actual).abs().max().item()

    generator = torch.Generator().manual_seed(seed)
    random_max = 0.0
    for history in torch.randn(
        1000, spec.control.history_len, spec.control.obs_dim, generator=generator
    ).split(50):
        random_max = max(random_max, difference(history))
    env = NeedleInsertionEnv(load_scenario("scenarios/liver_biopsy.yaml"), spec, 5, seed=seed)
    finished = torch.zeros(5, dtype=torch.bool)
    episode_max = 0.0
    while not finished.all():
        history = env.history.get().clone()
        episode_max = max(episode_max, difference(history[~finished]))
        action = policy.act(history, {})
        args = action if isinstance(action, tuple) else (action,)
        _, _, _, _, info = env.step(*args)
        finished[info["final_metrics"]["env_ids"]] = True
    result = {"random_max_abs_diff": random_max, "episode_max_abs_diff": episode_max}
    print(result)
    if max(result.values()) > spec.onnx_action_atol:
        raise ValueError(f"ONNX equivalence failed (tolerance {spec.onnx_action_atol:g}): {result}")
    return result


def main() -> None:
    """Validate a checkpoint against its exported graph on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_equivalence(args.checkpoint, args.onnx, seed=args.seed)


if __name__ == "__main__":
    main()
