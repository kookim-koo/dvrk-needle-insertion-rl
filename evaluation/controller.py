"""Extensible controller interface; actions are normalized RCM displacements."""

from collections.abc import Callable
from typing import Protocol

import torch

from common.task_spec import TaskSpec
from light_env.oracle import OracleController


class Controller(Protocol):
    uses_gate: bool

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """Clear all state, or only selected auto-reset environment slots."""
        ...

    def act(
        self, obs: torch.Tensor, info: dict
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return normalized RCM displacement, optionally with an insertion gate."""
        ...


_FACTORIES: dict[str, Callable[[TaskSpec], Controller]] = {}


def register(name: str, factory: Callable[[TaskSpec], Controller]) -> None:
    """Register a controller factory without silently replacing existing names."""
    if name in _FACTORIES:
        raise ValueError(f"Controller already registered: {name}")
    _FACTORIES[name] = factory


def make_controller(name: str, spec: TaskSpec) -> Controller:
    """Construct a named controller using the supplied SI task specification."""
    if name.startswith("onnx:"):
        from evaluation.onnx_controller import OnnxController

        return OnnxController(name.removeprefix("onnx:"), spec)
    if name.startswith("policy:"):
        from training.policy_controller import PolicyController

        return PolicyController(name.removeprefix("policy:"), spec)
    if name not in _FACTORIES:
        raise ValueError(f"Unknown controller: {name}")
    return _FACTORIES[name](spec)


register("oracle", OracleController)


def _baseline_factory(name: str, spec: TaskSpec) -> Controller:
    from baselines import load_controller

    return load_controller(name, spec)


for _name in ("pid", "pid_kalman", "gating"):
    register(_name, lambda spec, name=_name: _baseline_factory(name, spec))
