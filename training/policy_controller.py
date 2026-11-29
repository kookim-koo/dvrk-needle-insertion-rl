"""Load deterministic mean policies through the evaluation controller registry."""

from pathlib import Path

import torch
import yaml
from gymnasium.spaces import Box

from common.task_spec import TaskSpec
from training.insertion_gate import action_dim, gate_scale, split_gate
from training.models import Policy


class PolicyController:
    def __init__(self, checkpoint: str, spec: TaskSpec) -> None:
        self.checkpoint, self.spec = Path(checkpoint), spec
        self.config = yaml.safe_load((self.checkpoint.parent / "config.yaml").read_text())
        self.uses_gate = self.config.get("gated", False)
        self._gate_scale = (
            gate_scale(spec.phase, self.config.get("gate_max_speed_mps")) if self.uses_gate else 1.0
        )
        self.policy = None

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """History encoders carry no hidden state across calls or episodes."""

    def act(
        self, obs: torch.Tensor, info: dict
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return normalized mean RCM displacement and, if enabled, a unitless gate."""
        actions = self.raw_action(obs)
        return split_gate(actions, self._gate_scale) if self.uses_gate else actions

    @torch.no_grad()
    def raw_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Return mean policy outputs in the normalized action layout."""
        if self.policy is None or self.policy.device != obs.device:
            # Loading must not perturb a caller's global initialization/sampling RNG.
            with torch.random.fork_rng(devices=[]):
                self.policy = Policy(
                    _PolicySpaces(obs.device, self.spec, self.uses_gate), self.spec, self.config
                )
            state = torch.load(self.checkpoint, map_location=obs.device, weights_only=True)
            self.policy.load_state_dict(state["policy"])
            self.policy.eval()
        return self.policy.compute({"observations": obs.flatten(1)})[0]


class _PolicySpaces:
    def __init__(self, device: torch.device, spec: TaskSpec, gated: bool = False) -> None:
        self.device = device
        self.observation_space = Box(
            -float("inf"), float("inf"), (spec.control.history_len * spec.control.obs_dim,)
        )
        self.action_space = Box(-1.0, 1.0, (action_dim(spec.control, gated),))
