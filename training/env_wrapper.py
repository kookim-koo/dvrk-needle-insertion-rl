"""Tensor-only skrl interface for normalized RCM displacement control."""

import numpy as np
import torch
from gymnasium.spaces import Box
from skrl.envs.wrappers.torch import Wrapper

from light_env.needle_env import NeedleInsertionEnv
from training.insertion_gate import action_dim, gate_scale, split_gate


class NeedleWrapper(Wrapper):
    """Flatten oldest-first history; preserve the environment's auto-reset semantics."""

    def __init__(
        self,
        env: NeedleInsertionEnv,
        gated: bool = False,
        *,
        privileged_critic: bool = False,
        gate_max_speed_mps: float | None = None,
        gate_time_cost: float | None = None,
    ) -> None:
        """Configure the insertion speed in m/s and the per-step gated reward cost."""
        super().__init__(env)
        self._observation_space = Box(-np.inf, np.inf, (int(np.prod(env.observation_shape)),))
        self._state_space = (
            Box(-np.inf, np.inf, env.privileged_state_shape) if privileged_critic else None
        )
        self.gated = gated
        self._gate_scale = gate_scale(env.spec.phase, gate_max_speed_mps) if gated else 1.0
        self._gate_time_cost = (
            env.spec.reward.gated_time_cost if gate_time_cost is None else gate_time_cost
        )
        self._action_space = Box(-1.0, 1.0, (action_dim(env.spec.control, gated),))

    @property
    def observation_space(self) -> Box:
        return self._observation_space

    @property
    def action_space(self) -> Box:
        return self._action_space

    def reset(self) -> tuple[torch.Tensor, dict]:
        # Construction and step already reset slots, including the single-slot case.
        return self._env.history.get().clone().flatten(1), {}

    def step(self, actions: torch.Tensor) -> tuple:
        args = split_gate(actions, self._gate_scale) if self.gated else (actions,)
        obs, reward, terminated, truncated, info = self._env.step(*args)
        if self.gated:
            reward = reward - self._gate_time_cost
        return obs.flatten(1), reward[:, None], terminated[:, None], truncated[:, None], info

    @property
    def state_space(self) -> Box | None:
        return self._state_space

    def state(self) -> torch.Tensor | None:
        # step already replaced the history and privileged sample for terminal slots.
        return self._env.privileged_state() if self.state_space is not None else None

    def render(self) -> None:
        pass

    def close(self) -> None:
        pass
