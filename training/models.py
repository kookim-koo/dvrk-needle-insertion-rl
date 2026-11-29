"""Independent history encoders and small heads for skrl 2.1 models."""

import math
from dataclasses import replace
from pathlib import Path

import torch
import yaml
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from torch import nn
from torch.nn import functional as F

from common.kalman_features import KALMAN_FEATURE_DIM, KalmanFeatures
from common.networks import make_encoder
from common.task_spec import MotionSpec, TaskSpec
from training.env_wrapper import NeedleWrapper
from training.insertion_gate import action_dim


def resolve_kalman_params(config: dict, spec: TaskSpec) -> dict[str, float | int]:
    """Use recorded parameters or resolve them from the training imaging profile."""
    if "kalman_params" in config:
        return config["kalman_params"]
    imaging = config.get("imaging", "optimistic")
    motion = MotionSpec.imaging(imaging)
    path = Path(__file__).resolve().parents[1] / "baselines" / "gains.yaml"
    gains = yaml.safe_load(path.read_text())
    tuned = gains.get(imaging, gains["realistic"])["pid_kalman"]
    # Device profiles without tuned gains use the PID-Kalman noise rule.
    noise = motion.observation_noise_std_m
    return dict(
        dt=spec.control.dt,
        process_noise=tuned["process_noise"],
        measurement_noise=tuned["measurement_noise"]
        if imaging in gains
        else (sum(noise) / len(noise)) ** 2,
        delay_steps=round(sum(motion.delay_steps) / len(motion.delay_steps)),
    )


class HistoryModel(Model):
    def __init__(
        self,
        env: NeedleWrapper,
        spec: TaskSpec,
        config: dict,
        output: int,
        critic: bool = False,
        *,
        privileged: bool = False,
    ) -> None:
        super().__init__(
            observation_space=env.observation_space,
            action_space=env.action_space,
            state_space=env.state_space if privileged else None,
            device=env.device,
        )
        self.history_shape = (spec.control.history_len, spec.control.obs_dim)
        self.kalman_features = None
        if config.get("kalman_input", False):
            self.kalman_features = KalmanFeatures(
                spec.control, **resolve_kalman_params(config, spec)
            )
            spec = replace(
                spec,
                control=replace(spec.control, obs_dim=spec.control.obs_dim + KALMAN_FEATURE_DIM),
            )
        self.encoder = make_encoder(config["encoder"], spec)
        self.critic = critic
        width = spec.encoder.feature_dim + (spec.control.action_dim if critic else 0)
        if privileged:
            width += env.state_space.shape[0]
        self.head = nn.Sequential(
            nn.Linear(width, config["head_width"]),
            nn.ReLU(),
            nn.Linear(config["head_width"], output),
        )

    def features(self, inputs: dict) -> torch.Tensor:
        """Encode dimensionless history of positions and directions in rcm."""
        history = inputs["observations"].reshape(-1, *self.history_shape)
        if self.kalman_features is not None:
            history = torch.cat((history, self.kalman_features(history)), dim=-1)
        features = self.encoder(history)
        if self.critic:
            return torch.cat((features, inputs["taken_actions"]), -1)
        if self.state_space is not None:
            return torch.cat((features, inputs["states"]), -1)
        return features


class Policy(GaussianMixin, HistoryModel):
    def __init__(self, env: NeedleWrapper, spec: TaskSpec, config: dict) -> None:
        self.squashed = config["algorithm"] == "sac"
        gated = config.get("gated", False)
        if gated and self.squashed:
            raise ValueError("Insertion gating requires PPO")
        dim = action_dim(spec.control, gated)
        HistoryModel.__init__(self, env, spec, config, dim * 2 if self.squashed else dim)
        GaussianMixin.__init__(self, clip_actions=False, **config["gaussian"])
        if self.squashed:
            with torch.no_grad():
                self.head[-1].weight[dim:].zero_()
                self.head[-1].bias[dim:].fill_(config["log_std"])
        else:
            self.log_std = nn.Parameter(torch.full((dim,), config["log_std"]))
        self.to(env.device)

    def compute(self, inputs: dict, role: str = "") -> tuple[torch.Tensor, dict]:
        """Return deterministic normalized RCM displacement and Gaussian parameters."""
        output = self.head(self.features(inputs))
        if self.squashed:
            mean, log_std = output.chunk(2, dim=-1)
            return mean.tanh(), {"mean": mean, "log_std": log_std}
        return output, {"log_std": self.log_std}

    def act(self, inputs: dict, *, role: str = "") -> tuple[torch.Tensor, dict]:
        """Sample SAC's bounded RCM action with its change-of-variables density."""
        if not self.squashed:
            return super().act(inputs, role=role)
        mean_actions, outputs = self.compute(inputs, role)
        log_std = outputs["log_std"].clamp(self._g_min_log_std, self._g_max_log_std)
        self._g_distribution = torch.distributions.Normal(outputs["mean"], log_std.exp())
        latent = self._g_distribution.rsample()
        actions = latent.tanh()
        if "taken_actions" in inputs:
            eps = torch.finfo(actions.dtype).eps
            latent = inputs["taken_actions"].clamp(-1 + eps, 1 - eps).atanh()
        # Stable log(1 - tanh(x)^2), including floating-point saturated samples.
        correction = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        outputs.update(
            log_std=log_std,
            log_prob=(self._g_distribution.log_prob(latent) - correction).sum(-1, keepdim=True),
            mean_actions=mean_actions,
        )
        return actions, outputs


class Value(DeterministicMixin, HistoryModel):
    def __init__(
        self, env: NeedleWrapper, spec: TaskSpec, config: dict, critic: bool = False
    ) -> None:
        privileged = config["algorithm"] == "ppo" and config.get("privileged_critic", False)
        if privileged and env.state_space is None:
            raise ValueError("Privileged PPO requires a wrapper with a state space")
        HistoryModel.__init__(self, env, spec, config, 1, critic, privileged=privileged)
        DeterministicMixin.__init__(self)
        self.to(env.device)

    def compute(self, inputs: dict, role: str = "") -> tuple[torch.Tensor, dict]:
        """Return scalar state value or action value from dimensionless history."""
        return self.head(self.features(inputs)), {}


def make_models(env: NeedleWrapper, spec: TaskSpec, config: dict) -> dict[str, Model]:
    """Build independent encoders for policy, value, or twin Q and target Q models."""
    models = {"policy": Policy(env, spec, config)}
    if config["algorithm"] == "ppo":
        models["value"] = Value(env, spec, config)
    elif config["algorithm"] == "sac":
        for name in ("critic_1", "critic_2", "target_critic_1", "target_critic_2"):
            models[name] = Value(env, spec, config, critic=True)
    else:
        raise ValueError(f"Unknown algorithm: {config['algorithm']}")
    return models
