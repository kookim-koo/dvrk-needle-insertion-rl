"""Train PPO/SAC on batched light environments; steps count environment transitions."""

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
import yaml
from skrl.agents.torch.ppo import PPO
from skrl.agents.torch.sac import SAC
from skrl.memories.torch import RandomMemory
from skrl.trainers.torch import SequentialTrainer

from common.scenario import load_scenario
from common.task_spec import MotionSpec, RandomizationSpec, TaskSpec
from evaluation.evaluate import evaluate, summarize
from light_env.liver_table import LiverTable
from light_env.needle_env import NeedleInsertionEnv
from training.env_wrapper import NeedleWrapper
from training.models import make_models, resolve_kalman_params


def train(config: dict, out: Path, seed: int = 0, device: str = "cpu") -> Path:
    """Write resolved config, skrl checkpoint, logs and both evaluation modes."""
    config = copy.deepcopy(config)
    n, steps = config["num_envs"], config["steps"]
    if n <= 0 or steps <= 0 or steps % n:
        raise ValueError("steps must be positive and divisible by positive num_envs")
    privileged = config.get("privileged_critic", False)
    if privileged and config["algorithm"] != "ppo":
        raise ValueError("Privileged critic requires PPO")
    torch.manual_seed(seed)
    torch.set_num_threads(config["torch_threads"])
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config.setdefault("retract", False)
    config.setdefault("imaging", "optimistic")
    MotionSpec.validate_training_imaging(config["imaging"])
    config.update(seed=seed, device=device)
    spec = replace(TaskSpec(), motion=MotionSpec.imaging(config["imaging"]))
    if config.get("kalman_input", False):
        config["kalman_params"] = resolve_kalman_params(config, spec)
    (out / "config.yaml").write_text(yaml.safe_dump(config))
    scenario = load_scenario(config["scenario"])
    liver_path = config.get("liver_table")
    if "liver_table" in config and not liver_path:
        raise ValueError("Set liver_table to the liver reset table path")
    if liver_path and config.get("randomize"):
        raise ValueError("Choose either liver_table or randomize")
    liver_table = LiverTable.load(liver_path, device) if liver_path else None
    randomization = liver_table or (RandomizationSpec() if config.get("randomize") else None)
    env = NeedleWrapper(
        NeedleInsertionEnv(
            scenario,
            spec,
            n,
            device,
            seed,
            retract=config["retract"],
            randomization=randomization,
        ),
        gated=config.get("gated", False),
        privileged_critic=privileged,
        gate_max_speed_mps=config.get("gate_max_speed_mps"),
        gate_time_cost=config.get("gate_time_cost"),
    )
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    models = make_models(env, spec, config)
    cfg = copy.deepcopy(config["agent"])
    if config["algorithm"] == "sac" and "reward_scale" in cfg:
        reward_scale = cfg.pop("reward_scale")

        def scale_rewards(rewards: torch.Tensor, timestep: int, timesteps: int) -> torch.Tensor:
            return rewards * reward_scale

        cfg["rewards_shaper"] = scale_rewards
    cfg["experiment"].update(directory=str(out), experiment_name="logs")
    memory = RandomMemory(memory_size=config["memory_size"], num_envs=n, device=device)
    cls = {"ppo": PPO, "sac": SAC}[config["algorithm"]]
    agent = cls(
        models=models,
        memory=memory,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
        cfg=cfg,
        **({"state_space": env.state_space} if privileged else {}),
    )
    # Capture actual first-update losses before skrl's periodic writer clears them.
    first_losses = {}
    original_track = agent.track_data

    def track(tag: str, value: float) -> None:
        if tag.startswith("Loss /"):
            first_losses.setdefault(tag, value)
        original_track(tag, value)

    agent.track_data = track
    trainer = SequentialTrainer(
        env=env, agents=agent, cfg={**config["trainer"], "timesteps": steps // n}
    )
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    checkpoint = out / "policy.pt"
    agent.save(str(checkpoint))
    (out / "training.json").write_text(
        json.dumps(
            {"wall_time_s": elapsed, "environment_steps": steps, "first_losses": first_losses},
            indent=2,
        )
    )
    eval_options = {**config["evaluation"]}
    if liver_table is not None:
        eval_options["liver_table"] = liver_table
    for retract, name in ((True, "retract"), (False, "no_retract")):
        rows = evaluate(
            f"policy:{checkpoint}",
            scenario,
            spec,
            seed=seed,
            device=device,
            retract=retract,
            imaging=config["imaging"],
            **eval_options,
        )
        rows.to_csv(out / f"evaluation_{name}.csv", index=False)
        summary = summarize(rows)
        summary.to_csv(out / f"summary_{name}.csv", index=False)
        print(f"{name}:\n{summary.to_string(index=False)}", flush=True)
    agent.writer.close()
    return checkpoint


def main() -> None:
    """Resolve CLI overrides and train with explicit seed and device."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--imaging", choices=MotionSpec.TRAINABLE_IMAGING)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--liver-table", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for key in ("num_envs", "steps", "imaging"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.liver_table is not None:
        config["liver_table"] = str(args.liver_table)
    out = args.out or Path("outputs/runs") / f"{args.config.stem}_seed{args.seed}"
    train(config, out, args.seed, args.device)


if __name__ == "__main__":
    main()
