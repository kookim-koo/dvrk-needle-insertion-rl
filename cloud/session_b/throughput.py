"""Measure end-to-end PPO+GRU training throughput on Isaac Lab."""

import json
from contextlib import AbstractContextManager
from pathlib import Path
from time import perf_counter

import torch
import yaml

from cloud.session_b.check_psm import open_task, task_arguments
from cloud.session_b.convert_psm import OUTPUT, launch_isaac, write_json
from common.task_spec import SessionBSpec, TaskSpec


def run_ppo(
    task_context: AbstractContextManager,
    spec: TaskSpec,
    config: dict,
    *,
    timesteps: int = 0,
    duration_s: float | None = None,
) -> tuple[object, int, float, bool]:
    """Return the PPO agent, batched steps, elapsed seconds and reward finiteness."""
    with task_context as task:
        from skrl.agents.torch.ppo import PPO
        from skrl.envs.wrappers.torch import wrap_env
        from skrl.memories.torch import RandomMemory

        from training.models import make_models

        # TODO(T-28): verify on cloud: Isaac wrapper spaces, reset, step and skrl PPO hooks.
        n = task.num_envs
        env = wrap_env(task, wrapper="isaaclab-single-agent")
        task.core.retract = config["retract"]
        torch.manual_seed(task.cfg.seed)
        agent = PPO(
            models=make_models(env, spec, config),
            memory=RandomMemory(memory_size=config["memory_size"], num_envs=n, device=env.device),
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
            cfg=config["agent"],
        )
        agent.init()
        agent.enable_training_mode(True, apply_to_models=True)
        obs, _ = env.reset()
        states = env.state()
        steps, finite = 0, True
        start = perf_counter()
        while steps < timesteps if duration_s is None else perf_counter() - start < duration_s:
            timing = dict(timestep=steps, timesteps=timesteps)  # Zero for a wall-time probe.
            agent.pre_interaction(**timing)
            with torch.no_grad():
                actions, _ = agent.act(obs, states, **timing)
                next_obs, rewards, terminated, truncated, infos = env.step(actions)
                next_states = env.state()
            steps += 1
            finite = bool(torch.isfinite(rewards).all().item())
            if not finite:
                break
            agent.record_transition(
                observations=obs,
                states=states,
                actions=actions,
                rewards=rewards,
                next_observations=next_obs,
                next_states=next_states,
                terminated=terminated,
                truncated=truncated,
                infos=infos,
                **timing,
            )
            agent.post_interaction(**timing)
            obs, states = next_obs, next_states
        if torch.device(env.device).type == "cuda":
            torch.cuda.synchronize(env.device)
        elapsed = perf_counter() - start
        return agent, steps, elapsed, finite


def main(argv: list[str] | None = None) -> None:
    """Record batched steps, elapsed seconds, transition rate and reward finiteness."""
    args = task_arguments(__doc__, OUTPUT / "throughput.json", argv)
    if args.out.is_file():
        if not json.loads(args.out.read_text())["finite_rewards"]:
            raise SystemExit(f"Cached throughput run had nonfinite rewards. See {args.out}")
        return
    settings = SessionBSpec()
    config = yaml.safe_load(Path("training/configs/ppo_gru.yaml").read_text())
    n = settings.throughput_num_envs
    config["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
    # Publish before Isaac closes: closing the app may end the process.
    with launch_isaac():
        _, steps, elapsed, finite = run_ppo(
            open_task(args, num_envs=n, seed=0, scenario=config["scenario"], app_running=True),
            TaskSpec(),
            config,
            duration_s=settings.throughput_duration_s,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            args.out,
            dict(
                num_envs=n,
                steps=steps,
                elapsed_s=elapsed,
                transitions_per_s=steps * n / elapsed,
                finite_rewards=finite,
            ),
        )
        if not finite:
            raise SystemExit(f"Nonfinite rewards. See {args.out}")


if __name__ == "__main__":
    main()
