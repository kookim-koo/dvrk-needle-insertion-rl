"""Evaluate matched Session A controllers on the calibrated Isaac PSM."""

import argparse
import json
import os
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from cloud.session_b.check_psm import add_task_arguments, open_task
from cloud.session_b.convert_psm import OUTPUT, launch_isaac
from common.scenario import load_scenario
from common.task_spec import RandomizationSpec, SessionCDSpec, TaskSpec
from evaluation.evaluate import evaluate
from light_env.liver_table import LiverTable

METRICS = ["full_success", "target_error_mm", "damage_mm", "time_s"]


def write_csv(rows: pd.DataFrame, path: Path) -> None:
    """Publish a completed CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    rows.to_csv(temp, index=False)
    temp.replace(path)


def evaluate_profiles(
    args: argparse.Namespace,
    controller: str,
    config: dict,
    profiles: tuple[str, ...],
    *,
    app_running: bool = False,
    randomize: bool = False,
    liver_table: LiverTable | None = None,
) -> pd.DataFrame:
    """Evaluate one controller under matched seeds on the calibrated Isaac task.

    Pass ``app_running=True`` inside ``launch_isaac()`` to publish results before the app
    closes; closing the app may end the process.
    """
    n, seed, scenario = (config[key] for key in ("num_envs", "seed", "scenario"))
    randomization = liver_table or (RandomizationSpec() if randomize else None)
    reset_options = {"randomization": randomization} if randomization is not None else {}
    with open_task(
        args, num_envs=n, seed=seed, scenario=scenario, app_running=app_running, **reset_options
    ) as task:
        from isaac_task.needle_task import EvaluationAdapter

        factory = EvaluationAdapter(task).factory
        geometry = load_scenario(scenario)
        return pd.concat(
            [
                evaluate(
                    controller,
                    geometry,
                    TaskSpec(),
                    config["evaluation"]["episodes"],
                    n,
                    seed,
                    device=task.device,
                    retract=config["retract"],
                    env_factory=factory,
                    imaging=profile,
                    randomize=randomize,
                    **({"liver_table": liver_table} if liver_table is not None else {}),
                )
                for profile in profiles
            ],
            ignore_index=True,
        )


def comparison(light: pd.DataFrame, isaac: pd.DataFrame, drive_error_mm: float) -> pd.DataFrame:
    """Pair seed-weighted means and attach the settled tip tracking error in mm."""
    keys = ["controller", "imaging"]

    def means(rows: pd.DataFrame, simulator: str) -> pd.DataFrame:
        by_seed = rows.groupby([*keys, "seed"])[METRICS].mean()
        return by_seed.groupby(level=keys).mean().add_prefix(f"{simulator}_")

    table = means(light, "light").join(means(isaac, "isaac")).reset_index()
    return table.assign(isaac_drive_tracking_error_mm=drive_error_mm)


def main(argv: list[str] | None = None) -> None:
    """Write matched episode CSVs plus Markdown and CSV comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_task_arguments(parser, OUTPUT)
    parser.add_argument(
        "--light", type=Path, default=os.environ.get("LIGHT_OUT", "outputs/batch13")
    )
    parser.add_argument("--policy", type=Path, nargs="+", action="extend")
    parser.add_argument("--check", type=Path, default=OUTPUT / "check_psm.json")
    args = parser.parse_args(argv)
    matrix = SessionCDSpec()
    jobs = [f"{combo}_{matrix.imaging[0]}" for combo in matrix.combos]
    policies = args.policy or [args.light / job / f"{job}_seed0/policy.pt" for job in jobs]
    baseline_root = args.light / policies[0].parent.name.rsplit("_seed", 1)[0]
    if not baseline_root.is_dir():
        baseline_root = args.light
    runs = {name: (name, baseline_root / name) for name in ("oracle", "pid_kalman")}
    for policy in policies:
        name = policy.parent.name
        if not policy.is_file() or name in runs:
            parser.error(f"Missing checkpoint or duplicate run directory: {policy}")
        runs[name] = (f"policy:{policy.resolve()}", policy.parent)

    check = json.loads(args.check.read_text())
    if not check["passed"]:
        raise SystemExit(f"PSM check failed. See {args.check}")
    config = yaml.safe_load(Path("training/configs/ppo_mlp.yaml").read_text())
    light_rows, isaac_rows = [], []
    launched = False
    with ExitStack() as stack:
        for (combo, (controller, light_dir)), imaging in product(
            runs.items(), matrix.evaluation_profiles
        ):
            relative = Path("evaluations") / "retract" / f"{imaging}_train.csv"
            light = pd.read_csv(light_dir / relative)
            path = args.out / combo / relative
            if not path.is_file():
                if not launched:
                    stack.enter_context(launch_isaac())
                    launched = True
                settings = config
                if controller.startswith("policy:"):
                    source = Path(controller.removeprefix("policy:")).with_name("config.yaml")
                    settings = yaml.safe_load(source.read_text())
                scenario = settings["scenario"]
                batches = []
                for seed, episodes in light.groupby("seed"):
                    n = min(len(episodes), settings["evaluation"]["num_envs"])
                    # TODO(T-28): verify on cloud: recreate DirectRLEnv within one Sim app.
                    with open_task(
                        args, num_envs=n, seed=int(seed), scenario=scenario, app_running=True
                    ) as task:
                        from isaac_task.needle_task import EvaluationAdapter

                        batches.append(
                            evaluate(
                                controller,
                                load_scenario(scenario),
                                TaskSpec(),
                                len(episodes),
                                n,
                                int(seed),
                                device=task.device,
                                retract=True,
                                env_factory=EvaluationAdapter(task).factory,
                                imaging=imaging,
                            )
                        )
                rows = pd.concat(batches, ignore_index=True)
                rows["controller"] = light["controller"].iloc[0]
                rows["training_imaging"] = light["training_imaging"].iloc[0]
                write_csv(rows.assign(simulator="isaac")[list(light.columns) + ["simulator"]], path)
            light_rows.append(light)
            isaac_rows.append(pd.read_csv(path))
        # Publish before Isaac closes: closing the app may end the process.
        table = comparison(
            pd.concat(light_rows), pd.concat(isaac_rows), check["target_tip"]["mean_error_mm"]
        )
        write_csv(table, args.out / "comparison.csv")
        cells = [table.columns, ["---"] * len(table.columns), *table.round(4).values]
        markdown = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in cells)
        (args.out / "comparison.md").write_text(markdown + "\n")


if __name__ == "__main__":
    main()
