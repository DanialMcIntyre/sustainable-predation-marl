import argparse
import csv
import math
import statistics
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from play_checkpoint import (
    _checkpoint_kind,
    _find_checkpoint,
    _import_training_modules,
    _read_run_config,
    _resolve_path,
    load_experiment_checkpoint,
    playback_task_config,
)

# Functions and utilities for comparing multiple experiment checkpoints
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folders", nargs="+", required=True, type=Path,
        help="Run folders to compare; the newest checkpoint in each folder is evaluated.",
    )
    parser.add_argument(
        "--environment-from", type=Path, default=None,
        help="Use this run folder's environment settings for every checkpoint (default: first folder).",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--output", type=Path,
        default=Path(f"checkpoint_comparison_{datetime.now():%Y%m%d_%H%M%S}.csv"),
        help="CSV output path.",
    )
    override_parser = parser.add_argument_group("shared environment overrides")
    for name, value_type, help_text in (
        ("spawn-interval", int, "Steps between prey spawns; 0 disables spawning"),
        ("spawn-radius", float, "Maximum spawn offset from a parent prey"),
        ("init-prey", int, "Initial number of prey"),
        ("max-steps", int, "Maximum steps per evaluation episode"),
        ("arena", float, "Arena half-width"),
        ("vision-radius", float, "Predator vision radius"),
        ("prey-vision-radius", float, "Prey vision radius"),
        ("predator-speed", float, "Predator maximum speed"),
        ("prey-speed", float, "Prey maximum speed"),
        ("reward-mode", str, "Environment reward mode: eq1 or eq2"),
        ("n-min", int, "Sustainability prey threshold"),
        ("lam", float, "Low-population penalty"),
        ("alpha", float, "Catch reward scale for eq2"),
        ("p-ext", float, "Extinction penalty"),
    ):
        override_parser.add_argument(f"--{name}", type=value_type, default=None, help=help_text)
    override_parser.add_argument(
        "--critical-catch-penalty", action=argparse.BooleanOptionalAction, default=None,
        help="Override the critical-catch penalty for all evaluated checkpoints.",
    )
    return parser.parse_args()


def _resolve_run(path: Path):
    path = _resolve_path(path)
    checkpoint = path.resolve() if path.is_file() else _find_checkpoint(path)
    run_config = _read_run_config(checkpoint)
    return path, checkpoint, run_config


def _evaluation_config(saved_config, args):
    namespace = SimpleNamespace(**vars(args))
    config = playback_task_config(saved_config, namespace)
    if args.critical_catch_penalty is not None:
        config["critical_catch_penalty"] = args.critical_catch_penalty
    # Evaluate the configured steady-state reward, not a training warm-up phase.
    config["penalty_pretrain_frames"] = 0
    config["penalty_ramp_frames"] = 0
    return config

# Evaluate a single checkpoint in the environment and collect episode-level results
def _evaluate_checkpoint(checkpoint, run_config, env_config, args, temp_root):
    temporary_output = tempfile.TemporaryDirectory(prefix="checkpoint-eval-", dir=temp_root)
    experiment = None
    env = None
    episode_results = []
    try:
        experiment = load_experiment_checkpoint(
            checkpoint, {"save_folder": temporary_output.name}
        )
        experiment.task.config = dict(env_config)
        group = "predators"
        for episode_index in range(args.episodes):
            seed = args.seed + episode_index
            env_factory = experiment.task.get_env_fun(
                num_envs=1,
                continuous_actions=True,
                seed=seed,
                device=args.device,
            )
            env = env_factory()
            current = env.reset()
            episode_reward = 0.0
            catches = 0.0
            population_ratio = 0.0
            episode_steps = 0
            extinct = False
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                for _ in range(env_config["max_steps"]):
                    policy_output = experiment.group_policies[group](current)
                    transition = env.step(policy_output)
                    next_group = transition.get(("next", group))
                    info = next_group.get("info")
                    episode_reward += float(next_group.get("reward")[0, 0, 0].item())
                    catches += float(info.get("step_catches")[0, 0, 0].item())
                    population_ratio += float(info.get("pop_ratio")[0, 0, 0].item())
                    episode_steps += 1
                    extinct = bool(info.get("extinct")[0, 0, 0].item() > 0.5)
                    done = bool(transition.get(("next", "done")).any().item())
                    if done:
                        break
                    current = TensorDict(
                        {group: {"observation": next_group.get("observation")}},
                        batch_size=[1],
                    )
            episode_results.append({
                "reward": episode_reward,
                "catches": catches,
                "population_ratio": population_ratio / max(episode_steps, 1),
                "steps": episode_steps,
                "extinct": float(extinct),
            })
            env.close()
            env = None
    finally:
        if env is not None:
            env.close()
        if experiment is not None:
            experiment.close()
        temporary_output.cleanup()

    def mean(key):
        return statistics.fmean(result[key] for result in episode_results)

    return {
        "checkpoint": str(checkpoint),
        "model": _checkpoint_kind(run_config),
        "episodes": len(episode_results),
        "mean_catches_per_episode": mean("catches"),
        "mean_environment_reward": mean("reward"),
        "mean_prey_population_ratio": mean("population_ratio"),
        "extinction_rate": mean("extinct"),
        "mean_episode_steps": mean("steps"),
        "std_catches_per_episode": statistics.pstdev(
            result["catches"] for result in episode_results
        ),
    }

# Rank the evaluated checkpoints based on performance metrics
def _rank(results):
    ordered = sorted(
        results,
        key=lambda result: (
            result["mean_catches_per_episode"],
            -result["extinction_rate"],
            result["mean_prey_population_ratio"],
            result["mean_environment_reward"],
        ),
        reverse=True,
    )
    for rank, result in enumerate(ordered, start=1):
        result["rank"] = rank
    return ordered

# Write the comparison results to a CSV file
def _write_csv(results, output_path):
    fields = [
        "rank", "model", "episodes", "mean_catches_per_episode",
        "std_catches_per_episode", "mean_environment_reward",
        "mean_prey_population_ratio", "extinction_rate", "mean_episode_steps",
        "checkpoint",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


# Print the comparison results in a formatted table
def _print_table(results):
    columns = (
        ("rank", "Rank"),
        ("model", "Model"),
        ("mean_catches_per_episode", "Catches/ep"),
        ("std_catches_per_episode", "Catch SD"),
        ("mean_environment_reward", "Env reward"),
        ("mean_prey_population_ratio", "Prey ratio"),
        ("extinction_rate", "Extinction"),
        ("mean_episode_steps", "Steps"),
    )
    rows = [[heading for _, heading in columns]]
    rows.extend([
        [
            str(result[key]) if isinstance(result[key], int) else
            result[key] if isinstance(result[key], str) else f"{result[key]:.3f}"
            for key, _ in columns
        ]
        for result in results
    ])
    widths = [max(len(row[column]) for row in rows) for column in range(len(columns))]
    print("\nCheckpoint comparison (ranked by catches, then survival/population):")
    print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(rows[0])))
    print("-+-".join("-" * width for width in widths))
    for row in rows[1:]:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))

# Main entry point for the script
def main():
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    _import_training_modules()
    runs = [_resolve_run(folder) for folder in args.folders]
    reference_path = args.environment_from or args.folders[0]
    _, _, reference_config = _resolve_run(reference_path)
    env_config = _evaluation_config(reference_config["task_config"], args)

    structural_keys = ("n_predators", "max_prey")
    for folder, checkpoint, run_config in runs:
        for key in structural_keys:
            if run_config["task_config"].get(key) != env_config.get(key):
                raise ValueError(
                    f"{checkpoint} has {key}={run_config['task_config'].get(key)}, "
                    f"but the shared evaluation environment uses {env_config.get(key)}. "
                    "These checkpoints have incompatible observation dimensions."
                )

    print(f"Shared evaluation environment: {env_config}")
    temp_root = tempfile.gettempdir()
    results = [
        _evaluate_checkpoint(checkpoint, run_config, env_config, args, temp_root)
        for _, checkpoint, run_config in runs
    ]
    results = _rank(results)
    _print_table(results)
    output_path = args.output.expanduser().resolve()
    _write_csv(results, output_path)
    print(f"\nWrote CSV results to {output_path}")


if __name__ == "__main__":
    main()