import argparse
import importlib
import math
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest.mock import patch

import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from main import SHOW_VISION_RANGES


# Load an experiment checkpoint and handle the checkpoint layout if necessary
def load_experiment_checkpoint(checkpoint_path, experiment_patch):
    from benchmarl.experiment import Experiment

    checkpoint_path = Path(checkpoint_path).resolve()
    if checkpoint_path.parent.name != "checkpoints":
        staged_experiment = Path(experiment_patch["save_folder"]) / "checkpoint-layout"
        staged_checkpoints = staged_experiment / "checkpoints"
        staged_checkpoints.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint_path.parent / "config.pkl", staged_experiment / "config.pkl")
        staged_checkpoint = staged_checkpoints / checkpoint_path.name
        staged_checkpoint.symlink_to(checkpoint_path)
        checkpoint_path = staged_checkpoint

    with patch("pathlib.WindowsPath", PureWindowsPath):
        return Experiment.reload_from_file(
            str(checkpoint_path), experiment_patch=experiment_patch
        )

# Add command-line options for the environment
def add_environment_options(parser):
    options = (
        ("spawn-interval", int, "Steps between prey spawns; 0 disables spawning"),
        ("spawn-radius", float, "Maximum spawn offset from a parent prey"),
        ("init-prey", int, "Initial number of prey"),
        ("max-steps", int, "Maximum steps per episode"),
        ("arena", float, "Arena half-width"),
        ("vision-radius", float, "Predator vision radius"),
        ("prey-vision-radius", float, "Prey vision radius"),
        ("predator-speed", float, "Predator maximum speed"),
        ("prey-speed", float, "Prey maximum speed"),
        ("reward-mode", str, "Environment reward mode (eq1 or eq2)"),
        ("n-min", int, "Sustainability prey threshold"),
        ("lam", float, "Low-population penalty"),
        ("alpha", float, "Catch reward scale for eq2"),
        ("p-ext", float, "Extinction penalty"),
    )
    for name, value_type, help_text in options:
        parser.add_argument(f"--{name}", type=value_type, default=None, help=help_text)

# Generate the playback task configuration based on saved config and command-line arguments
def playback_task_config(saved_config, args):
    config = dict(saved_config)
    keys = (
        "spawn_interval", "spawn_radius", "init_prey", "max_steps", "arena",
        "vision_radius", "prey_vision_radius", "predator_speed", "prey_speed",
        "reward_mode", "n_min", "lam", "alpha", "p_ext",
    )
    for key in keys:
        value = getattr(args, key, None)
        if value is not None:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"--{key.replace('_', '-')} must be finite")
            config[key] = value
    for key in (
        "spawn_interval", "spawn_radius", "vision_radius", "prey_vision_radius",
        "predator_speed", "prey_speed", "lam", "p_ext",
    ):
        if key in config and config[key] < 0:
            raise ValueError(f"--{key.replace('_', '-')} must be non-negative")
    if config.get("arena", 1) <= 0 or config.get("max_steps", 1) <= 0:
        raise ValueError("--arena and --max-steps must be positive")
    max_prey = config.get("max_prey", 10)
    if not 0 <= config.get("init_prey", 5) <= max_prey:
        raise ValueError("--init-prey must be between zero and the checkpoint's max-prey")
    if not 0 <= config.get("n_min", 0) <= max_prey:
        raise ValueError("--n-min must be between zero and the checkpoint's max-prey")
    if config.get("reward_mode", "eq1") not in ("eq1", "eq2"):
        raise ValueError("--reward-mode must be eq1 or eq2")
    if config.get("reward_mode") == "eq2" and not 0 < config.get("alpha", 0.3) < 1:
        raise ValueError("--alpha must be between zero and one for eq2")
    return config

# Print any environment overrides compared to the saved configuration
def print_environment_overrides(saved_config, config):
    overrides = {key: value for key, value in config.items() if saved_config.get(key) != value}
    if overrides:
        print("Playback environment overrides: " + ", ".join(
            f"{key}={value}" for key, value in overrides.items()
        ))

# Resolve a given path, expanding user and handling relative paths
def _resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (Path(__file__).resolve().parent / path).resolve()

# Import the necessary training modules for MAPPO and IPPO, and set up DIAL in the main module context
def _import_training_modules():
    mappo = importlib.import_module("train_mappo_benchmarl")
    ippo = importlib.import_module("train_ippo_benchmarl")
    dial = importlib.import_module("train_mappo_dial_sustain")
    for name in ("PredatorPreyTask", "DIALPolicyModel", "DIALModelConfig"):
        setattr(sys.modules["__main__"], name, getattr(dial, name))
    return mappo, ippo, dial

# Read the run configuration from the checkpoint's associated config.pkl file
def _read_run_config(checkpoint_path: Path):
    config_path = checkpoint_path.parent.parent / "config.pkl"
    if not config_path.is_file():
        config_path = checkpoint_path.parent / "config.pkl"
    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment config not found beside checkpoint: {config_path}")
    with patch("pathlib.PosixPath", PurePosixPath), patch("pathlib.WindowsPath", PureWindowsPath):
        with config_path.open("rb") as config_file:
            objects = [pickle.load(config_file) for _ in range(8)]
    return {
        "task": objects[0],
        "task_config": objects[1],
        "algorithm_config": objects[2],
        "model_config": objects[3],
    }

# Determine the kind of checkpoint based on the run configuration
def _checkpoint_kind(run_config) -> str:
    task = run_config["task"]
    task_config = run_config["task_config"]
    algorithm = type(run_config["algorithm_config"]).__name__.lower()
    model = type(run_config["model_config"]).__name__.lower()
    if "dial" in task.name.lower() or "dial" in model:
        if task_config.get("reward_profile") == "greedy":
            return "MAPPO-DIAL greedy"
        return "MAPPO-DIAL sustainability"
    if "ippo" in algorithm:
        return "IPPO"
    if task_config.get("reward_profile") == "sustainable":
        return "MAPPO sustainability"
    return "MAPPO"

# Find the most recent checkpoint file under the given folder, considering both direct and "checkpoints" subfolder locations
def _find_checkpoint(folder: Path) -> Path:
    if not folder.is_dir():
        raise FileNotFoundError(f"Checkpoint folder not found: {folder}")
    checkpoints = [
        path for path in folder.rglob("checkpoint_*.pt")
        if path.is_file() and (path.parent == folder or path.parent.name == "checkpoints")
    ]
    if not checkpoints:
        raise FileNotFoundError(f"No BenchMARL checkpoints found under {folder}")
    return max(checkpoints, key=lambda path: path.stat().st_mtime).resolve()

# Parse command-line arguments for checkpoint playback
def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Specific checkpoint file to play")
    source.add_argument(
        "--folder", "--run-folder", dest="folder", type=Path,
        default=Path("saved_policies"),
        help="Search this folder recursively; defaults to saved_policies and selects its newest checkpoint",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frame-delay", type=float, default=0.05)
    add_environment_options(parser)
    return parser.parse_args()

# Main function to play back a checkpoint in the environment
def main():
    args = _parse_args()
    if args.frame_delay < 0:
        raise ValueError("--frame-delay must be non-negative")

    checkpoint_path = (
        _resolve_path(args.checkpoint)
        if args.checkpoint
        else _find_checkpoint(_resolve_path(args.folder))
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    _import_training_modules()
    run_config = _read_run_config(checkpoint_path)
    kind = _checkpoint_kind(run_config)
    temporary_output = tempfile.TemporaryDirectory(prefix="benchmarl-playback-")
    experiment = None
    env = None
    try:
        experiment = load_experiment_checkpoint(
            checkpoint_path, {"save_folder": temporary_output.name}
        )
        saved_config = experiment.task.config
        task_config = playback_task_config(saved_config, args)
        if "DIAL" in kind:
            task_config["penalty_pretrain_frames"] = 0
            task_config["penalty_ramp_frames"] = 0
        experiment.task.config = task_config
        print_environment_overrides(saved_config, task_config)

        env_factory = experiment.task.get_env_fun(
            num_envs=1,
            continuous_actions=True,
            seed=args.seed,
            device=experiment.config.sampling_device,
        )
        env = env_factory()
        if hasattr(env.scenario, "show_vision_ranges"):
            env.scenario.show_vision_ranges = SHOW_VISION_RANGES

        group = "predators"
        current = env.reset()
        episode = 1
        episode_return = 0.0
        episode_steps = 0
        env.render()
        window = env.viewer.window

        from pyglet.event import EVENT_HANDLED

        def request_window_close():
            window.has_exit = True
            return EVENT_HANDLED

        window.on_close = request_window_close
        print(f"Playing {kind} checkpoint: {checkpoint_path}")
        print("Close the simulation window to stop playback.")

        while not window.has_exit:
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                policy_output = experiment.group_policies[group](current)
            transition = env.step(policy_output)
            episode_steps += 1
            episode_return += transition.get(("next", group, "reward"))[0, 0, 0].item()
            env.render()
            if window.has_exit:
                break

            if transition.get(("next", "done")).any().item():
                print(f"episode={episode} steps={episode_steps} return={episode_return:.2f}")
                episode += 1
                episode_return = 0.0
                episode_steps = 0
                current = env.reset()
            else:
                current = TensorDict(
                    {group: {"observation": transition.get(("next", group, "observation"))}},
                    batch_size=[1],
                )
            time.sleep(args.frame_delay)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            try:
                if experiment is not None:
                    experiment.close()
            finally:
                temporary_output.cleanup()


if __name__ == "__main__":
    main()