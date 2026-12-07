"""Shared visual playback for BenchMARL predator-prey checkpoints."""

import argparse
import importlib
import sys
import tempfile
import time
from pathlib import Path

import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.experiment import Experiment
from main import SHOW_VISION_RANGES
from playback_config import add_environment_options, playback_task_config, print_environment_overrides


def _latest_checkpoint(algorithm: str, folder: Path | None = None) -> Path:
    checkpoint_root = (folder or Path(__file__).resolve().parent / f"{algorithm.lower()}_runs").expanduser().resolve()
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(f"Checkpoint folder not found: {checkpoint_root}")
    checkpoints = [path for path in checkpoint_root.rglob("checkpoint_*.pt") if path.is_file()]
    if not checkpoints:
        raise FileNotFoundError(
            f"No {algorithm} checkpoints found under {checkpoint_root}. "
            f"Train first with train_{algorithm.lower()}_benchmarl.py."
        )
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


def _parse_args(algorithm: str):
    parser = argparse.ArgumentParser(description=f"Play a trained BenchMARL {algorithm} predator team.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint path; defaults to the most recently saved checkpoint for this algorithm.",
    )
    source.add_argument(
        "--folder",
        type=Path,
        help="Search this folder and its subfolders for the most recently saved checkpoint.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frame-delay", type=float, default=0.05)
    add_environment_options(parser)
    return parser.parse_args()


def run_playback(algorithm: str):
    args = _parse_args(algorithm)
    if args.frame_delay < 0:
        raise ValueError("--frame-delay must be non-negative")

    checkpoint_path = (args.checkpoint or _latest_checkpoint(algorithm, args.folder)).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    training_module = importlib.import_module(f"train_{algorithm.lower()}_benchmarl")
    setattr(sys.modules["__main__"], "PredatorPreyTask", training_module.PredatorPreyTask)

    temporary_output = tempfile.TemporaryDirectory(prefix="benchmarl-playback-")
    experiment = None
    env = None
    try:
        experiment = Experiment.reload_from_file(
            str(checkpoint_path), experiment_patch={"save_folder": temporary_output.name}
        )
        saved_config = experiment.task.config
        experiment.task.config = playback_task_config(saved_config, args)
        print_environment_overrides(saved_config, experiment.task.config)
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
        print(f"Playing {algorithm} checkpoint: {checkpoint_path}")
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

            done = transition.get(("next", "done")).any().item()
            if done:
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
