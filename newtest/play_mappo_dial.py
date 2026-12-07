"""Play a saved BenchMARL MAPPO-DIAL predator-prey checkpoint.

Run from this directory, for example:
    python play_mappo_dial.py --run-folder mappo_dial_curriculum_gated
"""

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


def _resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (Path(__file__).resolve().parent / path).resolve()


def _find_checkpoint(run_folder: Path) -> Path:
    if not run_folder.is_dir():
        raise FileNotFoundError(f"Run folder not found: {run_folder}")

    checkpoints = list(run_folder.rglob("checkpoints/checkpoint_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No DIAL checkpoints found under {run_folder}. "
            "Wait for the first checkpoint or specify --checkpoint."
        )
    return max(checkpoints, key=lambda path: path.stat().st_mtime).resolve()


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-folder",
        type=Path,
        default=Path("mappo_dial_predator_prey"),
        help="Training output folder; defaults to the trainer's default folder.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Specific checkpoint file; defaults to the newest checkpoint in --run-folder.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frame-delay", type=float, default=0.05)
    add_environment_options(parser)
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.frame_delay < 0:
        raise ValueError("--frame-delay must be non-negative")

    checkpoint_path = (
        _resolve_path(args.checkpoint)
        if args.checkpoint
        else _find_checkpoint(_resolve_path(args.run_folder))
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if checkpoint_path.parent.name != "checkpoints":
        raise ValueError("Checkpoint must be inside an experiment's checkpoints folder.")
    if not (checkpoint_path.parent.parent / "config.pkl").is_file():
        raise FileNotFoundError(
            f"Experiment config not found beside checkpoint: {checkpoint_path}"
        )

    training_module = importlib.import_module("train_mappo_dial")
    for class_name in ("PredatorPreyTask", "DIALPolicyModel", "DIALModelConfig"):
        setattr(
            sys.modules["__main__"],
            class_name,
            getattr(training_module, class_name),
        )

    env = None
    experiment = None
    temporary_output = tempfile.TemporaryDirectory(prefix="mappo-dial-playback-")
    try:
        experiment = Experiment.reload_from_file(
            str(checkpoint_path),
            experiment_patch={"save_folder": temporary_output.name},
        )

        # Evaluate with the final reward, rather than restarting the training curriculum.
        task_config = playback_task_config(experiment.task.config, args)
        print_environment_overrides(experiment.task.config, task_config)
        task_config["penalty_pretrain_frames"] = 0
        task_config["penalty_ramp_frames"] = 0
        experiment.task.config = task_config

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
        print(f"Playing MAPPO-DIAL checkpoint: {checkpoint_path}")
        print("Close the simulation window to stop playback.")

        while not window.has_exit:
            with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                policy_output = experiment.group_policies[group](current)
            transition = env.step(policy_output)
            episode_steps += 1
            episode_return += (
                transition.get(("next", group, "reward"))[0, 0, 0].item()
            )
            env.render()

            if window.has_exit:
                break

            done = transition.get(("next", "done")).any().item()
            if done:
                print(
                    f"episode={episode} steps={episode_steps} "
                    f"return={episode_return:.2f}"
                )
                episode += 1
                episode_return = 0.0
                episode_steps = 0
                current = env.reset()
            else:
                current = TensorDict(
                    {
                        group: {
                            "observation": transition.get(
                                ("next", group, "observation")
                            )
                        }
                    },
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
