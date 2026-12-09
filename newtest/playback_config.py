import math
from pathlib import PurePosixPath
from unittest.mock import patch


def load_experiment_checkpoint(checkpoint_path, experiment_patch):
    from benchmarl.experiment import Experiment

    with patch("pathlib.PosixPath", PurePosixPath):
        return Experiment.reload_from_file(
            str(checkpoint_path),
            experiment_patch=experiment_patch,
        )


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
    for key in ("spawn_interval", "spawn_radius", "vision_radius", "prey_vision_radius", "predator_speed", "prey_speed", "lam", "p_ext"):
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


def print_environment_overrides(saved_config, config):
    overrides = {key: value for key, value in config.items() if saved_config.get(key) != value}
    if overrides:
        print("Playback environment overrides: " + ", ".join(
            f"{key}={value}" for key, value in overrides.items()
        ))