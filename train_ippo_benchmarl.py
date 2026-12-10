"""Train the custom predator-prey VMAS scenario with BenchMARL IPPO.

Place this file beside main.py (the file defining Scenario).
Install dependencies with:
    pip install benchmarl torchrl vmas numpy matplotlib

BenchMARL handles collection, IPPO, GAE, PPO optimization, and checkpointing.
The custom VMAS Scenario remains the source of environment dynamics and rewards.
"""

import argparse
import json
import pickle
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torchrl.envs import VmasEnv

from benchmarl.algorithms import IppoConfig
from benchmarl.algorithms.ippo import Ippo
from benchmarl.environments import TaskClass
from benchmarl.experiment import ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from main import DEFAULT_EPISODE_STEPS, Scenario
from train_mappo_benchmarl import ActorConfig
from benchmarl_stats import EpisodeStatsCallback
from benchmarl_convergence import EpisodeConvergenceCallback, TrainingConverged
from benchmarl_resume import (
    DatedExperiment,
    ResumeStateCallback,
    TrainingInterrupted,
    register_existing_checkpoints,
    resolve_resume_checkpoint,
)

# Aligned IPPO configuration class for normalizing advantages and handling terminated flags
@dataclass
class AlignedIppoConfig(IppoConfig):
    def get_algorithm(self, experiment):
        algorithm = super().get_algorithm(experiment)
        algorithm.process_batch = MethodType(AlignedIppoConfig.process_batch, algorithm)
        return algorithm

    def process_batch(self, group, batch):
        done = batch.get(("next", "done"), None)
        if done is not None:
            batch.set(
                ("next", group, "terminated"),
                done.unsqueeze(-1).expand(*batch.get(group).shape, 1),
            )
        batch = Ippo.process_batch(self, group, batch)
        key = (group, "advantage")
        advantage = batch.get(key)
        dimensions = tuple(range(advantage.ndim - 2))
        mean = advantage.mean(dim=dimensions, keepdim=True)
        std = advantage.std(dim=dimensions, unbiased=False, keepdim=True)
        batch.set(key, (advantage - mean) / (std + 1e-8))
        return batch

    @staticmethod
    def associated_class():
        return Ippo


AlignedIppoConfig.__module__ = "train_ippo_benchmarl"
sys.modules.setdefault("benchmarl_ippo", sys.modules[__name__])
sys.modules.setdefault("train_ippo_benchmarl", sys.modules[__name__])

# Predator-prey task class for the custom VMAS scenario
def __getattr__(name):
    if name in {"AlignedIppo", "LegacyAlignedIppo"}:
        return Ippo
    if name == "LegacyAlignedIppoConfig":
        return AlignedIppoConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Custom task class for the predator-prey environment within the VMAS framework
class PredatorPreyTask(TaskClass):

    def __init__(self, config):
        super().__init__(name="predator_prey", config=config)

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        if not continuous_actions:
            raise ValueError("PredatorPreyTask only supports continuous actions.")

        cfg = dict(self.config)
        max_steps = int(cfg.pop("max_steps"))
        n_predators = int(cfg.pop("n_predators", 3))
        scenario_kwargs = {
            "n_predators": n_predators,
            "max_prey": int(cfg.pop("max_prey", 10)),
            "init_prey": int(cfg.pop("init_prey", 5)),
            "predator_speed": float(cfg.pop("predator_speed", 1.0)),
            "predator_radius": float(cfg.pop("predator_radius", 0.06)),
            "vision_radius": float(cfg.pop("vision_radius", 0.6)),
            "prey_speed": float(cfg.pop("prey_speed", 1.3)),
            "prey_radius": float(cfg.pop("prey_radius", 0.04)),
            "prey_vision_radius": float(cfg.pop("prey_vision_radius", 0.5)),
            "arena": float(cfg.pop("arena", 1.5)),
            "reward_mode": cfg.pop("reward_mode", "eq1"),
            "n_min": int(cfg.pop("n_min", 0)),
            "lam": float(cfg.pop("lam", 0.0)),
            "alpha": float(cfg.pop("alpha", 0.3)),
            "p_ext": float(cfg.pop("p_ext", 0.0)),
            "spawn_interval": int(cfg.pop("spawn_interval", 50)),
            "spawn_radius": float(cfg.pop("spawn_radius", 0.15)),
            "show_vision_ranges": False,
        }

        def make_env():
            return VmasEnv(
                scenario=Scenario(),
                num_envs=num_envs,
                continuous_actions=True,
                max_steps=max_steps,
                seed=seed,
                device=device,
                group_map={"predators": [f"predator_{i}" for i in range(n_predators)]},
                **scenario_kwargs,
            )

        return make_env

    def supports_continuous_actions(self):
        return True

    def supports_discrete_actions(self):
        return False

    def max_steps(self, env):
        return int(self.config["max_steps"])

    def has_render(self, env):
        return False

    def group_map(self, env):
        return {"predators": list(env.agent_names)}

    def observation_spec(self, env):
        observation_spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            if "info" in observation_spec[group]:
                del observation_spec[(group, "info")]
        return observation_spec

    def info_spec(self, env):
        info_spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            del info_spec[(group, "observation")]
        for group in self.group_map(env):
            if "info" in info_spec[group]:
                return info_spec
        return None

    def state_spec(self, env):
        return None

    def action_spec(self, env):
        return env.full_action_spec_unbatched

    def action_mask_spec(self, env):
        return None

    @staticmethod
    def env_name():
        return "vmas"

# Define training parameters
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coefficient", type=float, default=0.2)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--value-coefficient", type=float, default=0.25)
    parser.add_argument("--actor-hidden-size", type=int, default=128)
    parser.add_argument("--critic-hidden-size", type=int, default=128)
    parser.add_argument("--actor-distribution", choices=("legacy", "benchmarl"), default="legacy")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_EPISODE_STEPS)
    parser.add_argument("--max-iters", type=int, default=1_000_000,
                        help="Safety ceiling; training stops earlier when convergence criteria pass")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-folder", default="ippo_runs")
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                        help="Checkpoint interval in frames (default: 10 updates; 0 disables)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the newest checkpoint in --save-folder")
    parser.add_argument("--resume-from", default=None,
                        help="Resume from an explicit BenchMARL checkpoint path")
    parser.add_argument("--stats-interval", type=int, default=100,
                        help="Record rolling episode metrics every N updates")
    parser.add_argument("--convergence-window", type=int, default=200)
    parser.add_argument("--convergence-tolerance", type=float, default=0.02)
    parser.add_argument("--convergence-patience", type=int, default=8)
    parser.add_argument("--min-episodes", type=int, default=2000)
    parser.add_argument("--target-catches", type=float, default=5.0)
    parser.add_argument("--max-extinction-rate", type=float, default=0.05)

    parser.add_argument("--n-predators", type=int, default=3)
    parser.add_argument("--max-prey", type=int, default=10)
    parser.add_argument("--init-prey", type=int, default=5)
    parser.add_argument("--predator-speed", type=float, default=1.0)
    parser.add_argument("--predator-radius", type=float, default=0.06)
    parser.add_argument("--vision-radius", type=float, default=0.6)
    parser.add_argument("--prey-speed", type=float, default=1.3)
    parser.add_argument("--prey-radius", type=float, default=0.04)
    parser.add_argument("--prey-vision-radius", type=float, default=0.5)
    parser.add_argument("--arena", type=float, default=1.5)

    parser.add_argument("--reward-mode", choices=("eq1", "eq2"), default="eq1")
    parser.add_argument("--n-min", type=int, default=0)
    parser.add_argument("--lam", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--p-ext", type=float, default=0.0)
    parser.add_argument("--spawn-interval", type=int, default=50)
    parser.add_argument("--spawn-radius", type=float, default=0.15)

    parser.add_argument(
        "--share-policy-params",
        action="store_true",
        help="Share one actor across predators. Default: separate actor parameters.",
    )
    parser.add_argument(
        "--share-critic-params",
        action="store_true",
        help="Share critic parameters across predators.",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return parser.parse_args()


def align_frame_interval(interval, frames_per_batch):
    if interval < 0:
        raise ValueError("checkpoint-interval must be non-negative")
    if interval == 0:
        return 0
    return ((interval + frames_per_batch - 1) // frames_per_batch) * frames_per_batch


def validate_resume_architecture(checkpoint, task_config, model_config, critic_model_config, algorithm_config, experiment_config):
    with (checkpoint.parent.parent / "config.pkl").open("rb") as config_file:
        pickle.load(config_file)
        saved_task = pickle.load(config_file)
        saved_algorithm = pickle.load(config_file)
        saved_model = pickle.load(config_file)
        pickle.load(config_file)
        saved_experiment = pickle.load(config_file)
        saved_critic_model = pickle.load(config_file)
    mismatches = []
    for key in ("n_predators", "max_prey"):
        if saved_task.get(key) != task_config[key]:
            mismatches.append(f"--{key.replace('_', '-')} {saved_task.get(key)}")
    if list(saved_model.num_cells) != list(model_config.num_cells):
        mismatches.append(f"--actor-hidden-size {saved_model.num_cells[0]}")
    if list(saved_critic_model.num_cells) != list(critic_model_config.num_cells):
        mismatches.append(f"--critic-hidden-size {saved_critic_model.num_cells[0]}")
    if type(saved_model) is not type(model_config):
        distribution = "legacy" if isinstance(saved_model, ActorConfig) else "benchmarl"
        mismatches.append(f"--actor-distribution {distribution}")
    if type(saved_critic_model) is not type(critic_model_config):
        mismatches.append("matching critic architecture")
    if saved_algorithm.share_param_critic != algorithm_config.share_param_critic:
        mismatches.append("matching --share-critic-params setting")
    if saved_experiment.share_policy_params != experiment_config.share_policy_params:
        mismatches.append("matching --share-policy-params setting")
    if mismatches:
        raise ValueError(
            "Checkpoint architecture does not match this run. Resume with "
            + ", ".join(mismatches)
            + ", or start a new run without --resume. Existing run was not modified."
        )

# Validate command-line arguments
def validate_args(args):
    if args.num_envs < 1 or args.rollout_steps < 1 or args.max_steps < 1:
        raise ValueError("num-envs, rollout-steps, and max-steps must be positive")
    if args.minibatches < 1 or args.update_epochs < 1 or args.max_iters < 1 or args.stats_interval < 1:
        raise ValueError("minibatches, update-epochs, and max-iters must be positive")
    if min(args.actor_hidden_size, args.critic_hidden_size, args.cpu_threads) < 1:
        raise ValueError("Network sizes and cpu-threads must be positive")
    if args.learning_rate <= 0 or min(args.clip_coefficient, args.entropy_coefficient, args.value_coefficient) < 0:
        raise ValueError("Learning rate must be positive and PPO coefficients non-negative")
    if args.convergence_window < 2 or args.convergence_patience < 1 or args.min_episodes < 1:
        raise ValueError("convergence-window must be >= 2; patience and min-episodes must be positive")
    if args.convergence_tolerance <= 0 or args.target_catches < 0:
        raise ValueError("convergence-tolerance must be positive and target-catches non-negative")
    if not 0 <= args.max_extinction_rate <= 1:
        raise ValueError("max-extinction-rate must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

# Seed the training environment and set CPU threads
def seed_training(seed, cpu_threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Build task configuration dictionary from command-line arguments
def build_task_config(args):
    return {
        "max_steps": args.max_steps,
        "n_predators": args.n_predators,
        "max_prey": args.max_prey,
        "init_prey": args.init_prey,
        "predator_speed": args.predator_speed,
        "predator_radius": args.predator_radius,
        "vision_radius": args.vision_radius,
        "prey_speed": args.prey_speed,
        "prey_radius": args.prey_radius,
        "prey_vision_radius": args.prey_vision_radius,
        "arena": args.arena,
        "reward_mode": args.reward_mode,
        "n_min": args.n_min,
        "lam": args.lam,
        "alpha": args.alpha,
        "p_ext": args.p_ext,
        "spawn_interval": args.spawn_interval,
        "spawn_radius": args.spawn_radius,
    }

# Build algorithm and model configurations from command-line arguments
def build_algorithm_and_models(args):
    algorithm_config = AlignedIppoConfig(**vars(IppoConfig.get_from_yaml()))
    algorithm_config.lmbda = args.gae_lambda
    algorithm_config.share_param_critic = args.share_critic_params
    algorithm_config.clip_epsilon = args.clip_coefficient
    algorithm_config.entropy_coef = args.entropy_coefficient
    algorithm_config.critic_coef = args.value_coefficient

    model_config = MlpConfig.get_from_yaml()
    model_config.num_cells = [args.actor_hidden_size, args.actor_hidden_size]
    if args.actor_distribution == "legacy":
        model_config = ActorConfig(**vars(model_config))
        algorithm_config.scale_mapping = "exp"

    critic_model_config = MlpConfig.get_from_yaml()
    critic_model_config.num_cells = [args.critic_hidden_size, args.critic_hidden_size]
    return algorithm_config, model_config, critic_model_config

# Build experiment configuration from command-line arguments
def build_experiment_config(args):
    config = ExperimentConfig.get_from_yaml()
    frames_per_batch = args.num_envs * args.rollout_steps
    config.train_device = args.device
    config.sampling_device = args.device
    config.share_policy_params = args.share_policy_params
    config.gamma = args.gamma
    config.lr = args.learning_rate
    config.adam_eps = 1e-5
    config.clip_grad_norm = True
    config.clip_grad_val = 0.5
    config.max_n_iters = args.max_iters
    config.max_n_frames = None
    config.on_policy_collected_frames_per_batch = frames_per_batch
    config.on_policy_n_envs_per_worker = args.num_envs
    config.on_policy_n_minibatch_iters = args.update_epochs
    config.on_policy_minibatch_size = max(
        1, (frames_per_batch + args.minibatches - 1) // args.minibatches
    )
    config.evaluation = False
    config.evaluation_interval = 40_960
    config.loggers = []
    config.create_json = False

    checkpoint_interval = args.checkpoint_interval
    if checkpoint_interval is None:
        checkpoint_interval = 10 * frames_per_batch
    config.checkpoint_interval = align_frame_interval(checkpoint_interval, frames_per_batch)
    if config.checkpoint_interval != checkpoint_interval:
        print(
            f"Aligning checkpoint interval from {checkpoint_interval:,} to "
            f"{config.checkpoint_interval:,} frames "
            f"({frames_per_batch:,} frames per batch)."
        )
    config.checkpoint_at_end = True
    return config, frames_per_batch

# Prepare for resuming training from a checkpoint if specified
def prepare_resume(args, task_config, model_config, critic_model_config, algorithm_config, experiment_config):
    save_folder = Path(args.save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    checkpoint = resolve_resume_checkpoint(save_folder, args.resume, args.resume_from)
    if checkpoint is not None:
        validate_resume_architecture(
            checkpoint,
            task_config,
            model_config,
            critic_model_config,
            algorithm_config,
            experiment_config,
        )
        save_folder = checkpoint.parent.parent.parent
        experiment_config.restore_file = str(checkpoint)
        print(f"Resuming IPPO from checkpoint: {checkpoint}")
    experiment_config.save_folder = str(save_folder)
    return checkpoint

# Build callbacks for monitoring training progress
def build_callbacks(args):
    stats_callback = EpisodeStatsCallback("IPPO", interval=args.stats_interval)
    convergence_callback = EpisodeConvergenceCallback(
        stats_callback=stats_callback,
        label="IPPO",
        window_episodes=args.convergence_window,
        min_episodes=args.min_episodes,
        tolerance=args.convergence_tolerance,
        patience=args.convergence_patience,
        target_catches=args.target_catches,
        max_extinction_rate=args.max_extinction_rate,
    )
    resume_callback = ResumeStateCallback(stats_callback, convergence_callback)
    return stats_callback, convergence_callback, resume_callback

# Run the experiment and handle training convergence or interruption
def run_experiment(experiment, resume_callback):
    previous_handlers = resume_callback.install_signal_handlers()
    converged = False
    interrupted = False
    try:
        experiment.run()
    except TrainingConverged:
        converged = True
    except TrainingInterrupted:
        interrupted = True
    finally:
        resume_callback.restore_signal_handlers(previous_handlers)
    return converged, interrupted

# Save a summary of the training progress and results
def save_training_summary(args, experiment, convergence_callback, converged, interrupted):
    summary = convergence_callback.summary(
        safety_limit_reached=not converged
        and experiment.n_iters_performed >= args.max_iters
    )
    summary.update({
        "training_updates": experiment.n_iters_performed,
        "environment_frames": experiment.total_frames,
        "seed": args.seed,
        "configuration": {
            "reward_mode": args.reward_mode,
            "n_min": args.n_min,
            "lam": args.lam,
            "alpha": args.alpha,
            "p_ext": args.p_ext,
            "spawn_interval": args.spawn_interval,
            "spawn_radius": args.spawn_radius,
        },
    })
    if interrupted:
        summary["stop_reason"] = "interrupted; checkpoint saved"
        summary["interrupted"] = True
    summary_path = Path(experiment.folder_name) / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(f"[convergence][IPPO] {summary['stop_reason']}; summary: {summary_path}")

# Main entry point for the training script
def main():
    args = parse_args()
    validate_args(args)
    seed_training(args.seed, args.cpu_threads)

    task_config = build_task_config(args)
    task = PredatorPreyTask(task_config)
    algorithm_config, model_config, critic_model_config = build_algorithm_and_models(args)
    experiment_config, frames_per_batch = build_experiment_config(args)
    resume_checkpoint = prepare_resume(
        args,
        task.config,
        model_config,
        critic_model_config,
        algorithm_config,
        experiment_config,
    )
    stats_callback, convergence_callback, resume_callback = build_callbacks(args)
    experiment = DatedExperiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=args.seed,
        config=experiment_config,
        callbacks=[stats_callback, convergence_callback, resume_callback],
        run_label="ippo",
    )
    if resume_checkpoint is not None:
        register_existing_checkpoints(experiment, resume_checkpoint)

    print("Starting BenchMARL IPPO on custom predator-prey VMAS scenario")
    print(f"  Device: {args.device}")
    print(f"  Environments: {args.num_envs}")
    print(f"  Frames per batch: {frames_per_batch}")
    print(f"  Policy parameter sharing: {args.share_policy_params}")
    print(f"  Critic parameter sharing: {args.share_critic_params}")
    print(f"  Reward: {args.reward_mode}; spawn interval: {args.spawn_interval}")
    print(
        f"  Convergence: {args.convergence_window}-episode windows, "
        f"{args.convergence_patience} stable checks after {args.min_episodes} episodes"
    )
    converged, interrupted = run_experiment(experiment, resume_callback)

    if converged or interrupted:
        stats_callback._record_stats(experiment.n_iters_performed)
        stats_callback.write_artifacts()
    save_training_summary(args, experiment, convergence_callback, converged, interrupted)


if __name__ == "__main__":
    main()
