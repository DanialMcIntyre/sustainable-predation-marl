"""
Train the custom predator-prey VMAS scenario with BenchMARL MAPPO.

Place this file beside main.py (the file defining Scenario).
Install dependencies with:
    pip install benchmarl torchrl vmas matplotlib

This uses BenchMARL for collection, MAPPO, GAE, PPO optimization, and
checkpointing. The custom VMAS Scenario remains the source of environment
dynamics and rewards.
"""

import argparse
import json
import pickle
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchrl.data import Composite, Unbounded
from torchrl.envs import VmasEnv

from benchmarl.algorithms import MappoConfig
from benchmarl.algorithms.mappo import Mappo
from benchmarl.environments import TaskClass
from benchmarl.experiment import ExperimentConfig
from benchmarl.models.mlp import Mlp, MlpConfig
from torchrl.modules import MLP, MultiAgentMLP

from main import DEFAULT_EPISODE_STEPS, Scenario
from benchmarl_stats import ApproachPenaltyCallback, CentralStateCallback, DistanceShapingCallback, EpisodeStatsCallback
from benchmarl_convergence import EpisodeConvergenceCallback, TrainingConverged
from benchmarl_resume import (
    DatedExperiment,
    ResumeStateCallback,
    TrainingInterrupted,
    register_existing_checkpoints,
    resolve_resume_checkpoint,
)

# Aligned MAPPO class for normalizing advantages and handling terminated flags
class AlignedMappo(Mappo):
    def process_batch(self, group, batch):
        done = batch.get(("next", "done"), None)
        if done is not None:
            batch.set(
                ("next", group, "terminated"),
                done.unsqueeze(-1).expand(*batch.get(group).shape, 1),
            )
        batch = super().process_batch(group, batch)
        key = (group, "advantage")
        advantage = batch.get(key)
        dimensions = tuple(range(advantage.ndim - 2))
        mean = advantage.mean(dim=dimensions, keepdim=True)
        std = advantage.std(dim=dimensions, unbiased=False, keepdim=True)
        batch.set(key, (advantage - mean) / (std + 1e-8))
        return batch


# Aligned MAPPO configuration class for normalizing advantages and handling terminated flags
@dataclass
class AlignedMappoConfig(MappoConfig):
    @staticmethod
    def associated_class():
        return AlignedMappo

# Central critic network for the MAPPO algorithm
class CentralCritic(Mlp):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mlp = MLP(
            in_features=self.input_features,
            out_features=self.n_agents,
            device=self.device,
            num_cells=kwargs["num_cells"],
            layer_class=kwargs["layer_class"],
            activation_class=kwargs["activation_class"],
            activation_kwargs=kwargs["activation_kwargs"],
            norm_class=kwargs["norm_class"],
            norm_kwargs=kwargs["norm_kwargs"],
        )

    def _forward(self, tensordict):
        inputs = torch.cat(
            [torch.flatten(tensordict.get(key), start_dim=-self.num_feature_dims) for key in self.in_keys],
            dim=-1,
        )
        tensordict.set(self.out_key, self.mlp(inputs).unsqueeze(-1))
        return tensordict


# Configuration class for the central critic network
@dataclass
class CentralCriticConfig(MlpConfig):
    @staticmethod
    def associated_class():
        return CentralCritic

# Actor network for the MAPPO algorithm
class Actor(Mlp):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        action_size = self.output_features // 2
        self.mlp = MultiAgentMLP(
            n_agent_inputs=self.input_features,
            n_agent_outputs=action_size,
            n_agents=self.n_agents,
            centralised=False,
            share_params=self.share_params,
            device=self.device,
            num_cells=kwargs["num_cells"],
            layer_class=kwargs["layer_class"],
            activation_class=kwargs["activation_class"],
            activation_kwargs=kwargs["activation_kwargs"],
            norm_class=kwargs["norm_class"],
            norm_kwargs=kwargs["norm_kwargs"],
        )
        self.log_standard_deviation = torch.nn.Parameter(
            torch.zeros(1 if self.share_params else self.n_agents, action_size, device=self.device)
        )

    def _forward(self, tensordict):
        inputs = torch.cat(
            [torch.flatten(tensordict.get(key), start_dim=-self.num_feature_dims) for key in self.in_keys],
            dim=-1,
        )
        mean = self.mlp(inputs)
        log_std = self.log_standard_deviation.expand_as(mean)
        tensordict.set(self.out_key, torch.cat((mean, log_std), dim=-1))
        return tensordict


# Configuration class for the actor network
@dataclass
class ActorConfig(MlpConfig):
    @staticmethod
    def associated_class():
        return Actor


for _checkpoint_class in (
    AlignedMappo,
    AlignedMappoConfig,
    CentralCritic,
    CentralCriticConfig,
    Actor,
    ActorConfig,
):
    _checkpoint_class.__module__ = "train_mappo_benchmarl"
sys.modules.setdefault("benchmarl_mappo", sys.modules[__name__])
sys.modules.setdefault("train_mappo_benchmarl", sys.modules[__name__])

# Custom task class for the predator-prey environment within the VMAS framework
def __getattr__(name):
    if name.startswith("Legacy"):
        replacement = globals().get(name[len("Legacy"):])
        if replacement is not None:
            return replacement
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# BenchMARL task class for the predator-prey scenario
class PredatorPreyTask(TaskClass):
    """BenchMARL adapter for the user's custom VMAS predator-prey scenario."""

    def __init__(self, config):
        super().__init__(name="predator_prey", config=config)

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        if not continuous_actions:
            raise ValueError("PredatorPreyTask only supports continuous actions.")

        cfg = dict(self.config)
        max_steps = int(cfg.pop("max_steps"))
        n_predators = int(cfg.pop("n_predators", 3))

        # These are passed to Scenario.make_world through VMAS.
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
            "critical_catch_penalty": bool(cfg.pop("critical_catch_penalty", False)),
            "penalty_pretrain_frames": int(cfg.pop("penalty_pretrain_frames", 0)),
            "penalty_ramp_frames": int(cfg.pop("penalty_ramp_frames", 0)),
            "spawn_interval": int(cfg.pop("spawn_interval", 50)),
            "spawn_radius": float(cfg.pop("spawn_radius", 0.15)),
            "show_vision_ranges": False,
        }

        def make_env():
            # VmasEnv accepts a VMAS BaseScenario instance as its scenario.
            return VmasEnv(
                scenario=Scenario(),
                num_envs=num_envs,
                continuous_actions=True,
                max_steps=max_steps,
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
        if self.config.get("critic_state", "observations") == "observations":
            return None
        state_size = 4 * int(self.config.get("n_predators", 3)) + 5 * int(self.config.get("max_prey", 10))
        return Composite({"state": Unbounded(shape=(state_size,), device=env.device)})

    def action_spec(self, env):
        return env.full_action_spec_unbatched

    def action_mask_spec(self, env):
        return None

    @staticmethod
    def env_name():
        # BenchMARL's task class uses the VMAS environment family.
        return "vmas"

# Define training parameters
def parse_args(sustainable=False):
    p = argparse.ArgumentParser(description="Train sustainable MAPPO without DIAL." if sustainable else __doc__)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coefficient", type=float, default=0.2)
    p.add_argument("--entropy-coefficient", type=float, default=0.02)
    p.add_argument("--value-coefficient", type=float, default=0.25)
    p.add_argument("--distance-shaping-coefficient", type=float, default=0.25)
    p.add_argument("--actor-hidden-size", type=int, default=128)
    p.add_argument("--actor-distribution", choices=("legacy", "benchmarl"), default="legacy")
    p.add_argument("--critic-state", choices=("full", "observations"), default="full")
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=DEFAULT_EPISODE_STEPS)
    p.add_argument("--max-iters", type=int, default=1_000_000,
                   help="Safety ceiling; training stops earlier when convergence criteria pass")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-folder", default="mappo_runs")
    p.add_argument("--checkpoint-interval", type=int, default=None,
                   help="Checkpoint interval in frames (default: 50 updates; 0 disables)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the newest checkpoint in --save-folder")
    p.add_argument("--resume-from", default=None,
                   help="Resume from an explicit BenchMARL checkpoint path")
    p.add_argument("--stats-interval", type=int, default=100,
                   help="Print cumulative episode statistics every N updates")
    p.add_argument("--convergence-window", type=int, default=200)
    p.add_argument("--convergence-tolerance", type=float, default=0.02)
    p.add_argument("--convergence-patience", type=int, default=8)
    p.add_argument("--min-episodes", type=int, default=2000)
    p.add_argument("--target-catches", type=float, default=5.0)
    p.add_argument("--max-extinction-rate", type=float, default=1.0)

    # Environment parameters retained from main.py / the existing IPPO script.
    p.add_argument("--n-predators", type=int, default=3)
    p.add_argument("--max-prey", type=int, default=10)
    p.add_argument("--init-prey", type=int, default=5)
    p.add_argument("--predator-speed", type=float, default=1.0)
    p.add_argument("--predator-radius", type=float, default=0.06)
    p.add_argument("--vision-radius", type=float, default=0.6)
    p.add_argument("--prey-speed", type=float, default=1.3)
    p.add_argument("--prey-radius", type=float, default=0.04)
    p.add_argument("--prey-vision-radius", type=float, default=0.5)
    p.add_argument("--arena", type=float, default=1.5)

    p.add_argument("--reward-mode", choices=("eq1", "eq2"), default="eq1")
    p.add_argument("--n-min", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--p-ext", type=float, default=0.0)
    p.add_argument("--spawn-interval", type=int, default=50)
    p.add_argument("--spawn-radius", type=float, default=0.15)
    if sustainable:
        p.add_argument("--pretrain-frames", type=int, default=0)
        p.add_argument("--penalty-ramp-frames", type=int, default=0)

    p.add_argument(
        "--share-policy-params",
        action="store_true",
        help="Share one actor across predators. Default: separate actor parameters.",
    )
    p.add_argument(
        "--share-critic-params",
        action="store_true",
        help="Share critic parameters across predator value outputs.",
    )
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    if sustainable:
        p.set_defaults(save_folder="mappo_sustain_runs", n_min=2, lam=0.05,
                       p_ext=20.0, distance_shaping_coefficient=0.05,
                       max_extinction_rate=0.05)
    return p.parse_args()

# Align the checkpoint interval to the nearest multiple of frames per batch
def align_frame_interval(interval, frames_per_batch):
    if interval < 0:
        raise ValueError("checkpoint-interval must be non-negative")
    if interval == 0:
        return 0
    return ((interval + frames_per_batch - 1) // frames_per_batch) * frames_per_batch

# Validate the architecture of a resumed checkpoint against the current configuration
def validate_resume_architecture(checkpoint, task_config, model_config, critic_model_config, algorithm_config, experiment_config):
    config_path = checkpoint.parent.parent / "config.pkl"
    with config_path.open("rb") as config_file:
        pickle.load(config_file)
        saved_task = pickle.load(config_file)
        saved_algorithm = pickle.load(config_file)
        saved_model = pickle.load(config_file)
        pickle.load(config_file)
        saved_experiment = pickle.load(config_file)
        saved_critic_model = pickle.load(config_file)
    mismatches = []
    if (saved_task.get("reward_profile") == "sustainable") != (task_config.get("reward_profile") == "sustainable"):
        raise ValueError("Checkpoint reward profile does not match this trainer; use the matching trainer or start a new run.")
    for key in ("n_predators", "max_prey"):
        if saved_task.get(key) != task_config[key]:
            mismatches.append(f"--{key.replace('_', '-')} {saved_task.get(key)}")
    saved_critic_state = saved_task.get("critic_state", "observations")
    if saved_critic_state != task_config["critic_state"]:
        mismatches.append(f"--critic-state {saved_critic_state}")
    if list(saved_model.num_cells) != list(model_config.num_cells):
        mismatches.append(f"--actor-hidden-size {saved_model.num_cells[0]}")
    if type(saved_model) is not type(model_config):
        distribution = "legacy" if isinstance(saved_model, ActorConfig) else "benchmarl"
        mismatches.append(f"--actor-distribution {distribution}")
    if type(saved_critic_model) is not type(critic_model_config) and saved_critic_state == task_config["critic_state"]:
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

# Validate the command-line arguments for the training run
def validate_args(args, sustainable):
    if args.num_envs < 1 or args.rollout_steps < 1 or args.max_steps < 1:
        raise ValueError("num-envs, rollout-steps, and max-steps must be positive")
    if args.minibatches < 1 or args.update_epochs < 1 or args.max_iters < 1 or args.stats_interval < 1:
        raise ValueError("minibatches, update-epochs, and max-iters must be positive")
    if args.actor_hidden_size < 1 or args.cpu_threads < 1:
        raise ValueError("actor-hidden-size and cpu-threads must be positive")
    if args.learning_rate <= 0 or min(args.clip_coefficient, args.entropy_coefficient, args.value_coefficient, args.distance_shaping_coefficient) < 0:
        raise ValueError("Learning rate must be positive and PPO coefficients non-negative")
    if args.convergence_window < 2 or args.convergence_patience < 1 or args.min_episodes < 1:
        raise ValueError("convergence-window must be >= 2; patience and min-episodes must be positive")
    if args.convergence_tolerance <= 0 or args.target_catches < 0:
        raise ValueError("convergence-tolerance must be positive and target-catches non-negative")
    if not 0 <= args.max_extinction_rate <= 1:
        raise ValueError("max-extinction-rate must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if sustainable and (args.pretrain_frames < 0 or args.penalty_ramp_frames < 0):
        raise ValueError("pretrain-frames and penalty-ramp-frames must be non-negative")

# Seed the training environment for reproducibility
def seed_training(seed, cpu_threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Build the task configuration dictionary for the predator-prey environment
def build_task_config(args, sustainable):
    config = {
        "max_steps": args.max_steps,
        "critic_state": args.critic_state,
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
    if sustainable:
        config.update({
            "reward_profile": "sustainable",
            "critical_catch_penalty": True,
            "penalty_pretrain_frames": args.pretrain_frames,
            "penalty_ramp_frames": args.penalty_ramp_frames,
        })
    return config

# Build the algorithm and model configurations for MAPPO training
def build_algorithm_and_models(args):
    algorithm_config = AlignedMappoConfig(**vars(MappoConfig.get_from_yaml()))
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
    if args.critic_state == "full" and not args.share_critic_params:
        critic_model_config = CentralCriticConfig(**vars(critic_model_config))
    return algorithm_config, model_config, critic_model_config

# Build the experiment configuration for MAPPO training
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
        checkpoint_interval = 50 * frames_per_batch
    config.checkpoint_interval = align_frame_interval(checkpoint_interval, frames_per_batch)
    if config.checkpoint_interval != checkpoint_interval:
        print(
            f"Aligning checkpoint interval from {checkpoint_interval:,} to "
            f"{config.checkpoint_interval:,} frames "
            f"({frames_per_batch:,} frames per batch)."
        )
    config.checkpoint_at_end = True
    return config, frames_per_batch

# Prepare the resume state for continuing training from a checkpoint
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
        print(f"Resuming MAPPO from checkpoint: {checkpoint}")
    experiment_config.save_folder = str(save_folder)
    return checkpoint

# Build the callback functions for monitoring training progress and convergence
def build_callbacks(args, sustainable):
    stats_callback = EpisodeStatsCallback("MAPPO", interval=args.stats_interval)
    shaping_callback = (
        ApproachPenaltyCallback(args.distance_shaping_coefficient)
        if sustainable
        else DistanceShapingCallback(args.distance_shaping_coefficient, args.gamma)
    )
    state_callbacks = [CentralStateCallback()] if args.critic_state == "full" else []
    convergence_callback = EpisodeConvergenceCallback(
        stats_callback=stats_callback,
        label="MAPPO",
        window_episodes=args.convergence_window,
        min_episodes=args.min_episodes,
        tolerance=args.convergence_tolerance,
        patience=args.convergence_patience,
        target_catches=args.target_catches,
        max_extinction_rate=args.max_extinction_rate,
    )
    resume_callback = ResumeStateCallback(stats_callback, convergence_callback)
    callbacks = [stats_callback, shaping_callback, *state_callbacks, convergence_callback, resume_callback]
    return stats_callback, convergence_callback, resume_callback, callbacks

# Run the experiment and handle convergence or interruption events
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

# Save the training summary to a JSON file, including convergence and interruption status
def save_training_summary(args, experiment, convergence_callback, converged, interrupted, sustainable):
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
            "reward_profile": "sustainable" if sustainable else "greedy",
            "distance_shaping_coefficient": args.distance_shaping_coefficient,
            "critical_catch_penalty": sustainable,
            "penalty_pretrain_frames": args.pretrain_frames if sustainable else 0,
            "penalty_ramp_frames": args.penalty_ramp_frames if sustainable else 0,
        },
    })
    if interrupted:
        summary["stop_reason"] = "interrupted; checkpoint saved"
        summary["interrupted"] = True
    summary_path = Path(experiment.folder_name) / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(f"[convergence][MAPPO] {summary.get('stop_reason', 'completed')}; summary: {summary_path}")

# Main entry point for running the MAPPO training experiment
def main(sustainable=False):
    args = parse_args(sustainable=sustainable)
    validate_args(args, sustainable)
    seed_training(args.seed, args.cpu_threads)

    task_config = build_task_config(args, sustainable)
    task = PredatorPreyTask(task_config)
    algorithm_config, model_config, critic_model_config = build_algorithm_and_models(args)
    experiment_config, frames_per_batch = build_experiment_config(args)
    resume_checkpoint = prepare_resume(
        args,
        task_config,
        model_config,
        critic_model_config,
        algorithm_config,
        experiment_config,
    )
    stats_callback, convergence_callback, resume_callback, callbacks = build_callbacks(
        args, sustainable
    )
    run_label = "mappo_sustain" if sustainable else "mappo"
    experiment = DatedExperiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=args.seed,
        config=experiment_config,
        callbacks=callbacks,
        run_label=run_label,
    )
    if resume_checkpoint is not None:
        register_existing_checkpoints(experiment, resume_checkpoint)

    print("Starting BenchMARL MAPPO on custom predator-prey VMAS scenario")
    print(f"  Device: {args.device}")
    print(f"  Environments: {args.num_envs}")
    print(f"  Frames per batch: {args.num_envs * args.rollout_steps}")
    print(f"  Policy parameter sharing: {args.share_policy_params}")
    print(f"  Critic input: {args.critic_state}")
    print(f"  Reward: {args.reward_mode}; spawn interval: {args.spawn_interval}")
    if sustainable:
        print(f"  Sustainable training enabled")
        print(f"  Sustainability: critical catch penalty, threshold={args.n_min}, extinction penalty={args.p_ext}")
    print(
        f"  Convergence: {args.convergence_window}-episode windows, "
        f"{args.convergence_patience} stable checks after {args.min_episodes} episodes"
    )
    converged, interrupted = run_experiment(experiment, resume_callback)

    if converged or interrupted:
        stats_callback._record_stats(experiment.n_iters_performed)
        stats_callback.write_artifacts()
    save_training_summary(
        args, experiment, convergence_callback, converged, interrupted, sustainable
    )


if __name__ == "__main__":
    main()
