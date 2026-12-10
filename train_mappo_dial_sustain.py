"""Train MAPPO with differentiable inter-agent communication (DIAL-style messages).

Install dependencies with:
    pip install benchmarl torchrl vmas numpy matplotlib
"""

import argparse
import json
import pickle
import random
import sys
import time
from collections import deque
from dataclasses import MISSING, dataclass
from pathlib import Path
from typing import Sequence, Type

import numpy as np
import torch
from torch import nn
from torchrl.data import Composite, Unbounded
from torchrl.envs import VmasEnv

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import TaskClass
from benchmarl.experiment import ExperimentConfig
from benchmarl.models.common import Model, ModelConfig
from benchmarl.models.mlp import MlpConfig
from tensordict import TensorDictBase

from main import DEFAULT_EPISODE_STEPS, Scenario
from train_mappo_benchmarl import AlignedMappoConfig, CentralCriticConfig
from train_mappo_benchmarl import align_frame_interval
from benchmarl_stats import ApproachPenaltyCallback, CentralStateCallback, DistanceShapingCallback, EpisodeStatsCallback
from benchmarl_convergence import TrainingConverged
from benchmarl_resume import (
    DatedExperiment,
    ResumeStateCallback,
    TrainingInterrupted,
    register_existing_checkpoints,
    resolve_resume_checkpoint,
)
from benchmarl.experiment import Callback

# Helper functions for building MLPs and applying message gating
def _mlp(input_size: int, output_size: int, hidden_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    )

# DIAL policy model for local actors with differentiable inter-agent communication
def _apply_message_gating(
    messages: torch.Tensor,
    observations: torch.Tensor,
    n_agents: int,
    gating_mode: str,
) -> torch.Tensor:
    if gating_mode == "none":
        return messages
    if gating_mode != "visible-prey":
        raise ValueError(f"Unknown message gating mode: {gating_mode}")

    # Each agent observation is [own pos/vel, teammate pos/vel, prey slots, population].
    prey_start = 4 * n_agents
    prey_features = observations[..., prey_start:-1]
    if prey_features.shape[-1] == 0 or prey_features.shape[-1] % 5 != 0:
        raise ValueError("Observation does not contain the expected prey visibility features.")
    visible = prey_features.reshape(*prey_features.shape[:-1], -1, 5)[..., 4]
    sender_sees_prey = visible.gt(0).any(dim=-1).unsqueeze(-1)
    return messages * sender_sees_prey.to(dtype=messages.dtype)

# DIAL policy model class definition
class DIALPolicyModel(Model):
    """Local actor with differentiable messages pooled from other agents."""

    def __init__(
        self,
        hidden_size: int,
        message_size: int,
        message_gating: str = "none",
        actor_distribution: str = "benchmarl",
        **kwargs,
    ):
        input_spec = kwargs.pop("input_spec")
        output_spec = kwargs.pop("output_spec")
        agent_group = kwargs.pop("agent_group")
        input_has_agent_dim = kwargs.pop("input_has_agent_dim")
        n_agents = kwargs.pop("n_agents")
        centralised = kwargs.pop("centralised")
        share_params = kwargs.pop("share_params")
        device = kwargs.pop("device")
        action_spec = kwargs.pop("action_spec")
        model_index = kwargs.pop("model_index")
        is_critic = kwargs.pop("is_critic")
        if kwargs:
            raise TypeError(f"Unexpected DIAL model arguments: {sorted(kwargs)}")
        if not input_has_agent_dim or centralised:
            raise ValueError("DIAL actors require decentralized inputs with an agent dimension.")
        if len(input_spec.keys(True, True)) != 1:
            raise ValueError("DIAL actor expects one observation tensor per agent group.")

        super().__init__(
            input_spec=input_spec,
            output_spec=output_spec,
            agent_group=agent_group,
            input_has_agent_dim=input_has_agent_dim,
            n_agents=n_agents,
            centralised=centralised,
            share_params=share_params,
            device=device,
            action_spec=action_spec,
            model_index=model_index,
            is_critic=is_critic,
        )
        if hidden_size <= 0 or message_size <= 0:
            raise ValueError("DIAL hidden and message sizes must be positive.")
        if message_gating not in {"none", "visible-prey"}:
            raise ValueError("message_gating must be 'none' or 'visible-prey'.")

        self.hidden_size = hidden_size
        self.message_size = message_size
        self.message_gating = message_gating
        self.observation_size = sum(
            int(torch.tensor(spec.shape[1:]).prod().item())
            for spec in input_spec.values(True, True)
        )
        self.output_size = int(output_spec[self.out_key].shape[-1])
        self.actor_distribution = actor_distribution
        if actor_distribution not in {"legacy", "benchmarl"}:
            raise ValueError("Invalid actor distribution")
        head_size = self.output_size // 2 if actor_distribution == "legacy" else self.output_size
        if actor_distribution == "legacy":
            self.log_standard_deviation = nn.Parameter(
                torch.zeros(1 if share_params else n_agents, head_size, device=device)
            )

        if share_params:
            self.message_encoder = _mlp(self.observation_size, message_size, hidden_size)
            self.policy_heads = _mlp(
                self.observation_size + message_size, head_size, hidden_size
            )
        else:
            self.message_encoders = nn.ModuleList(
                [_mlp(self.observation_size, message_size, hidden_size) for _ in range(n_agents)]
            )
            self.policy_heads = nn.ModuleList(
                [
                    _mlp(self.observation_size + message_size, head_size, hidden_size)
                    for _ in range(n_agents)
                ]
            )
        self.to(device)

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        observations = torch.cat(
            [
                tensordict.get(key).flatten(start_dim=-1)
                for key in self.in_keys
            ],
            dim=-1,
        )
        if observations.shape[-2] != self.n_agents:
            raise ValueError(
                f"Expected {self.n_agents} agent observations, got {observations.shape[-2]}"
            )

        if self.share_params:
            messages = torch.tanh(self.message_encoder(observations))
        else:
            messages = torch.stack(
                [self.message_encoders[index](observations[..., index, :])
                 for index in range(self.n_agents)],
                dim=-2,
            ).tanh()
        messages = _apply_message_gating(
            messages, observations, self.n_agents, self.message_gating
        )

        # Each receiver gets the mean message from every other predator.
        if self.n_agents > 1:
            received = (messages.sum(dim=-2, keepdim=True) - messages) / (self.n_agents - 1)
        else:
            received = torch.zeros_like(messages)

        receiver_input = torch.cat([observations, received], dim=-1)
        if self.share_params:
            logits = self.policy_heads(receiver_input)
        else:
            logits = torch.stack(
                [self.policy_heads[index](receiver_input[..., index, :])
                 for index in range(self.n_agents)],
                dim=-2,
            )
        if self.actor_distribution == "legacy":
            logits = torch.cat((logits, self.log_standard_deviation.expand_as(logits)), dim=-1)
        tensordict.set(self.out_key, logits)
        return tensordict


# Configuration class for the DIAL model, specifying hidden sizes, message sizes, and gating mechanisms
@dataclass
class DIALModelConfig(ModelConfig):
    hidden_size: int = 128
    message_size: int = 16
    message_gating: str = "none"
    actor_distribution: str = "benchmarl"

    def __getattr__(self, name):
        if name == "message_gating":
            return "none"
        if name == "actor_distribution":
            return "benchmarl"
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    @staticmethod
    def associated_class() -> Type[Model]:
        return DIALPolicyModel

# Custom task class for the predator-prey environment with DIAL communication
class PredatorPreyTask(TaskClass):
    """BenchMARL task adapter for the custom predator-prey VMAS scenario."""

    def __init__(self, config):
        super().__init__(name="predator_prey_dial", config=config)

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
            "n_min": int(cfg.pop("n_min", 2)),
            "lam": float(cfg.pop("lam", 0.05)),
            "alpha": float(cfg.pop("alpha", 0.3)),
            "p_ext": float(cfg.pop("p_ext", 20.0)),
            "critical_catch_penalty": bool(cfg.pop("critical_catch_penalty", False)),
            "spawn_interval": int(cfg.pop("spawn_interval", 50)),
            "spawn_radius": float(cfg.pop("spawn_radius", 0.15)),
            "penalty_pretrain_frames": int(cfg.pop("penalty_pretrain_frames", 0)),
            "penalty_ramp_frames": int(cfg.pop("penalty_ramp_frames", 0)),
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
        spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            if "info" in spec[group]:
                del spec[(group, "info")]
        return spec

    def info_spec(self, env):
        spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            del spec[(group, "observation")]
        return spec if any("info" in spec[group] for group in self.group_map(env)) else None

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
        return "vmas"

# Convergence callback for DIAL algorithm with sustainability considerations
class DIALConvergenceCallback(Callback):
    def __init__(
        self,
        stats_callback,
        window_episodes,
        min_episodes,
        tolerance,
        patience,
        target_catches,
        max_extinction_rate,
    ):
        super().__init__()
        self.stats_callback = stats_callback
        self.window_episodes = window_episodes
        self.min_episodes = min_episodes
        self.tolerance = tolerance
        self.patience = patience
        self.target_catches = target_catches
        self.max_extinction_rate = max_extinction_rate
        self.episodes = deque(maxlen=window_episodes * 2)
        self.completed_episodes = 0
        self.checked_windows = 0
        self.stable_checks = 0
        self.converged = False
        self.history = []

    def on_batch_collected(self, batch):
        new_episodes = self.stats_callback._new_episodes
        self.episodes.extend(new_episodes)
        self.completed_episodes += len(new_episodes)

    def on_train_end(self, training_td, group):
        available_windows = self.completed_episodes // self.window_episodes
        if (
            available_windows <= self.checked_windows
            or available_windows < 2
            or self.completed_episodes < self.min_episodes
        ):
            return

        self.checked_windows = available_windows
        previous = list(self.episodes)[:self.window_episodes]
        current = list(self.episodes)[self.window_episodes:]
        if len(previous) != self.window_episodes or len(current) != self.window_episodes:
            return

        previous_means = [
            sum(episode[index] for episode in previous) / self.window_episodes
            for index in range(4)
        ]
        current_means = [
            sum(episode[index] for episode in current) / self.window_episodes
            for index in range(4)
        ]
        changes = [
            abs(now - before) / max(1.0, abs(now), abs(before))
            for before, now in zip(previous_means, current_means)
        ]
        max_change = max(changes)
        performance_gate = (
            current_means[1] >= self.target_catches
            and current_means[3] <= self.max_extinction_rate
        )
        self.stable_checks = (
            self.stable_checks + 1
            if max_change <= self.tolerance and performance_gate
            else 0
        )
        self.converged = self.stable_checks >= self.patience
        self.history.append({
            "episodes": self.checked_windows * self.window_episodes,
            "mean_return": current_means[0],
            "mean_catches": current_means[1],
            "mean_population_ratio": current_means[2],
            "extinction_rate": current_means[3],
            "max_normalized_change": max_change,
            "performance_gate": performance_gate,
            "stable_checks": self.stable_checks,
            "converged": self.converged,
        })
        print(
            f"[convergence][MAPPO-DIAL] episodes={self.checked_windows * self.window_episodes} "
            f"change={max_change:.4f} stable={self.stable_checks}/{self.patience} "
            f"performance_gate={performance_gate}"
        )

        if self.converged:
            self.experiment.collector.update_policy_weights_()
            self.experiment.n_iters_performed += 1
            self.experiment._save_experiment()
            raise TrainingConverged("DIAL convergence criteria satisfied")

    def summary(self, safety_limit_reached=False):
        return {
            "algorithm": "MAPPO-DIAL",
            "converged": self.converged,
            "stop_reason": (
                "converged"
                if self.converged
                else "maximum safety iterations reached"
                if safety_limit_reached
                else "training stopped before convergence"
            ),
            "completed_episodes": self.completed_episodes,
            "stable_checks": self.stable_checks,
            "convergence": {
                "window_episodes": self.window_episodes,
                "minimum_episodes": self.min_episodes,
                "tolerance": self.tolerance,
                "patience": self.patience,
                "target_catches_per_episode": self.target_catches,
                "maximum_extinction_rate": self.max_extinction_rate,
            },
            "history": self.history,
        }


# Keep checkpoint-pickled classes importable when this file was launched as a script.
for _checkpoint_class in (
    DIALPolicyModel,
    DIALModelConfig,
    PredatorPreyTask,
    DIALConvergenceCallback,
):
    _checkpoint_class.__module__ = "train_mappo_dial"
sys.modules.setdefault("train_mappo_dial", sys.modules[__name__])

# Define training parameters
def parse_args(greedy=False):
    parser = argparse.ArgumentParser(description=("Train greedy catch-only MAPPO-DIAL." if greedy else __doc__))
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coefficient", type=float, default=0.2)
    parser.add_argument("--entropy-coefficient", type=float, default=0.02)
    parser.add_argument("--value-coefficient", type=float, default=0.25)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--distance-shaping-coefficient", type=float, default=0.05,
                    help=("MAPPO distance-shaping coefficient" if greedy else
                        "Approach reward coefficient; the signal is negative at two or fewer prey"))
    parser.add_argument("--critic-state", choices=("full", "observations"), default="full")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_EPISODE_STEPS)
    parser.add_argument(
        "--max-iters",
        type=int,
        default=1_000_000,
        help="Safety ceiling; training stops earlier when convergence criteria pass.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-folder", default="mappo_dial_runs")
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                        help="Checkpoint interval in frames (default: 50 updates; 0 disables)")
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
    if not greedy:
        parser.add_argument("--max-extinction-rate", type=float, default=0.05)
    parser.add_argument("--message-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--actor-distribution", choices=("legacy", "benchmarl"), default="legacy")
    parser.add_argument(
        "--message-gating",
        choices=("none", "visible-prey"),
        default="none",
        help="Gate each sender's message unless it sees prey; default broadcasts every step.",
    )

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

    if not greedy:
        parser.add_argument("--reward-mode", choices=("eq1", "eq2"), default="eq1")
        parser.add_argument("--n-min", type=int, default=2)
        parser.add_argument("--lam", type=float, default=0.05)
        parser.add_argument("--alpha", type=float, default=0.3)
        parser.add_argument("--p-ext", type=float, default=20.0)
    parser.add_argument("--spawn-interval", type=int, default=50)
    parser.add_argument("--spawn-radius", type=float, default=0.15)
    if not greedy:
        parser.add_argument(
            "--pretrain-frames",
            type=int,
            default=0,
            help="Frames before low-population and extinction penalties; the two-prey catch penalty remains active.",
        )
        parser.add_argument(
            "--penalty-ramp-frames",
            type=int,
            default=0,
            help="Frames to linearly ramp penalties after pretraining; default: disabled.",
        )
    parser.add_argument("--share-policy-params", action="store_true")
    parser.add_argument("--share-critic-params", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    if greedy:
        parser.set_defaults(
            save_folder="mappo_dial_greedy_runs", reward_mode="eq1", n_min=0,
            lam=0.0, alpha=0.3, p_ext=0.0, distance_shaping_coefficient=0.25,
            pretrain_frames=0, penalty_ramp_frames=0, max_extinction_rate=1.0,
        )
    return parser.parse_args()

# Validate the architecture of a resumed checkpoint against the current run's configuration
def validate_resume_architecture(checkpoint, task, policy, critic, algorithm, experiment, greedy=False):
    with (checkpoint.parent.parent / "config.pkl").open("rb") as config_file:
        pickle.load(config_file)
        saved_task = pickle.load(config_file)
        saved_algorithm = pickle.load(config_file)
        saved_policy = pickle.load(config_file)
        pickle.load(config_file)
        saved_experiment = pickle.load(config_file)
        saved_critic = pickle.load(config_file)
    mismatches = []
    saved_greedy = saved_task.get("reward_profile") == "greedy"
    if saved_greedy != greedy:
        raise ValueError("Checkpoint reward profile does not match this trainer; start a new run or use the matching trainer.")
    for key in ("n_predators", "max_prey"):
        if saved_task.get(key) != task.config[key]:
            mismatches.append(f"--{key.replace('_', '-')} {saved_task.get(key)}")
    saved_critic_state = saved_task.get("critic_state", "observations")
    if saved_critic_state != task.config["critic_state"]:
        mismatches.append(f"--critic-state {saved_critic_state}")
    for key in ("hidden_size", "message_size", "message_gating", "actor_distribution"):
        if getattr(saved_policy, key) != getattr(policy, key):
            mismatches.append(f"--{key.replace('_', '-')} {getattr(saved_policy, key)}")
    if type(saved_critic) is not type(critic) and saved_critic_state == task.config["critic_state"]:
        mismatches.append("matching critic architecture")
    if saved_algorithm.share_param_critic != algorithm.share_param_critic:
        mismatches.append("matching --share-critic-params setting")
    if saved_experiment.share_policy_params != experiment.share_policy_params:
        mismatches.append("matching --share-policy-params setting")
    if mismatches:
        raise ValueError(
            "Checkpoint architecture does not match this run. Resume with "
            + ", ".join(mismatches)
            + ", or start a new run without --resume. Existing run was not modified."
        )

# Main entry point for running the DIAL training experiment with sustainability considerations
def main(greedy=False):
    args = parse_args(greedy=greedy)
    if greedy and (args.reward_mode != "eq1" or args.n_min != 0 or args.lam != 0 or args.p_ext != 0 or args.pretrain_frames != 0 or args.penalty_ramp_frames != 0):
        raise ValueError("Greedy DIAL requires eq1 with sustainability thresholds, penalties and schedules disabled.")
    if min(args.num_envs, args.rollout_steps, args.max_steps, args.max_iters,
           args.update_epochs, args.minibatches, args.message_size, args.hidden_size,
           args.stats_interval, args.cpu_threads) <= 0:
        raise ValueError("Environment, PPO, and DIAL dimensions/counts must be positive")
    if args.learning_rate <= 0 or min(args.clip_coefficient, args.entropy_coefficient, args.value_coefficient, args.distance_shaping_coefficient) < 0:
        raise ValueError("Learning rate must be positive and PPO coefficients non-negative")
    if not 0 <= args.n_min <= args.max_prey:
        raise ValueError("n-min must be between zero and max-prey")
    if args.lam < 0 or args.p_ext < 0:
        raise ValueError("lam and p-ext must be non-negative")
    if args.pretrain_frames < 0 or args.penalty_ramp_frames < 0:
        raise ValueError("pretrain-frames and penalty-ramp-frames must be non-negative")
    if args.convergence_window < 2 or args.convergence_patience < 1 or args.min_episodes < 1:
        raise ValueError("convergence-window must be >= 2; patience and min-episodes must be positive")
    if args.convergence_tolerance <= 0 or args.target_catches < 0:
        raise ValueError("convergence-tolerance must be positive and target-catches non-negative")
    if not 0 <= args.max_extinction_rate <= 1:
        raise ValueError("max-extinction-rate must be between 0 and 1")
    if args.reward_mode == "eq2" and not 0 < args.alpha < 1:
        raise ValueError("alpha must be between 0 and 1 for eq2")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    task = PredatorPreyTask({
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
        "critical_catch_penalty": not greedy,
        "reward_profile": "greedy" if greedy else "sustainable",
        "spawn_interval": args.spawn_interval,
        "spawn_radius": args.spawn_radius,
        "penalty_pretrain_frames": args.pretrain_frames,
        "penalty_ramp_frames": args.penalty_ramp_frames,
    })

    algorithm_config = AlignedMappoConfig(**vars(MappoConfig.get_from_yaml()))
    algorithm_config.lmbda = args.gae_lambda
    algorithm_config.share_param_critic = args.share_critic_params
    algorithm_config.clip_epsilon = args.clip_coefficient
    algorithm_config.entropy_coef = args.entropy_coefficient
    algorithm_config.critic_coef = args.value_coefficient
    if args.actor_distribution == "legacy":
        algorithm_config.scale_mapping = "exp"
    policy_config = DIALModelConfig(
        hidden_size=args.hidden_size,
        message_size=args.message_size,
        message_gating=args.message_gating,
        actor_distribution=args.actor_distribution,
    )
    critic_config = MlpConfig.get_from_yaml()
    if args.critic_state == "full" and not args.share_critic_params:
        critic_config = CentralCriticConfig(**vars(critic_config))

    experiment_config = ExperimentConfig.get_from_yaml()
    frames_per_batch = args.num_envs * args.rollout_steps
    experiment_config.train_device = args.device
    experiment_config.sampling_device = args.device
    experiment_config.buffer_device = args.device
    experiment_config.share_policy_params = args.share_policy_params
    experiment_config.gamma = args.gamma
    experiment_config.lr = args.learning_rate
    experiment_config.adam_eps = 1e-5
    experiment_config.clip_grad_norm = True
    experiment_config.clip_grad_val = 0.5
    experiment_config.max_n_iters = args.max_iters
    experiment_config.max_n_frames = None
    experiment_config.on_policy_collected_frames_per_batch = frames_per_batch
    experiment_config.on_policy_n_envs_per_worker = args.num_envs
    experiment_config.on_policy_n_minibatch_iters = args.update_epochs
    experiment_config.on_policy_minibatch_size = max(
        1, (frames_per_batch + args.minibatches - 1) // args.minibatches
    )
    experiment_config.evaluation = False
    experiment_config.evaluation_interval = 40_960
    experiment_config.loggers = []
    experiment_config.create_json = False
    checkpoint_interval = args.checkpoint_interval
    if checkpoint_interval is None:
        checkpoint_interval = 50 * frames_per_batch
    experiment_config.checkpoint_interval = align_frame_interval(
        checkpoint_interval, frames_per_batch
    )
    if experiment_config.checkpoint_interval != checkpoint_interval:
        print(
            f"Aligning checkpoint interval from {checkpoint_interval:,} to "
            f"{experiment_config.checkpoint_interval:,} frames "
            f"({frames_per_batch:,} frames per batch)."
        )
    experiment_config.checkpoint_at_end = True
    save_folder = Path(args.save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    resume_checkpoint = resolve_resume_checkpoint(
        save_folder, args.resume, args.resume_from
    )
    if resume_checkpoint is not None:
        validate_resume_architecture(
            resume_checkpoint, task, policy_config, critic_config, algorithm_config, experiment_config, greedy=greedy
        )
        save_folder = resume_checkpoint.parent.parent.parent
        experiment_config.restore_file = str(resume_checkpoint)
        print(f"Resuming MAPPO-DIAL from checkpoint: {resume_checkpoint}")
    experiment_config.save_folder = str(save_folder)

    stats_callback = EpisodeStatsCallback("MAPPO-DIAL", interval=args.stats_interval)
    shaping_callback = (
        DistanceShapingCallback(args.distance_shaping_coefficient, args.gamma)
        if greedy else ApproachPenaltyCallback(args.distance_shaping_coefficient)
    )
    state_callbacks = [CentralStateCallback()] if args.critic_state == "full" else []
    convergence_callback = DIALConvergenceCallback(
        stats_callback=stats_callback,
        window_episodes=args.convergence_window,
        min_episodes=args.min_episodes,
        tolerance=args.convergence_tolerance,
        patience=args.convergence_patience,
        target_catches=args.target_catches,
        max_extinction_rate=args.max_extinction_rate,
    )
    resume_callback = ResumeStateCallback(stats_callback, convergence_callback)
    experiment = DatedExperiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=policy_config,
        critic_model_config=critic_config,
        seed=args.seed,
        config=experiment_config,
        callbacks=[stats_callback, shaping_callback, *state_callbacks, convergence_callback, resume_callback],
        run_label="mappo_dial_greedy" if greedy else "mappo_dial_sustain",
    )
    if resume_checkpoint is not None:
        register_existing_checkpoints(experiment, resume_checkpoint)
    training_started = time.perf_counter()
    print("Starting BenchMARL MAPPO with DIAL-style differentiable communication")
    print(f"  predators: {args.n_predators}; message size: {args.message_size}")
    if greedy:
        print(f"  reward: catch-only; MAPPO distance shaping coefficient: {args.distance_shaping_coefficient:g}")
    else:
        print(f"  arena: {2 * args.arena:g} x {2 * args.arena:g}; approach reward coefficient: {args.distance_shaping_coefficient:g} (negative at two or fewer prey)")
        print("  catching prey when two remain: -1 per catch")
        print(f"  prey threshold: {args.n_min}; extinction penalty: {args.p_ext}")
        print(
            f"  reward schedule: {args.pretrain_frames:,} frames before low-population and extinction penalties, "
            f"{args.penalty_ramp_frames:,} penalty-ramp frames"
        )
    print(
        f"  convergence: {args.convergence_window}-episode windows, "
        f"{args.convergence_patience} stable checks after {args.min_episodes} episodes"
    )
    print(f"  safety ceiling: {args.max_iters:,} updates")
    print(f"  message gating: {args.message_gating}")
    print("  communication: continuous messages; sender receives gradients from other agents' policy losses")
    converged = False
    interrupted = False
    previous_signal_handlers = resume_callback.install_signal_handlers()
    try:
        experiment.run()
    except TrainingConverged:
        converged = True
    except TrainingInterrupted:
        interrupted = True
    finally:
        resume_callback.restore_signal_handlers(previous_signal_handlers)

    if converged or interrupted:
        stats_callback._record_stats(experiment.n_iters_performed)
        stats_callback.write_artifacts()
    summary = convergence_callback.summary(
        safety_limit_reached=not converged
        and experiment.n_iters_performed >= args.max_iters
    )
    summary.update({
        "training_updates": experiment.n_iters_performed,
        "environment_frames": experiment.total_frames,
        "training_seconds": time.perf_counter() - training_started,
        "message_size": args.message_size,
        "message_gating": args.message_gating,
        "arena_half_width": args.arena,
        "critical_catch_penalty": not greedy,
        "reward_profile": "greedy" if greedy else "sustainable",
        "approach_reward_coefficient": args.distance_shaping_coefficient,
        "save_folder": str(save_folder.resolve()),
    })
    if interrupted:
        summary["stop_reason"] = "interrupted; checkpoint saved"
        summary["interrupted"] = True
    summary_path = Path(experiment.folder_name) / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(f"[convergence][MAPPO-DIAL] {summary['stop_reason']}; summary: {summary_path}")


if __name__ == "__main__":
    # Give pickle a stable import path when launched as a script.
    sys.modules.setdefault("train_mappo_dial", sys.modules[__name__])
    main()
