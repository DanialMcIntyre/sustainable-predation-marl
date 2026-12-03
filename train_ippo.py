"""Train independent PPO predators with a greedy catch-only objective."""

import argparse
import csv
import json
import math
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.distributions import Normal

from main import DEFAULT_EPISODE_STEPS, Scenario
from vmas import make_env


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_size: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.actor = nn.Linear(128, action_size)
        self.critic = nn.Linear(128, 1)
        self.log_standard_deviation = nn.Parameter(torch.zeros(action_size))

    def forward(self, observations: torch.Tensor):
        features = self.backbone(observations)
        mean = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return mean, value

    def distribution(self, mean: torch.Tensor) -> Normal:
        return Normal(mean, self.log_standard_deviation.exp().expand_as(mean))

    def act(self, observations: torch.Tensor):
        mean, value = self(observations)
        distribution = self.distribution(mean)
        raw_action = distribution.rsample()
        action = raw_action.tanh()
        log_probability = (
            distribution.log_prob(raw_action).sum(dim=-1)
            - torch.log(1.0 - action.square() + 1e-6).sum(dim=-1)
        )
        return action, log_probability, value

    def evaluate_actions(self, observations: torch.Tensor, actions: torch.Tensor):
        mean, value = self(observations)
        distribution = self.distribution(mean)
        bounded_actions = actions.clamp(-0.999999, 0.999999)
        raw_actions = torch.atanh(bounded_actions)
        log_probability = (
            distribution.log_prob(raw_actions).sum(dim=-1)
            - torch.log(1.0 - bounded_actions.square() + 1e-6).sum(dim=-1)
        )
        entropy = distribution.entropy().sum(dim=-1)
        return log_probability, entropy, value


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
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_EPISODE_STEPS,
                        help="Maximum environment steps per episode")
    parser.add_argument("--convergence-window", type=int, default=200,
                        help="Completed episodes per window when checking convergence")
    parser.add_argument("--convergence-tolerance", type=float, default=0.02,
                        help="Maximum normalized change allowed between adjacent windows")
    parser.add_argument("--convergence-patience", type=int, default=8,
                        help="Consecutive stable window comparisons required to stop")
    parser.add_argument("--min-episodes", type=int, default=2000,
                        help="Do not stop for convergence before this many episodes")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="Optional safety limit; training may stop before convergence")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="ippo_greedy_baseline.pt")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save a policy checkpoint every N training updates",
    )
    parser.add_argument("--reward-mode", choices=("eq1", "eq2"), default="eq1")
    parser.add_argument("--n-min", type=int, default=0,
                        help="Prey threshold for sustainability rewards; 0 disables it")
    parser.add_argument("--lam", type=float, default=0.0,
                        help="Eq. 1 penalty per step below the prey threshold")
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="Eq. 2 catch-reward scale below the prey threshold")
    parser.add_argument("--p-ext", type=float, default=0.0,
                        help="Penalty applied when the prey population goes extinct")
    parser.add_argument("--spawn-interval", type=int, default=50,
                        help="Steps between spawns (50 steps = 5 seconds at dt=0.1); 0 disables spawning")
    parser.add_argument("--spawn-radius", type=float, default=0.15,
                        help="Maximum per-axis offset from the randomly selected parent prey")
    parser.add_argument("--log-interval", type=int, default=10)
    return parser.parse_args()


def write_training_artifacts(
    checkpoint_path,
    update_history,
    episode_history,
    global_step,
    elapsed,
    convergence,
    algorithm="IPPO",
    configuration: dict | None = None,
):
    checkpoint_path = Path(checkpoint_path)
    output_stem = checkpoint_path.with_suffix("")
    metrics_path = output_stem.with_name(f"{output_stem.name}_training_metrics.csv")
    plot_path = output_stem.with_name(f"{output_stem.name}_training_curves.png")
    summary_path = output_stem.with_name(f"{output_stem.name}_training_summary.json")

    metric_fields = [
        "step", "update", "episodes_in_window", "mean_return", "mean_catches",
        "mean_population_ratio", "extinction_rate", "policy_loss", "value_loss",
        "entropy", "approx_kl",
        "convergence_stable_checks", "convergence_max_normalized_change",
        "shaped_reward_mean", "shaped_reward_std",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(update_history)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    plot_metrics = [
        ("mean_return", "Mean return (last 100 episodes)", "Return"),
        ("mean_catches", "Mean catches (last 100 episodes)", "Catches"),
        ("mean_population_ratio", "Mean prey population ratio", "Population ratio"),
        ("extinction_rate", "Extinction rate (last 100 episodes)", "Rate"),
        ("policy_loss", "Policy loss per update", "Loss"),
        ("value_loss", "Value loss per update", "Loss"),
    ]
    steps = [row["step"] for row in update_history]
    for axis, (key, title, ylabel) in zip(axes.flat, plot_metrics):
        values = [row[key] for row in update_history]
        valid = [(step, value) for step, value in zip(steps, values) if value is not None]
        if valid:
            axis.plot([point[0] for point in valid], [point[1] for point in valid])
        axis.set_title(title)
        axis.set_xlabel("Environment steps")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
    fig.suptitle(f"{algorithm} Greedy-Hunt Training")
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    def episode_stat(index, statistic):
        values = [episode[index] for episode in episode_history]
        if not values:
            return None
        if statistic == "mean":
            return sum(values) / len(values)
        if statistic == "std":
            mean_value = sum(values) / len(values)
            return math.sqrt(sum((value - mean_value) ** 2 for value in values) / len(values))
        return max(values)

    summary = {
        "algorithm": algorithm,
        "environment_steps": global_step,
        "completed_episodes": len(episode_history),
        "converged": convergence["converged"],
        "convergence_stop_reason": convergence["stop_reason"],
        "convergence_config": convergence["config"],
        "final_stable_checks": convergence["stable_checks"],
        "training_seconds": elapsed,
        "environment_steps_per_second": global_step / elapsed if elapsed > 0 else None,
        "episode_return_mean": episode_stat(0, "mean"),
        "episode_return_std": episode_stat(0, "std"),
        "episode_return_max": episode_stat(0, "max"),
        "catches_per_episode_mean": episode_stat(1, "mean"),
        "population_ratio_mean": episode_stat(2, "mean"),
        "extinction_rate": episode_stat(3, "mean"),
        "checkpoint": str(checkpoint_path),
        "metrics_csv": str(metrics_path),
        "training_plot": str(plot_path),
        "configuration": configuration or {},
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    print("\nTraining summary")
    print(f"  Environment steps: {global_step:,}")
    print(f"  Completed episodes: {len(episode_history)}")
    print(f"  Converged: {summary['converged']} ({summary['convergence_stop_reason']})")
    print(f"  Training time: {elapsed:.1f} seconds")
    print(f"  Throughput: {summary['environment_steps_per_second']:.1f} steps/second")
    if episode_history:
        print(f"  Mean episode return: {summary['episode_return_mean']:.2f} "
              f"(std {summary['episode_return_std']:.2f}, max {summary['episode_return_max']:.2f})")
        print(f"  Mean catches/episode: {summary['catches_per_episode_mean']:.2f}")
        print(f"  Mean population ratio: {summary['population_ratio_mean']:.3f}")
        print(f"  Extinction rate: {summary['extinction_rate']:.3f}")
    else:
        print("  No completed episodes; episode performance statistics are unavailable.")
    print(f"  Training curves: {plot_path}")
    print(f"  Detailed metrics: {metrics_path}")
    print(f"  Summary JSON: {summary_path}")


def save_checkpoint(
    checkpoint_path: Path,
    policies: list[ActorCritic],
    observation_sizes: list[int],
    global_step: int,
    update: int,
    completed_episodes: int,
    seed: int,
    converged: bool,
    convergence: dict | None = None,
    configuration: dict | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "algorithm": "IPPO",
        "observation_sizes": observation_sizes,
        "policies": [policy.state_dict() for policy in policies],
        "training_steps": global_step,
        "update": update,
        "completed_episodes": completed_episodes,
        "converged": converged,
        "seed": seed,
    }
    if configuration is not None:
        checkpoint["configuration"] = configuration
    if convergence is not None:
        checkpoint["convergence"] = convergence

    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)


def main():
    args = parse_args()
    if min(args.num_envs, args.rollout_steps, args.update_epochs, args.minibatches,
           args.max_steps, args.convergence_window, args.convergence_patience,
           args.min_episodes, args.checkpoint_interval) <= 0:
        raise ValueError(
            "Environment, rollout, episode, epoch, minibatch, and checkpoint "
            "interval counts must be positive"
        )
    if args.max_episodes is not None and args.max_episodes <= 0:
        raise ValueError("--max-episodes must be positive when specified")
    if args.convergence_tolerance <= 0:
        raise ValueError("--convergence-tolerance must be positive")
    if args.n_min < 0:
        raise ValueError("--n-min must be non-negative")
    if args.lam < 0 or args.p_ext < 0:
        raise ValueError("--lam and --p-ext must be non-negative")
    if args.reward_mode == "eq2" and not 0 < args.alpha < 1:
        raise ValueError("--alpha must be between 0 and 1")
    if args.spawn_interval < 0:
        raise ValueError("--spawn-interval must be non-negative")
    if args.spawn_radius < 0:
        raise ValueError("--spawn-radius must be non-negative")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    reward_config = {
        "reward_mode": args.reward_mode,
        "n_min": args.n_min,
        "lam": args.lam,
        "alpha": args.alpha,
        "p_ext": args.p_ext,
    }
    environment_config = {
        "spawn_interval": args.spawn_interval,
        "spawn_radius": args.spawn_radius,
    }
    run_configuration = {
        "reward": reward_config,
        "environment": environment_config,
    }
    env = make_env(
        scenario=Scenario(),
        num_envs=args.num_envs,
        device=device,
        continuous_actions=True,
        max_steps=args.max_steps,
        seed=args.seed,
        **reward_config,
        **environment_config,
    )

    observations = env.reset()
    observation_sizes = [observation.shape[-1] for observation in observations]
    policies = [
        ActorCritic(observation.shape[-1]).to(device)
        for observation in observations
    ]
    optimizers = [
        torch.optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
        for policy in policies
    ]
    episode_returns = torch.zeros(args.num_envs, device=device)
    episode_catches = torch.zeros_like(episode_returns)
    episode_population_ratio = torch.zeros_like(episode_returns)
    episode_lengths = torch.zeros_like(episode_returns)
    recent_episodes = deque(maxlen=100)
    episode_history = []
    update_history = []
    rollout_batch = args.rollout_steps * args.num_envs
    global_step = 0
    training_started = time.perf_counter()
    update = 0
    completed_window_count = 0
    stable_checks = 0
    convergence_history = []
    converged = False

    while not converged and (
        args.max_episodes is None or len(episode_history) < args.max_episodes
    ):
        update += 1
        rollout_observations = [[] for _ in policies]
        rollout_actions = [[] for _ in policies]
        rollout_log_probabilities = [[] for _ in policies]
        rollout_values = [[] for _ in policies]
        rollout_next_values = [[] for _ in policies]
        rollout_rewards = []
        rollout_dones = []

        for _ in range(args.rollout_steps):
            with torch.no_grad():
                actions, log_probabilities, values = zip(
                    *(policy.act(observation) for policy, observation
                      in zip(policies, observations))
                )
            next_observations, rewards, dones, infos = env.step(list(actions))
            with torch.no_grad():
                next_values = [
                    policy(observation)[1]
                    for policy, observation in zip(policies, next_observations)
                ]

            for agent_index in range(len(policies)):
                rollout_observations[agent_index].append(observations[agent_index])
                rollout_actions[agent_index].append(actions[agent_index])
                rollout_log_probabilities[agent_index].append(log_probabilities[agent_index])
                rollout_values[agent_index].append(values[agent_index])
                rollout_next_values[agent_index].append(next_values[agent_index])
            rollout_rewards.append(rewards[0])
            rollout_dones.append(dones.float())

            episode_returns += rewards[0]
            episode_catches += infos[0]["step_catches"]
            episode_population_ratio += infos[0]["pop_ratio"]
            episode_lengths += 1
            done_indices = dones.nonzero(as_tuple=False).flatten().tolist()
            for index in done_indices:
                episode_result = (
                    episode_returns[index].item(),
                    episode_catches[index].item(),
                    episode_population_ratio[index].item() / episode_lengths[index].item(),
                    float(infos[0]["extinct"][index].item()),
                )
                recent_episodes.append(episode_result)
                episode_history.append(episode_result)
                reset_observations = env.reset_at(index)
                for agent_index in range(len(policies)):
                    next_observations[agent_index][index] = reset_observations[agent_index][index]
                episode_returns[index] = 0
                episode_catches[index] = 0
                episode_population_ratio[index] = 0
                episode_lengths[index] = 0

            observations = next_observations
            global_step += args.num_envs

        policy_losses = []
        value_losses = []
        entropies = []
        approximate_kls = []
        for agent_index, (policy, optimizer) in enumerate(zip(policies, optimizers)):
            observations_batch = torch.stack(rollout_observations[agent_index])
            actions_batch = torch.stack(rollout_actions[agent_index])
            old_log_probabilities = torch.stack(rollout_log_probabilities[agent_index])
            values_batch = torch.stack(rollout_values[agent_index])
            next_values_batch = torch.stack(rollout_next_values[agent_index])
            rewards_batch = torch.stack(rollout_rewards)
            dones_batch = torch.stack(rollout_dones)

            advantages = torch.zeros_like(rewards_batch)
            last_advantage = torch.zeros(args.num_envs, device=device)
            for step in reversed(range(args.rollout_steps)):
                nonterminal = 1.0 - dones_batch[step]
                delta = (
                    rewards_batch[step]
                    + args.gamma * next_values_batch[step] * nonterminal
                    - values_batch[step]
                )
                last_advantage = (
                    delta
                    + args.gamma * args.gae_lambda * nonterminal * last_advantage
                )
                advantages[step] = last_advantage
            returns = advantages + values_batch

            flat_observations = observations_batch.reshape(-1, observations_batch.shape[-1])
            flat_actions = actions_batch.reshape(-1, actions_batch.shape[-1])
            flat_old_log_probabilities = old_log_probabilities.reshape(-1)
            flat_advantages = advantages.reshape(-1)
            flat_returns = returns.reshape(-1)
            flat_advantages = (flat_advantages - flat_advantages.mean()) / (
                flat_advantages.std(unbiased=False) + 1e-8
            )
            indices = torch.arange(rollout_batch, device=device)
            minibatch_size = math.ceil(rollout_batch / args.minibatches)

            for _ in range(args.update_epochs):
                shuffled_indices = indices[torch.randperm(rollout_batch, device=device)]
                for start in range(0, rollout_batch, minibatch_size):
                    minibatch = shuffled_indices[start:start + minibatch_size]
                    new_log_probabilities, entropy, new_values = policy.evaluate_actions(
                        flat_observations[minibatch], flat_actions[minibatch]
                    )
                    ratio = (new_log_probabilities - flat_old_log_probabilities[minibatch]).exp()
                    approximate_kls.append(
                        ((ratio - 1.0) - (new_log_probabilities - flat_old_log_probabilities[minibatch])).mean().item()
                    )
                    surrogate = ratio * flat_advantages[minibatch]
                    clipped_surrogate = ratio.clamp(
                        1.0 - args.clip_coefficient,
                        1.0 + args.clip_coefficient,
                    ) * flat_advantages[minibatch]
                    policy_loss = -torch.minimum(surrogate, clipped_surrogate).mean()
                    value_loss = 0.5 * (
                        new_values - flat_returns[minibatch]
                    ).square().mean()
                    policy_losses.append(policy_loss.item())
                    value_losses.append(value_loss.item())
                    entropies.append(entropy.mean().item())
                    loss = (
                        policy_loss
                        + args.value_coefficient * value_loss
                        - args.entropy_coefficient * entropy.mean()
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

        window_metrics = {
            "step": global_step,
            "update": update,
            "episodes_in_window": len(recent_episodes),
            "mean_return": None,
            "mean_catches": None,
            "mean_population_ratio": None,
            "extinction_rate": None,
        }
        if recent_episodes:
            window_metrics.update({
                "mean_return": sum(item[0] for item in recent_episodes) / len(recent_episodes),
                "mean_catches": sum(item[1] for item in recent_episodes) / len(recent_episodes),
                "mean_population_ratio": sum(item[2] for item in recent_episodes) / len(recent_episodes),
                "extinction_rate": sum(item[3] for item in recent_episodes) / len(recent_episodes),
            })
        window_metrics.update({
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss": sum(value_losses) / len(value_losses),
            "entropy": sum(entropies) / len(entropies),
            "approx_kl": sum(approximate_kls) / len(approximate_kls),
            "convergence_stable_checks": stable_checks,
            "convergence_max_normalized_change": None,
        })

        available_windows = len(episode_history) // args.convergence_window
        if (
            available_windows > completed_window_count
            and available_windows >= 2
            and len(episode_history) >= args.min_episodes
            and not converged
        ):
            # At most one stability check per PPO update, even if a rollout
            # completed several episode windows at once.
            completed_window_count = available_windows
            window_size = args.convergence_window
            previous_window = episode_history[
                (available_windows - 2) * window_size:
                (available_windows - 1) * window_size
            ]
            current_window = episode_history[
                (available_windows - 1) * window_size:
                available_windows * window_size
            ]
            previous_means = [
                sum(episode[index] for episode in previous_window) / window_size
                for index in range(4)
            ]
            current_means = [
                sum(episode[index] for episode in current_window) / window_size
                for index in range(4)
            ]
            normalized_changes = [
                abs(current - previous) / max(1.0, abs(current), abs(previous))
                for previous, current in zip(previous_means, current_means)
            ]
            max_change = max(normalized_changes)
            previous_stable_checks = stable_checks
            stable_checks = stable_checks + 1 if max_change <= args.convergence_tolerance else 0
            converged = stable_checks >= args.convergence_patience
            convergence_history.append({
                "episodes": available_windows * window_size,
                "return_change": normalized_changes[0],
                "catches_change": normalized_changes[1],
                "population_ratio_change": normalized_changes[2],
                "extinction_rate_change": normalized_changes[3],
                "max_normalized_change": max_change,
                "stable_checks": stable_checks,
                "converged": converged,
            })
            window_metrics["convergence_stable_checks"] = stable_checks
            window_metrics["convergence_max_normalized_change"] = max_change
            if stable_checks > previous_stable_checks:
                print(
                    f"convergence check at episode {available_windows * window_size}: "
                    f"max change={max_change:.4f}, stable={stable_checks}/"
                    f"{args.convergence_patience}"
                )

        update_history.append(window_metrics)

        if update % args.log_interval == 0 or converged:
            if recent_episodes:
                mean_return = sum(item[0] for item in recent_episodes) / len(recent_episodes)
                mean_catches = sum(item[1] for item in recent_episodes) / len(recent_episodes)
                mean_population = sum(item[2] for item in recent_episodes) / len(recent_episodes)
                extinction_rate = sum(item[3] for item in recent_episodes) / len(recent_episodes)
                print(
                    f"step={global_step} update={update} "
                    f"return={mean_return:.2f} catches={mean_catches:.2f} "
                    f"population_ratio={mean_population:.3f} "
                    f"extinction_rate={extinction_rate:.3f}"
                )
            else:
                print(f"step={global_step} update={update} collecting episodes")

        if update % args.checkpoint_interval == 0:
            checkpoint_path = Path(args.checkpoint)
            save_checkpoint(
                checkpoint_path,
                policies,
                observation_sizes,
                global_step,
                update,
                len(episode_history),
                args.seed,
                converged,
                configuration=run_configuration,
            )
            print(f"Periodic IPPO checkpoint saved to {checkpoint_path} at update {update}")

    stop_reason = "converged" if converged else "max_episodes reached before convergence"
    convergence = {
        "converged": converged,
        "stop_reason": stop_reason,
        "stable_checks": stable_checks,
        "history": convergence_history,
        "config": {
            "window_episodes": args.convergence_window,
            "tolerance": args.convergence_tolerance,
            "patience": args.convergence_patience,
            "minimum_episodes": args.min_episodes,
            "maximum_episodes": args.max_episodes,
        },
    }

    checkpoint_path = Path(args.checkpoint)
    save_checkpoint(
        checkpoint_path,
        policies,
        observation_sizes,
        global_step,
        update,
        len(episode_history),
        args.seed,
        converged,
        convergence,
        run_configuration,
    )
    elapsed = time.perf_counter() - training_started
    print(f"Saved independent predator policies to {checkpoint_path}")
    write_training_artifacts(
        checkpoint_path,
        update_history,
        episode_history,
        global_step,
        elapsed,
        convergence,
        configuration=run_configuration,
    )


if __name__ == "__main__":
    main()
