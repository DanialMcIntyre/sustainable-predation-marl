"""Train predators with MAPPO: local actors and a centralized value critic."""

import argparse
import math
import time
from collections import deque
from pathlib import Path

import torch
from torch import nn

from main import DEFAULT_EPISODE_STEPS, Scenario
from train_ippo import ActorCritic, write_training_artifacts
from vmas import make_env


class CentralCritic(nn.Module):
    def __init__(self, state_size: int, n_agents: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, n_agents),
        )

    def forward(self, state: torch.Tensor):
        return self.network(state)


def get_central_state(env):
    """Full training-only state: all predator/prey positions, velocities, and prey alive flags."""
    predator_positions = torch.stack([agent.state.pos for agent in env.agents], dim=1)
    predator_velocities = torch.stack([agent.state.vel for agent in env.agents], dim=1)
    scenario = env.scenario
    prey_alive = scenario.alive.unsqueeze(-1).float()
    return torch.cat(
        [
            predator_positions.flatten(start_dim=1),
            predator_velocities.flatten(start_dim=1),
            scenario.prey_pos.flatten(start_dim=1),
            scenario.prey_vel.flatten(start_dim=1),
            prey_alive.flatten(start_dim=1),
        ],
        dim=-1,
    )


def get_hunt_potential(env):
    """Per-predator potential that improves as each predator approaches living prey."""
    scenario = env.scenario
    predator_positions = torch.stack([agent.state.pos for agent in env.agents], dim=1)
    distances = torch.cdist(predator_positions, scenario.prey_pos)
    distances = distances.masked_fill(~scenario.alive.unsqueeze(1), float("inf"))
    nearest_distances = distances.min(dim=-1).values
    any_prey_alive = scenario.alive.any(dim=-1, keepdim=True)
    return torch.where(any_prey_alive, -nearest_distances / scenario.arena, 0.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coefficient", type=float, default=0.2)
    parser.add_argument("--entropy-coefficient", type=float, default=0.02)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument(
        "--distance-shaping-coefficient",
        type=float,
        default=0.25,
        help="Weight for per-predator potential-based approach shaping; use 0 to disable",
    )
    parser.add_argument("--max-steps", type=int, default=DEFAULT_EPISODE_STEPS)
    parser.add_argument("--convergence-window", type=int, default=200)
    parser.add_argument("--convergence-tolerance", type=float, default=0.02)
    parser.add_argument("--convergence-patience", type=int, default=8)
    parser.add_argument("--min-episodes", type=int, default=2000)
    parser.add_argument("--target-catches", type=float, default=5.0, help="Mean catches per episode required for successful convergence")
    parser.add_argument("--max-extinction-rate", type=float, default=1.0, help="Maximum extinction rate allowed for successful convergence")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="mappo_greedy_baseline.pt")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=50, help="Save a MAPPO checkpoint every N updates")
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
    return parser.parse_args()


def main():
    args = parse_args()
    if min(
        args.num_envs,
        args.rollout_steps,
        args.update_epochs,
        args.minibatches,
        args.max_steps,
        args.convergence_window,
        args.convergence_patience,
        args.min_episodes,
        args.checkpoint_interval,
    ) <= 0:
        raise ValueError(
            "Environment, rollout, episode, epoch, minibatch, and checkpoint "
            "interval counts must be positive"
        )
    if args.max_episodes is not None and args.max_episodes <= 0:
        raise ValueError("--max-episodes must be positive when specified")
    if args.convergence_tolerance <= 0:
        raise ValueError("--convergence-tolerance must be positive")
    if args.target_catches < 0:
        raise ValueError("--target-catches must be non-negative")
    if not 0 <= args.max_extinction_rate <= 1:
        raise ValueError("--max-extinction-rate must be between 0 and 1")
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
        "distance_shaping_coefficient": args.distance_shaping_coefficient,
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
    actors = [ActorCritic(observation.shape[-1]).to(device) for observation in observations]
    actor_optimizers = [
        torch.optim.Adam(actor.parameters(), lr=args.learning_rate, eps=1e-5)
        for actor in actors
    ]
    central_state = get_central_state(env)
    critic = CentralCritic(central_state.shape[-1], env.n_agents).to(device)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.learning_rate, eps=1e-5)
    hunt_potential = get_hunt_potential(env)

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
        rollout_observations = [[] for _ in actors]
        rollout_actions = [[] for _ in actors]
        rollout_log_probabilities = [[] for _ in actors]
        rollout_states = []
        rollout_next_states = []
        rollout_rewards = []
        rollout_dones = []

        for _ in range(args.rollout_steps):
            with torch.no_grad():
                actions, log_probabilities, _ = zip(
                    *(actor.act(observation) for actor, observation in zip(actors, observations))
                )
            state = get_central_state(env)
            next_observations, rewards, dones, infos = env.step(list(actions))
            next_hunt_potential = get_hunt_potential(env)
            shaped_rewards = rewards[0].unsqueeze(-1) + args.distance_shaping_coefficient * (
                args.gamma * next_hunt_potential * (1.0 - dones.float().unsqueeze(-1))
                - hunt_potential
            )
            shaped_rewards = shaped_rewards.clamp(-1.0, 1.0)

            for agent_index in range(len(actors)):
                rollout_observations[agent_index].append(observations[agent_index])
                rollout_actions[agent_index].append(actions[agent_index])
                rollout_log_probabilities[agent_index].append(log_probabilities[agent_index])
            rollout_states.append(state)
            rollout_rewards.append(shaped_rewards)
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
                for agent_index in range(len(actors)):
                    next_observations[agent_index][index] = reset_observations[agent_index][index]
                episode_returns[index] = 0
                episode_catches[index] = 0
                episode_population_ratio[index] = 0
                episode_lengths[index] = 0

            observations = next_observations
            next_state = get_central_state(env)
            rollout_next_states.append(next_state)
            hunt_potential = get_hunt_potential(env)
            global_step += args.num_envs

        states_batch = torch.stack(rollout_states)
        next_states_batch = torch.stack(rollout_next_states)
        rewards_batch = torch.stack(rollout_rewards)
        dones_batch = torch.stack(rollout_dones)
        with torch.no_grad():
            values_batch = critic(states_batch)
            next_values_batch = critic(next_states_batch)

        advantages = torch.zeros_like(rewards_batch)
        last_advantage = torch.zeros(args.num_envs, env.n_agents, device=device)
        for step in reversed(range(args.rollout_steps)):
            nonterminal = 1.0 - dones_batch[step].unsqueeze(-1)
            delta = (
                rewards_batch[step]
                + args.gamma * next_values_batch[step] * nonterminal
                - values_batch[step]
            )
            last_advantage = delta + args.gamma * args.gae_lambda * nonterminal * last_advantage
            advantages[step] = last_advantage
        returns = advantages + values_batch

        flat_states = states_batch.reshape(-1, states_batch.shape[-1])
        flat_returns = returns.reshape(rollout_batch, env.n_agents)
        flat_advantages = advantages.reshape(rollout_batch, env.n_agents)
        flat_advantages = (flat_advantages - flat_advantages.mean(dim=0, keepdim=True)) / (
            flat_advantages.std(dim=0, unbiased=False, keepdim=True) + 1e-8
        )
        indices = torch.arange(rollout_batch, device=device)
        minibatch_size = math.ceil(rollout_batch / args.minibatches)
        policy_losses = []
        value_losses = []
        entropies = []
        approximate_kls = []

        for _ in range(args.update_epochs):
            shuffled_indices = indices[torch.randperm(rollout_batch, device=device)]
            for start in range(0, rollout_batch, minibatch_size):
                minibatch = shuffled_indices[start:start + minibatch_size]
                for agent_index, (actor, optimizer) in enumerate(zip(actors, actor_optimizers)):
                    actor_observations = torch.stack(rollout_observations[agent_index]).reshape(
                        rollout_batch, -1
                    )
                    actor_actions = torch.stack(rollout_actions[agent_index]).reshape(
                        rollout_batch, -1
                    )
                    old_log_probabilities = torch.stack(
                        rollout_log_probabilities[agent_index]
                    ).reshape(-1)
                    new_log_probabilities, entropy, _ = actor.evaluate_actions(
                        actor_observations[minibatch], actor_actions[minibatch]
                    )
                    log_ratio = new_log_probabilities - old_log_probabilities[minibatch]
                    ratio = log_ratio.exp()
                    approximate_kls.append(((ratio - 1.0) - log_ratio).mean().item())
                    agent_advantages = flat_advantages[minibatch, agent_index]
                    surrogate = ratio * agent_advantages
                    clipped_surrogate = ratio.clamp(
                        1.0 - args.clip_coefficient,
                        1.0 + args.clip_coefficient,
                    ) * agent_advantages
                    policy_loss = -torch.minimum(surrogate, clipped_surrogate).mean()
                    actor_loss = policy_loss - args.entropy_coefficient * entropy.mean()
                    optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    optimizer.step()
                    policy_losses.append(policy_loss.item())
                    entropies.append(entropy.mean().item())

                predicted_values = critic(flat_states[minibatch])
                value_loss = 0.5 * (
                    predicted_values - flat_returns[minibatch]
                ).square().mean()
                critic_optimizer.zero_grad(set_to_none=True)
                (args.value_coefficient * value_loss).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                critic_optimizer.step()
                value_losses.append(value_loss.item())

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
        shaped_reward_mean = rewards_batch.mean().item()
        shaped_reward_std = rewards_batch.std(unbiased=False).item()
        window_metrics.update({
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss": sum(value_losses) / len(value_losses),
            "entropy": sum(entropies) / len(entropies),
            "approx_kl": sum(approximate_kls) / len(approximate_kls),
            "convergence_stable_checks": stable_checks,
            "convergence_max_normalized_change": None,
            "shaped_reward_mean": shaped_reward_mean,
            "shaped_reward_std": shaped_reward_std,
        })

        available_windows = len(episode_history) // args.convergence_window
        if (
            available_windows > completed_window_count
            and available_windows >= 2
            and len(episode_history) >= args.min_episodes
            and not converged
        ):
            completed_window_count = available_windows
            window_size = args.convergence_window
            previous_window = episode_history[
                (available_windows - 2) * window_size:(available_windows - 1) * window_size
            ]
            current_window = episode_history[
                (available_windows - 1) * window_size:available_windows * window_size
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
            mean_catches_now = current_means[1]
            extinction_rate_now = current_means[3]
            performance_gate = (
                mean_catches_now >= args.target_catches
                and extinction_rate_now <= args.max_extinction_rate
            )
            previous_stable_checks = stable_checks
            stable_checks = (stable_checks + 1) if (
                max_change <= args.convergence_tolerance and performance_gate
            ) else 0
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
                    f"max change={max_change:.4f}, stable={stable_checks}/{args.convergence_patience}"
                )

        if update % args.checkpoint_interval == 0 or converged:
            checkpoint_path = Path(args.checkpoint)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "algorithm": "MAPPO",
                "observation_sizes": observation_sizes,
                "policies": [actor.state_dict() for actor in actors],
                "central_critic": critic.state_dict(),
                "central_state_size": central_state.shape[-1],
                "training_steps": global_step,
                "completed_episodes": len(episode_history),
                "converged": converged,
                "convergence": {
                    "converged": converged,
                    "stop_reason": "converged" if converged else "running",
                    "stable_checks": stable_checks,
                    "history": convergence_history,
                },
                "distance_shaping_coefficient": args.distance_shaping_coefficient,
                "configuration": run_configuration,
                "seed": args.seed,
            }, checkpoint_path)
            print(f"Periodic MAPPO checkpoint saved to {checkpoint_path} at update {update}")

        update_history.append(window_metrics)
        if update % args.log_interval == 0 or converged:
            if recent_episodes:
                mean_return = sum(item[0] for item in recent_episodes) / len(recent_episodes)
                mean_catches = sum(item[1] for item in recent_episodes) / len(recent_episodes)
                mean_population = sum(item[2] for item in recent_episodes) / len(recent_episodes)
                extinction_rate = sum(item[3] for item in recent_episodes) / len(recent_episodes)
                print(
                    f"step={global_step} update={update} return={mean_return:.2f} "
                    f"catches={mean_catches:.2f} population_ratio={mean_population:.3f} "
                    f"extinction_rate={extinction_rate:.3f} "
                    f"shaped_reward={shaped_reward_mean:.3f}±{shaped_reward_std:.3f}"
                )
            else:
                print(f"step={global_step} update={update} collecting episodes")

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
            "target_catches": args.target_catches,
            "max_extinction_rate": args.max_extinction_rate,
            "maximum_episodes": args.max_episodes,
        },
    }

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "algorithm": "MAPPO",
        "observation_sizes": observation_sizes,
        "policies": [actor.state_dict() for actor in actors],
        "central_critic": critic.state_dict(),
        "central_state_size": central_state.shape[-1],
        "training_steps": global_step,
        "completed_episodes": len(episode_history),
        "converged": converged,
        "convergence": convergence,
        "distance_shaping_coefficient": args.distance_shaping_coefficient,
        "configuration": run_configuration,
        "seed": args.seed,
    }, checkpoint_path)
    elapsed = time.perf_counter() - training_started
    print(f"Saved MAPPO actors and centralized critic to {checkpoint_path}")
    write_training_artifacts(
        checkpoint_path,
        update_history,
        episode_history,
        global_step,
        elapsed,
        convergence,
        algorithm="MAPPO",
        configuration=run_configuration,
    )


if __name__ == "__main__":
    main()
