"""Train independent PPO predators with a greedy catch-only objective."""

import argparse
import math
from collections import deque

import torch
from torch import nn
from torch.distributions import Normal

from main import Scenario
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
    parser.add_argument("--total-steps", type=int, default=1_000_000)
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
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="ippo_greedy_baseline.pt")
    parser.add_argument("--log-interval", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.total_steps, args.num_envs, args.rollout_steps,
           args.update_epochs, args.minibatches, args.max_steps) <= 0:
        raise ValueError("Step counts, environment count, epochs, and minibatches must be positive")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    env = make_env(
        scenario=Scenario(),
        num_envs=args.num_envs,
        device=device,
        continuous_actions=True,
        max_steps=args.max_steps,
        seed=args.seed,
        # The baseline rewards catches only; it has no sustainability shaping.
        reward_mode="eq1",
        lam=0.0,
        p_ext=0.0,
        n_min=0,
    )

    observations = env.reset()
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
    rollout_batch = args.rollout_steps * args.num_envs
    updates = math.ceil(args.total_steps / rollout_batch)
    global_step = 0

    for update in range(1, updates + 1):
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
                recent_episodes.append((
                    episode_returns[index].item(),
                    episode_catches[index].item(),
                    episode_population_ratio[index].item() / episode_lengths[index].item(),
                    float(infos[0]["extinct"][index].item()),
                ))
                reset_observations = env.reset_at(index)
                for agent_index in range(len(policies)):
                    next_observations[agent_index][index] = reset_observations[agent_index][index]
                episode_returns[index] = 0
                episode_catches[index] = 0
                episode_population_ratio[index] = 0
                episode_lengths[index] = 0

            observations = next_observations
            global_step += args.num_envs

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
                    surrogate = ratio * flat_advantages[minibatch]
                    clipped_surrogate = ratio.clamp(
                        1.0 - args.clip_coefficient,
                        1.0 + args.clip_coefficient,
                    ) * flat_advantages[minibatch]
                    policy_loss = -torch.minimum(surrogate, clipped_surrogate).mean()
                    value_loss = 0.5 * (
                        new_values - flat_returns[minibatch]
                    ).square().mean()
                    loss = (
                        policy_loss
                        + args.value_coefficient * value_loss
                        - args.entropy_coefficient * entropy.mean()
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

        if update % args.log_interval == 0 or update == updates:
            if recent_episodes:
                mean_return = sum(item[0] for item in recent_episodes) / len(recent_episodes)
                mean_catches = sum(item[1] for item in recent_episodes) / len(recent_episodes)
                mean_population = sum(item[2] for item in recent_episodes) / len(recent_episodes)
                extinction_rate = sum(item[3] for item in recent_episodes) / len(recent_episodes)
                print(
                    f"step={global_step} update={update}/{updates} "
                    f"return={mean_return:.2f} catches={mean_catches:.2f} "
                    f"population_ratio={mean_population:.3f} "
                    f"extinction_rate={extinction_rate:.3f}"
                )
            else:
                print(f"step={global_step} update={update}/{updates} collecting episodes")

    torch.save({
        "algorithm": "IPPO",
        "observation_sizes": [observation.shape[-1] for observation in env.reset()],
        "policies": [policy.state_dict() for policy in policies],
        "training_steps": global_step,
        "seed": args.seed,
    }, args.checkpoint)
    print(f"Saved independent predator policies to {args.checkpoint}")


if __name__ == "__main__":
    main()
