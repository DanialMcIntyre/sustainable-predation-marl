"""Render trained IPPO or MAPPO predators in the VMAS environment."""

import argparse
import time

import torch

from main import DEFAULT_EPISODE_STEPS, SHOW_VISION_RANGES, Scenario
from train_ippo import ActorCritic
from vmas import make_env


def parse_args(default_checkpoint="ippo_greedy_baseline.pt"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=default_checkpoint)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_EPISODE_STEPS,
                        help="Maximum environment steps per episode")
    parser.add_argument("--frame-delay", type=float, default=0.1)
    return parser.parse_args()


def main(default_checkpoint="ippo_greedy_baseline.pt"):
    args = parse_args(default_checkpoint)
    if args.frame_delay < 0:
        raise ValueError("Frame delay cannot be negative")

    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    algorithm = checkpoint.get("algorithm")
    if algorithm not in {"IPPO", "MAPPO"}:
        raise ValueError(f"{args.checkpoint} is not an IPPO or MAPPO checkpoint")

    configuration = checkpoint.get("configuration", {})
    reward_config = configuration.get("reward", {
        "reward_mode": "eq1",
        "lam": 0.0,
        "alpha": 0.3,
        "p_ext": 0.0,
        "n_min": 0,
    })
    environment_config = configuration.get("environment", {
        "spawn_interval": 0,
        "min_prey_to_spawn": 1,
    })
    scenario = Scenario()
    env = make_env(
        scenario=scenario,
        num_envs=1,
        device=device,
        continuous_actions=True,
        max_steps=args.max_steps,
        seed=args.seed,
        **reward_config,
        **environment_config,
        show_vision_ranges=SHOW_VISION_RANGES,
    )
    observations = env.reset()
    if len(checkpoint["policies"]) != env.n_agents:
        raise ValueError(
            f"Checkpoint has {len(checkpoint['policies'])} policies, "
            f"but this environment has {env.n_agents} predators"
        )

    policies = []
    for observation_size, state_dict in zip(
        checkpoint["observation_sizes"], checkpoint["policies"]
    ):
        if observation_size != observations[len(policies)].shape[-1]:
            raise ValueError("Checkpoint observation size does not match the environment")
        policy = ActorCritic(observation_size).to(device)
        policy.load_state_dict(state_dict)
        policy.eval()
        policies.append(policy)

    print(f"Loaded {algorithm} checkpoint trained for {checkpoint['training_steps']} steps.")
    print(
        "The predators are using deterministic policy actions. "
        "Close the window to stop."
    )
    env.render()
    window = env.viewer.window

    from pyglet.event import EVENT_HANDLED

    def request_window_close():
        window.has_exit = True
        return EVENT_HANDLED

    window.on_close = request_window_close

    episode = 1
    episode_return = 0.0
    episode_catches = 0.0
    step = 0
    try:
        while not window.has_exit:
            with torch.no_grad():
                actions = [policy(observation)[0].tanh() for policy, observation
                           in zip(policies, observations)]
            observations, rewards, dones, infos = env.step(actions)
            episode_return += rewards[0][0].item()
            episode_catches += infos[0]["step_catches"][0].item()
            env.render()

            if window.has_exit:
                break
            if dones[0].item():
                print(
                    f"episode={episode} steps={step + 1} "
                    f"return={episode_return:.1f} catches={episode_catches:.0f} "
                    f"extinct={bool(infos[0]['extinct'][0].item())}"
                )
                observations = env.reset_at(0)
                episode += 1
                episode_return = 0.0
                episode_catches = 0.0
                step = 0
            else:
                step += 1
            time.sleep(args.frame_delay)
    finally:
        env.viewer.close()


if __name__ == "__main__":
    main()
