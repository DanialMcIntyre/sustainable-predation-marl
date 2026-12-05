"""Lightweight cumulative episode statistics for BenchMARL training runs."""

import torch
from benchmarl.experiment import Callback


class EpisodeStatsCallback(Callback):
    def __init__(self, label: str, interval: int = 100, group: str = "predators"):
        super().__init__()
        if interval <= 0:
            raise ValueError("Statistics interval must be positive")
        self.label = label
        self.interval = interval
        self.group = group
        self._episode_return = None
        self._episode_catches = None
        self._episode_population_sum = None
        self._episode_steps = None
        self._completed_episodes = 0
        self._return_sum = 0.0
        self._extinctions = 0
        self._catches_sum = 0.0
        self._population_ratio_sum = 0.0
        self._last_printed_update = 0

    def _ensure_accumulators(self, num_envs: int):
        if self._episode_return is None:
            self._episode_return = torch.zeros(num_envs)
            self._episode_catches = torch.zeros(num_envs)
            self._episode_population_sum = torch.zeros(num_envs)
            self._episode_steps = torch.zeros(num_envs)
        elif self._episode_return.numel() != num_envs:
            raise ValueError("Environment count changed during training collection")

    def on_batch_collected(self, batch):
        reward = batch.get(("next", self.group, "reward")).detach().cpu()
        done = batch.get(("next", "done")).squeeze(-1).detach().cpu()
        info = batch.get(("next", self.group, "info"))
        catches = info.get("step_catches").detach().cpu()
        population = info.get("pop_ratio").detach().cpu()
        extinct = info.get("extinct").detach().cpu()

        num_envs, rollout_steps = done.shape[:2]
        self._ensure_accumulators(num_envs)

        for step in range(rollout_steps):
            self._episode_return += reward[:, step, 0, 0]
            self._episode_catches += catches[:, step, 0, 0]
            self._episode_population_sum += population[:, step, 0, 0]
            self._episode_steps += 1

            for env_index in done[:, step].nonzero(as_tuple=False).flatten().tolist():
                self._completed_episodes += 1
                self._return_sum += self._episode_return[env_index].item()
                self._catches_sum += self._episode_catches[env_index].item()
                self._population_ratio_sum += (
                    self._episode_population_sum[env_index].item()
                    / max(1.0, self._episode_steps[env_index].item())
                )
                self._extinctions += int(extinct[env_index, step, 0, 0].item() > 0.5)
                self._episode_return[env_index] = 0
                self._episode_catches[env_index] = 0
                self._episode_population_sum[env_index] = 0
                self._episode_steps[env_index] = 0

        update = self.experiment.n_iters_performed + 1
        if update % self.interval == 0:
            self._print_stats(update)

    def on_train_end(self, training_td, group: str):
        update = self.experiment.n_iters_performed + 1
        final_update = self.experiment.config.get_max_n_iters(self.experiment.on_policy)
        if update >= final_update and self._last_printed_update != update:
            self._print_stats(update)

    def _print_stats(self, update: int):
        self._last_printed_update = update
        episodes = self._completed_episodes
        if episodes:
            average_return = f"{self._return_sum / episodes:.3f}"
            extinction_rate = f"{self._extinctions / episodes:.3f}"
            average_catches = f"{self._catches_sum / episodes:.3f}"
            average_population = f"{self._population_ratio_sum / episodes:.3f}"
        else:
            average_return = extinction_rate = average_catches = average_population = "n/a"

        ongoing_return = "n/a"
        if self._episode_return is not None:
            ongoing_return = f"{self._episode_return.mean().item():.3f}"

        print(
            f"[stats][{self.label}] update={update} "
            f"frames={self.experiment.total_frames:,} "
            f"completed_episodes={episodes} "
            f"avg_episode_reward={average_return} "
            f"extinction_rate={extinction_rate} "
            f"avg_catches_per_episode={average_catches} "
            f"avg_prey_population_ratio={average_population} "
            f"ongoing_return_per_env={ongoing_return}"
        )
