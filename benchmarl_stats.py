import csv
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from benchmarl.experiment import Callback

# Callbacks for handling central state, distance shaping, approach penalties, and episode statistics during training
class CentralStateCallback(Callback):
    def __init__(self, group: str = "predators"):
        super().__init__()
        self.group = group

    def on_batch_collected(self, batch):
        batch.set("state", batch.get((self.group, "info", "central_state"))[..., 0, :])
        batch.set(("next", "state"), batch.get(("next", self.group, "info", "central_state"))[..., 0, :])

# Callback to apply distance shaping to rewards based on hunt potential changes
class DistanceShapingCallback(Callback):
    def __init__(self, coefficient: float, gamma: float, group: str = "predators", clamp_reward: bool = True):
        super().__init__()
        self.coefficient = coefficient
        self.gamma = gamma
        self.group = group
        self.clamp_reward = clamp_reward

    def on_batch_collected(self, batch):
        if not self.coefficient:
            return
        reward = batch.get(("next", self.group, "reward"))
        current = batch.get((self.group, "info", "hunt_potential"))
        following = batch.get(("next", self.group, "info", "hunt_potential"))
        done = batch.get(("next", "done")).unsqueeze(-2).to(reward.dtype)
        shaped = reward + self.coefficient * (self.gamma * following * (1 - done) - current)
        if self.clamp_reward:
            shaped = shaped.clamp(-1.0, 1.0)
        batch.set(("next", self.group, "reward"), shaped)

# Callback to apply approach penalties to rewards based on proximity to prey
class ApproachPenaltyCallback(Callback):
    def __init__(self, coefficient: float, group: str = "predators"):
        super().__init__()
        self.coefficient = coefficient
        self.group = group

    def on_batch_collected(self, batch):
        if not self.coefficient:
            return
        reward = batch.get(("next", self.group, "reward"))
        current = batch.get((self.group, "info", "hunt_potential"))
        following = batch.get(("next", self.group, "info", "hunt_potential"))
        prey_count = batch.get((self.group, "info", "n_alive"))
        done = batch.get(("next", "done")).unsqueeze(-2).to(reward.dtype)
        approach = self.coefficient * (following - current).clamp_min(0) * (1 - done)
        shaping = torch.where(prey_count <= 2, -approach, approach)
        batch.set(("next", self.group, "reward"), reward + shaping)


# Callback to track and report episode-level statistics during training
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
        self._new_episodes = []
        self._completed_episodes = 0
        self._recent_episodes = deque(maxlen=100)
        self._history = []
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
        self._new_episodes = []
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
                episode_result = (
                    self._episode_return[env_index].item(),
                    self._episode_catches[env_index].item(),
                    self._episode_population_sum[env_index].item()
                    / max(1.0, self._episode_steps[env_index].item()),
                    float(extinct[env_index, step, 0, 0].item() > 0.5),
                    self._episode_steps[env_index].item(),
                )
                self._new_episodes.append(episode_result)
                self._recent_episodes.append(episode_result)
                self._completed_episodes += 1
                self._episode_return[env_index] = 0
                self._episode_catches[env_index] = 0
                self._episode_population_sum[env_index] = 0
                self._episode_steps[env_index] = 0

        update = self.experiment.n_iters_performed + 1
        if update % self.interval == 0:
            self._record_stats(update)

    def on_train_end(self, training_td, group: str):
        update = self.experiment.n_iters_performed + 1
        final_update = self.experiment.config.get_max_n_iters(self.experiment.on_policy)
        if update >= final_update:
            if self._last_printed_update != update:
                self._record_stats(update)
            self.write_artifacts()

    def _record_stats(self, update: int):
        if update == self._last_printed_update:
            return
        self._last_printed_update = update
        episodes = self._completed_episodes
        window = list(self._recent_episodes)
        if window:
            average_return = sum(item[0] for item in window) / len(window)
            extinction_rate = sum(item[3] for item in window) / len(window)
            average_catches = sum(item[1] for item in window) / len(window)
            average_population = sum(item[2] for item in window) / len(window)
            average_episode_length = sum(item[4] for item in window) / len(window)
            extinction_lengths = [item[4] for item in window if item[3]]
            mean_time_to_extinction = (
                sum(extinction_lengths) / len(extinction_lengths)
                if extinction_lengths
                else None
            )
        else:
            (
                average_return,
                extinction_rate,
                average_catches,
                average_population,
                average_episode_length,
                mean_time_to_extinction,
            ) = (None,) * 6

        ongoing_return = "n/a"
        if self._episode_return is not None:
            ongoing_return = f"{self._episode_return.mean().item():.3f}"

        self._history.append({
            "update": update,
            "frames": self.experiment.total_frames,
            "completed_episodes": episodes,
            "window_episodes": len(window),
            "mean_episode_reward": average_return,
            "mean_catches_per_episode": average_catches,
            "mean_prey_population_ratio": average_population,
            "extinction_rate": extinction_rate,
            "mean_episode_length_steps": average_episode_length,
            "mean_time_to_extinction_steps": mean_time_to_extinction,
        })

        print(
            f"[stats][{self.label}] update={update} "
            f"frames={self.experiment.total_frames:,} "
            f"completed_episodes={episodes} "
            f"last_{len(window)}_episode_reward="
            f"{'n/a' if average_return is None else f'{average_return:.3f}'} "
            f"extinction_rate="
            f"{'n/a' if extinction_rate is None else f'{extinction_rate:.3f}'} "
            f"catches_per_episode="
            f"{'n/a' if average_catches is None else f'{average_catches:.3f}'} "
            f"prey_population_ratio="
            f"{'n/a' if average_population is None else f'{average_population:.3f}'} "
            f"mean_episode_length="
            f"{'n/a' if average_episode_length is None else f'{average_episode_length:.1f}'} "
            f"mean_time_to_extinction="
            f"{'n/a' if mean_time_to_extinction is None else f'{mean_time_to_extinction:.1f}'} "
            f"ongoing_return_per_env={ongoing_return}"
        )

        self._write_csv()
        self._write_plot(Path(self.experiment.folder_name) / "training_curves.png")

    def write_artifacts(self):
        if not self._history:
            return
        output_dir = Path(self.experiment.folder_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / "training_metrics.csv"
        self._write_csv(metrics_path)
        self._write_plot(output_dir / "training_curves.png")
        print(f"[stats][{self.label}] Saved training metrics to {metrics_path}")
        print(f"[stats][{self.label}] Saved training plots to {output_dir / 'training_curves.png'}")

    def _write_csv(self, path=None):
        if not self._history:
            return
        if path is None:
            path = Path(self.experiment.folder_name) / "training_metrics.csv"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=self._history[0].keys())
            writer.writeheader()
            writer.writerows(self._history)

    def _write_plot(self, path: Path):
        metrics = self._history
        updates = [row["update"] for row in metrics]
        plots = (
            ("mean_episode_reward", "Rolling mean episode reward"),
            ("mean_catches_per_episode", "Rolling catches per episode"),
            ("mean_prey_population_ratio", "Rolling prey population ratio"),
            ("extinction_rate", "Rolling extinction rate"),
            ("mean_episode_length_steps", "Rolling mean episode length (steps)"),
            ("mean_time_to_extinction_steps", "Mean time to extinction (steps)"),
        )
        figure, axes = plt.subplots(len(plots), 1, figsize=(9, 16), sharex=True)
        for axis, (key, title) in zip(axes, plots):
            axis.plot(updates, [row[key] for row in metrics], marker="o", markersize=3)
            axis.set_ylabel(title)
            axis.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Training update")
        axes[2].set_ylim(-0.02, 1.02)
        axes[3].set_ylim(-0.02, 1.02)
        figure.suptitle(f"{self.label} training progress (last 100 completed episodes)")
        figure.tight_layout()
        figure.savefig(path, dpi=150)
        plt.close(figure)
