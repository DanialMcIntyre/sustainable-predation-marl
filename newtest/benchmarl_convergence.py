"""Episode-window convergence control shared by BenchMARL PPO trainers."""

from collections import deque

from benchmarl.experiment import Callback


class TrainingConverged(KeyboardInterrupt):
    """Stop BenchMARL cleanly after checkpointing a converged experiment."""


class EpisodeConvergenceCallback(Callback):
    def __init__(
        self,
        stats_callback,
        label: str,
        window_episodes: int = 200,
        min_episodes: int = 2000,
        tolerance: float = 0.02,
        patience: int = 8,
        target_catches: float = 5.0,
        max_extinction_rate: float = 0.05,
    ):
        super().__init__()
        if window_episodes < 2 or min_episodes < 1:
            raise ValueError("Convergence window must be >= 2 and min-episodes positive")
        if tolerance <= 0 or patience < 1 or target_catches < 0:
            raise ValueError("Invalid convergence tolerance, patience, or catches target")
        if not 0 <= max_extinction_rate <= 1:
            raise ValueError("max-extinction-rate must be between 0 and 1")

        self.stats_callback = stats_callback
        self.label = label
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
        episode_windows = list(self.episodes)
        previous = episode_windows[:self.window_episodes]
        current = episode_windows[self.window_episodes:]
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
            f"[convergence][{self.label}] episodes={self.checked_windows * self.window_episodes} "
            f"change={max_change:.4f} stable={self.stable_checks}/{self.patience} "
            f"performance_gate={performance_gate}"
        )

        if self.converged:
            self.experiment.collector.update_policy_weights_()
            self.experiment.n_iters_performed += 1
            self.experiment._save_experiment()
            raise TrainingConverged(f"{self.label} convergence criteria satisfied")

    def summary(self, safety_limit_reached: bool):
        return {
            "algorithm": self.label,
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
