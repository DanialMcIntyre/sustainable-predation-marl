import random
import signal
import warnings
from collections import deque
from datetime import datetime
import pickle
from pathlib import Path

import numpy as np
import torch
from benchmarl.experiment import Callback, Experiment


# Custom Experiment class that includes a run label and handles dated folder naming
class DatedExperiment(Experiment):
    def __init__(self, *args, run_label: str, **kwargs):
        self.run_label = run_label
        super().__init__(*args, **kwargs)

    def _setup_name(self):
        self.algorithm_name = self.algorithm_config.associated_class().__name__.lower()
        self.model_name = self.model_config.associated_class().__name__.lower()
        self.critic_model_name = self.critic_model_config.associated_class().__name__.lower()
        self.environment_name = self.task.env_name().lower()
        self.task_name = self.task.name.lower()
        self._checkpointed_files = deque([])

        if self.config.save_folder is not None:
            save_folder = Path(self.config.save_folder)
        elif self.config.restore_file is not None:
            save_folder = Path(self.config.restore_file).parent.parent.parent.resolve()
        else:
            save_folder = Path.cwd()

        if self.config.restore_file is not None:
            self.name = Path(self.config.restore_file).parent.parent.resolve().name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.name = f"{self.run_label}_{timestamp}"
            suffix = 2
            while (save_folder / self.name).exists():
                self.name = f"{self.run_label}_{timestamp}_{suffix:02d}"
                suffix += 1
        self.folder_name = save_folder / self.name
        self.folder_name.mkdir(parents=False, exist_ok=True)

        with (self.folder_name / "config.pkl").open("wb") as config_file:
            pickle.dump(self.task, config_file)
            pickle.dump(self.task.config if self.task.config is not None else {}, config_file)
            pickle.dump(self.algorithm_config, config_file)
            pickle.dump(self.model_config, config_file)
            pickle.dump(self.seed, config_file)
            pickle.dump(self.config, config_file)
            pickle.dump(self.critic_model_config, config_file)
            pickle.dump(self.callbacks, config_file)


class TrainingInterrupted(KeyboardInterrupt):
    """Signal BenchMARL to exit after a safe update-boundary checkpoint."""

# Functions to locate and register existing checkpoints for resuming training
def latest_checkpoint(save_folder: Path) -> Path:
    save_folder = Path(save_folder).expanduser().resolve()
    checkpoints = list(save_folder.glob("*/checkpoints/checkpoint_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No BenchMARL checkpoints found under {save_folder}. "
            "Run training once before using --resume."
        )
    return max(checkpoints, key=lambda path: path.stat().st_mtime)

# Register all existing checkpoint files in the experiment's checkpointed files list
def register_existing_checkpoints(experiment, checkpoint: Path):
    checkpoint_dir = Path(checkpoint).expanduser().resolve().parent
    experiment._checkpointed_files.extend(
        sorted(checkpoint_dir.glob("checkpoint_*.pt"), key=lambda path: path.stat().st_mtime)
    )

# Resolve the appropriate checkpoint to resume from
def resolve_resume_checkpoint(save_folder: Path, resume: bool, resume_from: str | None):
    if resume and resume_from:
        raise ValueError("Use either --resume or --resume-from, not both")
    if resume_from:
        checkpoint = Path(resume_from).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint
    if resume:
        return latest_checkpoint(save_folder)
    return None

# Callback to manage resuming training from checkpoints
class ResumeStateCallback(Callback):

    def __init__(self, stats_callback, convergence_callback=None):
        super().__init__()
        self.stats_callback = stats_callback
        self.convergence_callback = convergence_callback
        self.stop_requested = False

    def request_stop(self, signum, frame):
        self.stop_requested = True

    def install_signal_handlers(self):
        previous = {}
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self.request_stop)
        return previous

    @staticmethod
    def restore_signal_handlers(previous):
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    def on_state_dict(self, state_dict):
        experiment = self.experiment
        state_dict["resume_optimizer_states"] = {
            group: {
                name: optimizer.state_dict()
                for name, optimizer in group_optimizers.items()
            }
            for group, group_optimizers in experiment.optimizers.items()
        }
        state_dict["resume_rng"] = {
            "python": random.getstate(),
            "numpy": self._numpy_rng_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        state_dict["resume_callback_states"] = {
            "stats": self._stats_state(),
            "convergence": self._convergence_state(),
        }

    def on_load_state_dict(self, state_dict):
        optimizer_states = state_dict.get("resume_optimizer_states")
        if optimizer_states is None:
            warnings.warn(
                "This checkpoint predates optimizer-state saving. Policy and collector "
                "state will resume, but Adam moments restart from zero.",
                RuntimeWarning,
            )
        else:
            for group, group_optimizers in self.experiment.optimizers.items():
                saved_group = optimizer_states.get(group, {})
                for name, optimizer in group_optimizers.items():
                    if name in saved_group:
                        optimizer.load_state_dict(saved_group[name])

        callback_states = state_dict.get("resume_callback_states", {})
        self._restore_stats_state(callback_states.get("stats"))
        self._restore_convergence_state(callback_states.get("convergence"))

        rng = state_dict.get("resume_rng")
        if rng is not None:
            random.setstate(rng["python"])
            numpy_state = rng["numpy"]
            np.random.set_state((
                numpy_state[0],
                np.asarray(numpy_state[1], dtype=np.uint32),
                numpy_state[2],
                numpy_state[3],
                numpy_state[4],
            ))
            torch.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])

    def _stats_state(self):
        callback = self.stats_callback
        fields = (
            "_episode_return",
            "_episode_catches",
            "_episode_population_sum",
            "_episode_steps",
            "_new_episodes",
            "_completed_episodes",
            "_recent_episodes",
            "_history",
            "_last_printed_update",
        )
        return {
            field: self._serialize_value(getattr(callback, field, None))
            for field in fields
        }

    def _restore_stats_state(self, saved):
        if saved is not None:
            for field, value in saved.items():
                setattr(self.stats_callback, field, self._deserialize_value(value))

    def _convergence_state(self):
        callback = self.convergence_callback
        if callback is None:
            return None
        fields = (
            "episodes",
            "completed_episodes",
            "checked_windows",
            "stable_checks",
            "converged",
            "history",
        )
        return {
            field: self._serialize_value(getattr(callback, field, None))
            for field in fields
        }

    def _restore_convergence_state(self, saved):
        if saved is not None and self.convergence_callback is not None:
            for field, value in saved.items():
                setattr(self.convergence_callback, field, self._deserialize_value(value))

    @staticmethod
    def _numpy_rng_state():
        state = np.random.get_state()
        return (state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4]))

    @staticmethod
    def _serialize_value(value):
        if isinstance(value, torch.Tensor):
            return value.detach().clone()
        if isinstance(value, deque):
            return {"__deque__": list(value), "maxlen": value.maxlen}
        if isinstance(value, list):
            return list(value)
        return value

    @staticmethod
    def _deserialize_value(value):
        if isinstance(value, dict) and "__deque__" in value:
            return deque(value["__deque__"], maxlen=value["maxlen"])
        return value

    def on_train_end(self, training_td, group):
        if not self.stop_requested:
            return
        self.experiment.collector.update_policy_weights_()
        self.experiment.n_iters_performed += 1
        self.experiment._save_experiment()
        print(
            f"[resume] Stop requested; saved checkpoint at "
            f"{self.experiment.total_frames:,} frames."
        )
        raise TrainingInterrupted("Checkpoint saved after stop request")
