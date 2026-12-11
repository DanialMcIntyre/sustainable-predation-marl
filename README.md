# Predator-Prey MARL

This repository contains a VMAS predator-prey environment and BenchMARL training and playback entry points for IPPO, MAPPO, and MAPPO-DIAL. Run commands from the repository root.

## Quick Start

Train the standard algorithms:

```bash
python train_ippo_benchmarl.py
python train_mappo_benchmarl.py
```

Train MAPPO with sustainability rewards, or MAPPO-DIAL with sustainability rewards:

```bash
python train_mappo_sustain.py
python train_mappo_dial_sustain.py
```

Train catch-only MAPPO-DIAL with MAPPO-style distance shaping:

```bash
python train_mappo_dial_benchmarl.py
```

Play the newest checkpoint under `saved_policies/`, or select a run folder or checkpoint directly:

```bash
python play_checkpoint.py
python play_checkpoint.py --folder mappo_sustain_runs
python play_checkpoint.py --checkpoint saved_policies/mappo_v1/checkpoints/checkpoint_65331200.pt
```

Playback supports environment overrides. For example, `--spawn-interval 100` changes prey spawning to one spawn opportunity every 100 steps; `--spawn-interval 0` disables spawning. Use `play_checkpoint.py --help` for all options. Overrides apply only to playback and do not rewrite the saved run configuration.

Compare checkpoints from multiple run folders with a shared evaluation environment:

```bash
python compare_checkpoints.py \
	--folders saved_policies/mappo_v1 saved_policies/ippo_v1 \
	--episodes 20 --seed 1000 --output comparison.csv
```

By default, the first folder supplies the shared environment configuration. Use `--environment-from FOLDER` to choose another run's settings, or pass environment options such as `--prey-speed`, `--arena`, or `--spawn-interval` to override them for every checkpoint. The tool prints and saves a CSV table ranked primarily by catches per episode, then survival and remaining prey population. Use `compare_checkpoints.py --help` for all options.

## Source Files

| File | Purpose |
| --- | --- |
| `main.py` | Defines the VMAS predator-prey scenario: world setup, agent/prey movement, observations, catch and sustainability rewards, spawning, and the optional visual demo. |
| `train_ippo_benchmarl.py` | IPPO trainer, including environment adapter, IPPO batch alignment, PPO configuration, resume/convergence flow, and metric output. |
| `train_mappo_benchmarl.py` | Standard MAPPO trainer and shared MAPPO model/config classes used by the DIAL trainer. Also contains the `sustainable=True` mode used by `train_mappo_sustain.py`. |
| `train_mappo_sustain.py` | Small entry point that runs MAPPO with the sustainability reward profile. |
| `train_mappo_dial_sustain.py` | MAPPO-DIAL trainer. Uses differentiable inter-predator messages and sustainability rewards by default. |
| `train_mappo_dial_benchmarl.py` | Small entry point for catch-only MAPPO-DIAL with MAPPO-style distance shaping; it calls `train_mappo_dial.main(greedy=True)`. |
| `play_checkpoint.py` | Unified visual playback for BenchMARL MAPPO, IPPO, DIAL, and sustainability checkpoints. Detects the checkpoint family from its saved config. |
| `compare_checkpoints.py` | Headless evaluation of checkpoints from multiple run folders; reports catches, reward, prey population, extinction, and episode length in a ranked table and CSV. |
| `benchmarl_stats.py` | BenchMARL callbacks for centralized critic state, MAPPO distance shaping, DIAL approach shaping, episode statistics, CSV metrics, and plots. |
| `benchmarl_convergence.py` | Episode-window convergence callback shared by IPPO and MAPPO; checks metric stability plus catches/extinction targets. |
| `benchmarl_resume.py` | Checkpoint discovery and resume helpers; saves/restores optimizer, RNG, stats, and convergence state, and handles graceful stop signals. |

## Training Behavior

- `train_mappo_benchmarl.py` defaults to the catch-only MAPPO reward profile and MAPPO distance shaping.
- `train_mappo_sustain.py` enables the sustainability profile: low-population and extinction penalties, a penalty for a critical catch at two remaining prey, and the signed approach signal.
- `train_mappo_dial_sustain.py` applies that sustainability profile with DIAL communication.
- `train_mappo_dial_benchmarl.py` disables sustainability penalties and critical-catch penalty while retaining catch reward and MAPPO-style distance shaping.
- `train_ippo_benchmarl.py` trains independent PPO policies using the configured environment reward.

Each trainer exposes its settings as command-line options. Run a trainer with `--help` to see them. Training checkpoints are saved periodically; `--resume` selects the newest checkpoint in the configured save folder, and `--resume-from` selects a specific checkpoint.

## Shared Helpers

- `benchmarl_stats.py` records episode-level metrics and writes `training_metrics.csv` and `training_curves.png` in each run directory.
- `benchmarl_convergence.py` determines when IPPO or MAPPO training meets configured convergence criteria.
- `benchmarl_resume.py` implements checkpoint discovery, state restoration, and graceful interruption handling.

## Output Folders

Training creates a run folder containing a `checkpoints/` subfolder, a `config.pkl`, and training artifacts such as metrics, plots, and a summary JSON. Existing output folders currently in this workspace include:

New runs use concise names with the trainer/profile and timestamp, such as `mappo_20261210_172557` or `mappo_dial_sustain_20261210_172602`. Resuming a checkpoint keeps its existing run folder name.

- `ippo_legacy/` and `ippo_runs/`: IPPO runs/checkpoints.
- `mappo_runs/` and `mappo_slow_prey_test/`: standard MAPPO runs and prey-speed/vision experiments.
- `mappo_sustain_runs/`: sustainability MAPPO runs.
- `mappo_dial_runs/`, `mappo_dial_greedy_runs/`, and `mappo_dial_slow_prey_test/`: DIAL runs and experiments.
- `saved_policies/`: named MAPPO, IPPO, and DIAL checkpoint collections used for playback, including sustainability variants.

These are generated artifacts, not source modules. Keep or remove individual runs according to whether their checkpoints or results are still needed.
