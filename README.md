# Sustainable Predation MARL

This repository reproduces experiments comparing IPPO, MAPPO, and MAPPO-DIAL in a custom VMAS predator-prey environment with prey reproduction and reward designs based on sustainability.

Run all commands from the repository root.

## Requirements

- Python 3.10
- Windows or macOS
- A virtual environment

### Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Our project uses CPU playback and training, unless a CUDA-enabled GPU is configured

## Training

The five main training configurations are:

```bash
# Independent PPO
python train_ippo_benchmarl.py --save-folder 'folder name'

# Standard MAPPO
python train_mappo_benchmarl.py --save-folder 'folder name'

# Greedy MAPPO-DIAL
python train_mappo_dial_benchmarl.py --save-folder 'folder name'

# MAPPO with Sustainability
python train_mappo_sustain.py --save-folder 'folder name'

# MAPPO-DIAL with Sustainability
python train_mappo_dial_sustain.py --save-folder 'folder name'
```

Each run creates a timestamped subfolder under `folder name/` containing `checkpoints/`, `config.pkl`, `training_metrics.csv`, `training_curves.png`, and `training_summary.json`.

To reproduce the reported 100-episode checkpoint comparison, train or use the checkpoints under `saved_policies/`. The main checkpoint families are:

- `saved_policies/ippo_v1/`
- `saved_policies/mappo_v1/`
- `saved_policies/mappo_sustain_v1/`
- `saved_policies/mappo_dial_v1/`
- `saved_policies/mappo_dial_sustain_v1/`

Run `python train_<specific training file> --help` to view all options regarding the available environment, reward, convergence, checkpoint, and network. For example:

```bash
python train_ippo_benchmarl.py --help
```

The help interface provides a large set of configurable parameters so that experiments can be explored and reproduced. GitHub Copilot was utilized when implementing this feature, as well as expanding on the parameters available as options when training. In result of this, some parameters were made available for experimentation but were not changed or used in the reported experiments.

## Checkpoint Playback

Play a named saved checkpoint folder:

```bash
python play_checkpoint.py --folder saved_policies/ippo_v1
python play_checkpoint.py --folder saved_policies/mappo_v1
python play_checkpoint.py --folder saved_policies/mappo_sustain_v1
python play_checkpoint.py --folder saved_policies/mappo_dial_v1
python play_checkpoint.py --folder saved_policies/mappo_dial_sustain_v1
```

Play a specific checkpoint:

```bash
python play_checkpoint.py --checkpoint saved_policies/mappo_sustain_v1/checkpoints/checkpoint_103219200.pt
```

Close the playback window to stop.

## Checkpoint Comparison

Run deterministic headless evaluation using the same seeds and environment configuration:

```bash
python compare_checkpoints.py \
  --folders saved_policies/ippo_v1 saved_policies/mappo_v1 saved_policies/mappo_sustain_v1 saved_policies/mappo_dial_v1 saved_policies/mappo_dial_sustain_v1 \
  --episodes 100 \
  --seed 1000 \
  --output compare.csv
```

The comparison ranks checkpoints by catches per episode, then extinction rate, prey population, and environment reward. The first folder supplies the shared environment unless `--environment-from` is used.

Use `python compare_checkpoints.py --help` to view environment overrides and evaluation options.

## Resume Training

Resume the newest checkpoint in a run folder:

```bash
python train_mappo_sustain.py --save-folder test_policy --resume
```

Resume a specific checkpoint:

```bash
python train_mappo_sustain.py --save-folder test_policy --resume-from saved_policies/mappo_sustain_v1/checkpoints/checkpoint_103219200.pt
```

Do not use `--resume` and `--resume-from` together.

## Repository Overview

- `main.py` contains the custom VMAS environment; predator/prey state, observations, etc.
- `train_ippo_benchmarl.py` implements the IPPO training configuration and environment adapter.
- `train_mappo_benchmarl.py` implements MAPPO and the shared MAPPO components used by the DIAL trainer.
- `train_mappo_sustain.py` implements training MAPPO with the sustainability reward.
- `train_mappo_dial_sustain.py` implements the custom DIAL policy model, MAPPO-DIAL training, and sustainability reward configuration.
- `train_mappo_dial_benchmarl.py` trains greedy catch-only MAPPO-DIAL.
- `benchmarl_stats.py` contains the reward callbacks and collection of episode metrics.
- `benchmarl_convergence.py` and `benchmarl_resume.py` contain the behaviours for convergence and checkpoint resuming.
- `play_checkpoint.py` reloads saved policies for playback.
- `compare_checkpoints.py` runs deterministic, headless comparisons across checkpoint folders.

## AI Assistance

GitHub Copilot was used during the development of this project, mainly to help with three aspects: implementing MAPPO with Differentiable Inter-Agent Learning (DIAL) communication, customizing the VMAS predator-prey environment, and to implement a large set of command-line parameters for changing environment settings, reward values, PPO settings, dimensions, convergence criteria, and checkpoint behavior. The latter resulted in several additional options, many of which were not needed for our experiments but were kept to allow for more flexibility upon revisit or for future training configurations. It was also used for debugging, parameterized training interfaces, and specific implementation tasks.

The team reviewed and tested Copilot's suggestions, making changes where needed. The system design, reward design, experimental setup, selection of parameters, and analysis of results were decided by the team. The team is responsible for the final implementation and findings.
