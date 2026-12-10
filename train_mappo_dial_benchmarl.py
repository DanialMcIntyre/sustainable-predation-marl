"""Train MAPPO-DIAL using catch-only rewards and MAPPO distance shaping."""

from train_mappo_dial_sustain import main


if __name__ == "__main__":
    main(greedy=True)