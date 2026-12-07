"""Train MAPPO with the same sustainability rewards as MAPPO-DIAL."""

from train_mappo_benchmarl import main


if __name__ == "__main__":
    main(sustainable=True)