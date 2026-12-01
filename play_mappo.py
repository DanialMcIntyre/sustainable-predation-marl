"""View a trained MAPPO predator team."""

from play_ippo import main


if __name__ == "__main__":
    main(default_checkpoint="mappo_greedy_baseline.pt")
