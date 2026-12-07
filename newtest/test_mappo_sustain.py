import sys
import unittest
from unittest.mock import patch

import torch

from train_mappo_benchmarl import PredatorPreyTask as MappoTask, parse_args as parse_mappo
from train_mappo_dial import PredatorPreyTask as DialTask, parse_args as parse_dial


class SustainabilityMappoTests(unittest.TestCase):
    def test_sustainability_defaults_match_dial(self):
        with patch.object(sys, "argv", ["trainer"]):
            mappo = parse_mappo(sustainable=True)
            dial = parse_dial()
        for field in ("reward_mode", "n_min", "lam", "alpha", "p_ext", "pretrain_frames",
                      "penalty_ramp_frames", "distance_shaping_coefficient", "max_extinction_rate"):
            with self.subTest(field=field):
                self.assertEqual(getattr(mappo, field), getattr(dial, field))
        self.assertEqual(mappo.save_folder, "mappo_sustain_runs")

    def test_task_matches_dial_catch_and_extinction_rewards(self):
        config = {
            "max_steps": 10, "init_prey": 2, "spawn_interval": 0,
            "reward_mode": "eq1", "n_min": 2, "lam": 0.05, "p_ext": 20.0,
            "critical_catch_penalty": True, "penalty_pretrain_frames": 0,
            "penalty_ramp_frames": 0,
        }
        for task_class in (MappoTask, DialTask):
            with self.subTest(task=task_class):
                env = task_class(config).get_env_fun(1, True, 0, "cpu")()
                try:
                    env.reset()
                    scenario = env.scenario
                    for agent in scenario.world.agents:
                        agent.set_pos(torch.tensor([[1.0, 1.0]]), batch_index=None)
                    scenario.prey_pos[0, :2] = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
                    scenario.post_step()
                    self.assertEqual(scenario.team_reward.item(), -1.0)
                    scenario.prey_pos[0, 0] = torch.tensor([1.0, 1.0])
                    scenario.post_step()
                    self.assertAlmostEqual(scenario.team_reward.item(), -19.05, places=4)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()