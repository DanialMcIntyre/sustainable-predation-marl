import sys
import unittest
from unittest.mock import patch

import torch

from train_mappo_dial import PredatorPreyTask, parse_args


class GreedyDialTests(unittest.TestCase):
    def test_default_configuration_disables_sustainability(self):
        with patch.object(sys, "argv", ["train_mappo_dial_greedy.py"]):
            args = parse_args(greedy=True)
        self.assertEqual((args.reward_mode, args.n_min, args.lam, args.p_ext), ("eq1", 0, 0.0, 0.0))
        self.assertEqual(args.distance_shaping_coefficient, 0.25)
        self.assertEqual(args.max_extinction_rate, 1.0)
        self.assertEqual(args.save_folder, "mappo_dial_greedy_runs")

    def test_catches_rewarded_at_low_prey_counts(self):
        task = PredatorPreyTask({
            "max_steps": 10, "init_prey": 2, "spawn_interval": 0,
            "reward_mode": "eq1", "n_min": 0, "lam": 0.0, "p_ext": 0.0,
            "critical_catch_penalty": False,
        })
        env = task.get_env_fun(1, True, 0, "cpu")()
        try:
            env.reset()
            scenario = env.scenario
            for agent in scenario.world.agents:
                agent.set_pos(torch.tensor([[1.0, 1.0]]), batch_index=None)
            scenario.prey_pos[0, :2] = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
            scenario.post_step()
            self.assertEqual(scenario.team_reward.item(), 1.0)
            scenario.prey_pos[0, 0] = torch.tensor([1.0, 1.0])
            scenario.post_step()
            self.assertEqual(scenario.team_reward.item(), 1.0)
            self.assertTrue(scenario.extinct.item())
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()