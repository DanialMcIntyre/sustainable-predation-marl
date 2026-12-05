import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict

from benchmarl_mappo import LegacyAlignedMappo
from benchmarl_stats import CentralStateCallback, DistanceShapingCallback


class LegacyAlignmentTests(unittest.TestCase):
    def test_distance_shaping_uses_terminal_mask_and_clamps(self):
        batch = TensorDict({}, batch_size=[1, 2])
        batch.set(("predators", "info", "hunt_potential"), torch.tensor([[[[-1.0], [-0.5]], [[-0.8], [-0.4]]]]))
        batch.set(("next", "predators", "info", "hunt_potential"), torch.tensor([[[[-0.5], [-0.2]], [[-0.1], [-0.1]]]]))
        batch.set(("next", "predators", "reward"), torch.tensor([[[[0.0], [0.0]], [[1.0], [0.0]]]]))
        batch.set(("next", "done"), torch.tensor([[[False], [True]]]))
        DistanceShapingCallback(0.25, 0.99).on_batch_collected(batch)
        expected = torch.tensor([[[[0.12625], [0.0755]], [[1.0], [0.1]]]])
        torch.testing.assert_close(batch.get(("next", "predators", "reward")), expected)

    def test_central_state_uses_single_copy_per_environment(self):
        batch = TensorDict({}, batch_size=[1, 1])
        state = torch.tensor([[[[1.0, 2.0], [1.0, 2.0]]]])
        batch.set(("predators", "info", "central_state"), state)
        batch.set(("next", "predators", "info", "central_state"), state + 1)
        CentralStateCallback().on_batch_collected(batch)
        torch.testing.assert_close(batch.get("state"), state[..., 0, :])
        torch.testing.assert_close(batch.get(("next", "state")), state[..., 0, :] + 1)

    def test_advantages_are_normalized_per_predator(self):
        advantage = torch.tensor([[[[1.0], [10.0]], [[3.0], [20.0]]]])
        batch = TensorDict({("predators", "advantage"): advantage}, batch_size=[1, 2])
        with patch("benchmarl_mappo.Mappo.process_batch", return_value=batch):
            algorithm = object.__new__(LegacyAlignedMappo)
            result = algorithm.process_batch("predators", batch)
        torch.testing.assert_close(
            result.get(("predators", "advantage")),
            torch.tensor([[[[-1.0], [-1.0]], [[1.0], [1.0]]]]),
        )

    def test_time_limit_is_terminal_for_each_predator(self):
        batch = TensorDict({}, batch_size=[1, 2])
        batch.set("predators", TensorDict({"advantage": torch.ones(1, 2, 2, 1)}, batch_size=[1, 2, 2]))
        batch.set(("next", "done"), torch.tensor([[[False], [True]]]))
        with patch("benchmarl_mappo.Mappo.process_batch", return_value=batch) as process:
            algorithm = object.__new__(LegacyAlignedMappo)
            algorithm.process_batch("predators", batch)
        expected = torch.tensor([[[[False], [False]], [[True], [True]]]])
        torch.testing.assert_close(batch.get(("next", "predators", "terminated")), expected)
        process.assert_called_once()


if __name__ == "__main__":
    unittest.main()