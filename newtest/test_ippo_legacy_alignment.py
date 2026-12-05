import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict

from benchmarl_ippo import LegacyAlignedIppo


class LegacyIppoAlignmentTests(unittest.TestCase):
    def test_advantages_are_normalized_per_predator(self):
        advantage = torch.tensor([[[[1.0], [10.0]], [[3.0], [20.0]]]])
        batch = TensorDict({("predators", "advantage"): advantage}, batch_size=[1, 2])
        with patch("benchmarl_ippo.Ippo.process_batch", return_value=batch):
            algorithm = object.__new__(LegacyAlignedIppo)
            result = algorithm.process_batch("predators", batch)
        torch.testing.assert_close(
            result.get(("predators", "advantage")),
            torch.tensor([[[[-1.0], [-1.0]], [[1.0], [1.0]]]]),
        )

    def test_time_limit_is_terminal_for_each_predator(self):
        batch = TensorDict({}, batch_size=[1, 2])
        batch.set("predators", TensorDict({"advantage": torch.ones(1, 2, 2, 1)}, batch_size=[1, 2, 2]))
        batch.set(("next", "done"), torch.tensor([[[False], [True]]]))
        with patch("benchmarl_ippo.Ippo.process_batch", return_value=batch):
            algorithm = object.__new__(LegacyAlignedIppo)
            algorithm.process_batch("predators", batch)
        torch.testing.assert_close(
            batch.get(("next", "predators", "terminated")),
            torch.tensor([[[[False], [False]], [[True], [True]]]]),
        )


if __name__ == "__main__":
    unittest.main()