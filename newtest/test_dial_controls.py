import unittest
from dataclasses import asdict

import torch

from main import penalty_scale_at_frame
from train_mappo_dial import DIALModelConfig, _apply_message_gating


class PenaltyScheduleTests(unittest.TestCase):
    def test_default_keeps_penalties_fully_enabled(self):
        self.assertEqual(penalty_scale_at_frame(0, 0, 0), 1.0)
        self.assertEqual(penalty_scale_at_frame(10_000, 0, 0), 1.0)

    def test_pretraining_and_linear_ramp_boundaries(self):
        self.assertEqual(penalty_scale_at_frame(0, 100, 200), 0.0)
        self.assertEqual(penalty_scale_at_frame(100, 100, 200), 0.0)
        self.assertEqual(penalty_scale_at_frame(200, 100, 200), 0.5)
        self.assertEqual(penalty_scale_at_frame(300, 100, 200), 1.0)

    def test_zero_ramp_enables_penalties_after_pretraining(self):
        self.assertEqual(penalty_scale_at_frame(100, 100, 0), 0.0)
        self.assertEqual(penalty_scale_at_frame(101, 100, 0), 1.0)


class MessageGatingTests(unittest.TestCase):
    def test_default_model_config_keeps_broadcast_ungated(self):
        config = DIALModelConfig()
        messages = torch.ones(1, 2, 3)
        observations = torch.zeros(1, 2, 19)

        self.assertEqual(config.message_gating, "none")
        self.assertIs(
            _apply_message_gating(messages, observations, 2, config.message_gating),
            messages,
        )

    def test_visible_prey_gate_is_sender_specific_and_keeps_visible_gradients(self):
        n_agents = 2
        observations = torch.zeros(1, n_agents, 4 * n_agents + 2 * 5 + 1)
        prey_start = 4 * n_agents
        observations[0, 1, prey_start + 4] = 1.0
        messages = torch.ones(1, n_agents, 3, requires_grad=True)

        gated = _apply_message_gating(
            messages, observations, n_agents, "visible-prey"
        )
        self.assertTrue(torch.equal(gated[0, 0], torch.zeros(3)))
        self.assertTrue(torch.equal(gated[0, 1], torch.ones(3)))
        gated.sum().backward()
        self.assertTrue(torch.equal(messages.grad[0, 0], torch.zeros(3)))
        self.assertTrue(torch.equal(messages.grad[0, 1], torch.ones(3)))

    def test_legacy_model_config_defaults_to_ungated_messages(self):
        legacy_config = object.__new__(DIALModelConfig)
        legacy_config.__dict__.update(hidden_size=128, message_size=16)

        self.assertEqual(asdict(legacy_config)["message_gating"], "none")


if __name__ == "__main__":
    unittest.main()
