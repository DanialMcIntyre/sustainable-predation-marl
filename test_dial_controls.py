import unittest
from dataclasses import asdict

import torch
from tensordict import TensorDict
from torchrl.data import Composite, Unbounded

from benchmarl_stats import ApproachPenaltyCallback, DistanceShapingCallback
from main import Scenario, penalty_scale_at_frame
from train_mappo_dial_sustain import DIALModelConfig, _apply_message_gating
from vmas import make_env


class DialRewardTests(unittest.TestCase):
    def capture(self, initial_prey, caught, critical_catch_penalty):
        env = make_env(
            scenario=Scenario(), num_envs=1, device="cpu", continuous_actions=True,
            max_steps=10, init_prey=initial_prey, spawn_interval=0,
            critical_catch_penalty=critical_catch_penalty,
        )
        env.reset()
        scenario = env.scenario
        for agent in env.agents:
            agent.set_pos(torch.tensor([[1.0, 1.0]]), batch_index=None)
        scenario.prey_pos[0, :initial_prey] = torch.tensor([-1.0, -1.0])
        scenario.prey_pos[0, :caught] = torch.tensor([1.0, 1.0])
        scenario.post_step()
        return scenario.team_reward.item(), scenario.arena

    def test_capture_penalty_uses_population_before_capture(self):
        reward, arena = self.capture(2, 1, True)
        self.assertAlmostEqual(reward, -1.0)
        self.assertEqual(arena, 1.5)
        self.assertAlmostEqual(self.capture(3, 1, True)[0], 1.0)
        self.assertAlmostEqual(self.capture(2, 1, False)[0], 0.95, places=5)
        self.assertAlmostEqual(self.capture(2, 2, True)[0], -22.0)

    def test_approach_reward_changes_sign_at_two_prey(self):
        batch = TensorDict({}, batch_size=[1, 5])
        batch.set(("predators", "info", "hunt_potential"), torch.tensor([[[[-1.0]], [[-1.0]], [[-1.0]], [[-0.5]], [[-1.0]]]]))
        batch.set(("predators", "info", "n_alive"), torch.tensor([[[[3.0]], [[2.0]], [[1.0]], [[1.0]], [[1.0]]]]))
        batch.set(("next", "predators", "info", "hunt_potential"), torch.tensor([[[[-0.5]], [[-0.5]], [[-0.5]], [[-1.0]], [[0.0]]]]))
        batch.set(("next", "predators", "reward"), torch.tensor([[[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[-20.0]]]]))
        batch.set(("next", "done"), torch.tensor([[[False], [False], [False], [False], [True]]]))
        ApproachPenaltyCallback(0.05).on_batch_collected(batch)
        torch.testing.assert_close(
            batch.get(("next", "predators", "reward")),
            torch.tensor([[[[0.025]], [[-0.025]], [[-0.025]], [[0.0]], [[-20.0]]]]),
        )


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

    def test_legacy_actor_preserves_cross_agent_message_gradients(self):
        input_spec = Composite({"predators": Composite({"observation": Unbounded(shape=(2, 19))}, shape=(2,))})
        output_spec = Composite({"predators": Composite({"logits": Unbounded(shape=(2, 4))}, shape=(2,))})
        model = DIALModelConfig(hidden_size=8, message_size=3, actor_distribution="legacy").get_model(
            input_spec=input_spec, output_spec=output_spec, agent_group="predators",
            input_has_agent_dim=True, n_agents=2, centralised=False, share_params=False,
            device="cpu", action_spec=Composite(),
        )
        batch = TensorDict({("predators", "observation"): torch.randn(1, 2, 19)}, batch_size=[1])
        output = model(batch).get(("predators", "logits"))
        self.assertEqual(tuple(output.shape), (1, 2, 4))
        output[0, 0, :2].sum().backward()
        sender_gradient = model.message_encoders[1][0].weight.grad
        self.assertIsNotNone(sender_gradient)
        self.assertGreater(sender_gradient.abs().sum().item(), 0)

    def test_unclipped_shaping_preserves_extinction_penalty(self):
        batch = TensorDict({}, batch_size=[1, 1])
        batch.set(("predators", "info", "hunt_potential"), torch.tensor([[[[-1.0]]]]))
        batch.set(("next", "predators", "info", "hunt_potential"), torch.tensor([[[[0.0]]]]))
        batch.set(("next", "predators", "reward"), torch.tensor([[[[-20.0]]]]))
        batch.set(("next", "done"), torch.tensor([[[True]]]))
        DistanceShapingCallback(0.25, 0.99, clamp_reward=False).on_batch_collected(batch)
        torch.testing.assert_close(batch.get(("next", "predators", "reward")), torch.tensor([[[[-19.75]]]]))


if __name__ == "__main__":
    unittest.main()
