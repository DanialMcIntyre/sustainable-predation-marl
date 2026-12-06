import unittest

import torch
from vmas import make_env

from main import Scenario


class CameraBoundsTests(unittest.TestCase):
    def test_camera_does_not_zoom_when_predators_reach_arena_edge(self):
        for arena in (0.5, 1.5, 3.0, 5.0):
            env = make_env(
                scenario=Scenario(), num_envs=1, device="cpu",
                continuous_actions=True, arena=arena,
            )
            scenario = env.scenario
            zoom = scenario.viewer_zoom
            radius = scenario.predator_radius
            for aspect_ratio in (0.5, 1.0, 2.0):
                camera_range = torch.tensor(
                    [zoom, zoom / aspect_ratio] if aspect_ratio < 1
                    else [zoom * aspect_ratio, zoom]
                )
                center_fit = torch.full((2,), 2 * radius)
                edge_fit = torch.full((2,), arena + 2 * radius)
                center_scale = torch.maximum(center_fit / camera_range, torch.tensor(zoom)).max()
                edge_scale = torch.maximum(edge_fit / camera_range, torch.tensor(zoom)).max()
                with self.subTest(arena=arena, aspect_ratio=aspect_ratio):
                    torch.testing.assert_close(center_scale, edge_scale)
                    self.assertGreaterEqual((camera_range * edge_scale).min().item(), arena)


if __name__ == "__main__":
    unittest.main()