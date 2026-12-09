import argparse
import os
import pathlib
import tempfile
import unittest
from pathlib import Path
from pathlib import PurePosixPath
from unittest.mock import patch

from play_benchmarl import _latest_checkpoint
from playback_config import (
    add_environment_options,
    load_experiment_checkpoint,
    playback_task_config,
)


class PlaybackConfigTests(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_environment_options(self.parser)
        self.saved = {"spawn_interval": 50, "prey_speed": 1.3, "max_prey": 10}

    def test_overrides_preserve_original_and_unspecified_values(self):
        args = self.parser.parse_args(["--spawn-interval", "100", "--prey-speed", "0.75"])
        result = playback_task_config(self.saved, args)
        self.assertEqual(result, {"spawn_interval": 100, "prey_speed": 0.75, "max_prey": 10})
        self.assertEqual(self.saved["spawn_interval"], 50)
        self.assertEqual(playback_task_config(self.saved, self.parser.parse_args([])), self.saved)

    def test_zero_disables_spawning(self):
        args = self.parser.parse_args(["--spawn-interval", "0"])
        self.assertEqual(playback_task_config(self.saved, args)["spawn_interval"], 0)

    def test_invalid_values_are_rejected(self):
        for arguments in (["--spawn-interval", "-1"], ["--prey-speed", "nan"],
                          ["--arena", "0"], ["--init-prey", "11"],
                          ["--reward-mode", "invalid"], ["--reward-mode", "eq2", "--alpha", "1"]):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    playback_task_config(self.saved, self.parser.parse_args(arguments))


class CheckpointFolderTests(unittest.TestCase):
    def test_selects_latest_from_parent_run_or_checkpoint_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run"
            checkpoints = run / "checkpoints"
            checkpoints.mkdir(parents=True)
            older = checkpoints / "checkpoint_100.pt"
            newer = checkpoints / "checkpoint_50.pt"
            older.touch()
            newer.touch()
            os.utime(older, (100, 100))
            os.utime(newer, (200, 200))
            for folder in (root, run, checkpoints):
                with self.subTest(folder=folder):
                    self.assertEqual(_latest_checkpoint("MAPPO", folder), newer.resolve())

    def test_posix_path_compatibility_is_limited_to_checkpoint_loading(self):
        original_posix_path = pathlib.PosixPath

        def verify_path_mapping(*args, **kwargs):
            self.assertIs(pathlib.PosixPath, PurePosixPath)
            return "loaded"

        with patch(
            "benchmarl.experiment.Experiment.reload_from_file",
            side_effect=verify_path_mapping,
        ) as reload_from_file:
            result = load_experiment_checkpoint(
                Path("checkpoint.pt"), {"save_folder": "temporary"}
            )

        self.assertEqual(result, "loaded")
        self.assertIs(pathlib.PosixPath, original_posix_path)
        reload_from_file.assert_called_once_with(
            "checkpoint.pt", experiment_patch={"save_folder": "temporary"}
        )

    def test_missing_and_empty_folders_report_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint folder not found"):
                _latest_checkpoint("MAPPO", root / "missing")
            with self.assertRaisesRegex(FileNotFoundError, "No MAPPO checkpoints found"):
                _latest_checkpoint("MAPPO", root)


if __name__ == "__main__":
    unittest.main()