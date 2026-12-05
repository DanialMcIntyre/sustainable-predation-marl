import os
import tempfile
import unittest
from pathlib import Path

from play_benchmarl import _latest_checkpoint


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

    def test_missing_and_empty_folders_report_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint folder not found"):
                _latest_checkpoint("MAPPO", root / "missing")
            with self.assertRaisesRegex(FileNotFoundError, "No MAPPO checkpoints found"):
                _latest_checkpoint("MAPPO", root)


if __name__ == "__main__":
    unittest.main()