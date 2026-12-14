"""Tests for crisp_gym.umi.train: argument split and the LeRobot dataset hook.

These do not train (see test_umi_train_integration.py for a real lerobot-train run); they check
that the hook wraps LeRobot's datasets and fails loudly when LeRobot's hook point is missing.
"""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

from crisp_gym.umi import train as umi_train

try:
    from lerobot.datasets import LeRobotDataset

    from crisp_gym.umi.dataset import UmiRelativeDataset
    from tests.umi_test_utils import make_synthetic_umi_dataset

    _LEROBOT_ERROR = None
except ModuleNotFoundError as e:
    _LEROBOT_ERROR = e.name


class TestArgs(unittest.TestCase):
    """``--umi.*`` options are split from the lerobot-train arguments."""

    def test_split(self):
        """UMI options are parsed and everything else is passed through in order."""
        options, rest = umi_train.split_umi_args(
            ["--policy.type=diffusion", "--umi.start_pose_noise=0.1", "--steps=10"]
        )
        self.assertEqual(options.start_pose_noise, 0.1)
        self.assertEqual(options.eval_start_pose_noise, 0.0)
        self.assertEqual(rest, ["--policy.type=diffusion", "--steps=10"])

    def test_defaults(self):
        """Without options UMI's 0.05 start-pose noise is used."""
        options, rest = umi_train.split_umi_args([])
        self.assertEqual(options.start_pose_noise, 0.05)
        self.assertEqual(rest, [])

    def test_unknown_umi_option(self):
        """A misspelled ``--umi.`` option is an error, not silently ignored."""
        with self.assertRaises(SystemExit):
            umi_train.split_umi_args(["--umi.start_pose_nois=0.1"])


class TestHook(unittest.TestCase):
    """install_dataset_hook patches exactly one LeRobot name."""

    def test_missing_hook_fails(self):
        """A LeRobot without ``make_train_eval_datasets`` raises instead of training absolute."""
        module = types.ModuleType("fake_lerobot_train")
        with self.assertRaises(RuntimeError):
            umi_train.install_dataset_hook(module, umi_train.UmiTrainOptions())

    def test_install_twice_wraps_once(self):
        """Installing twice keeps a single wrapper around the original factory."""
        module = types.ModuleType("fake_lerobot_train")

        def original(cfg):  # noqa: ANN001, ANN202
            return None, None

        module.make_train_eval_datasets = original
        umi_train.install_dataset_hook(module, umi_train.UmiTrainOptions())
        umi_train.install_dataset_hook(module, umi_train.UmiTrainOptions())
        self.assertIs(module.make_train_eval_datasets.__wrapped__, original)

    def test_streaming_rejected(self):
        """Streaming datasets are rejected (the wrapper needs whole episodes)."""
        factory = umi_train.wrap_dataset_factory(
            lambda cfg: (None, None), umi_train.UmiTrainOptions()
        )
        cfg = types.SimpleNamespace(dataset=types.SimpleNamespace(streaming=True))
        with self.assertRaises(ValueError):
            factory(cfg)

    def test_real_lerobot_has_hook(self):
        """The installed LeRobot still has the hook point (fails after an incompatible upgrade)."""
        try:
            from lerobot.scripts import lerobot_train
        except ModuleNotFoundError as e:
            self.skipTest(f"missing dependency: {e.name}")
        self.assertTrue(callable(getattr(lerobot_train, umi_train.HOOK_NAME, None)))


@unittest.skipIf(_LEROBOT_ERROR is not None, f"missing dependency: {_LEROBOT_ERROR}")
class TestWrapFactory(unittest.TestCase):
    """The wrapped factory returns UMI datasets; the eval split reuses the train stats."""

    def test_wrap_train_and_eval(self):
        """Both splits are wrapped, with the eval split using train stats and no noise."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            make_synthetic_umi_dataset(root)
            delta = {
                "observation.state": [-0.05, 0.0],
                "action": [i / 20 for i in range(-1, 15)],
            }

            def factory(cfg):  # noqa: ANN001, ANN202
                train = LeRobotDataset(
                    "local/umi_synthetic", root=root, episodes=[0, 1], delta_timestamps=delta
                )
                held_out = LeRobotDataset(
                    "local/umi_synthetic", root=root, episodes=[2], delta_timestamps=delta
                )
                return train, held_out

            options = umi_train.UmiTrainOptions(start_pose_noise=0.05)
            wrapped = umi_train.wrap_dataset_factory(factory, options)
            cfg = types.SimpleNamespace(dataset=types.SimpleNamespace(streaming=False))
            train, held_out = wrapped(cfg)
            self.assertIsInstance(train, UmiRelativeDataset)
            self.assertIsInstance(held_out, UmiRelativeDataset)
            for key in ("observation.state", "action"):
                for stat in ("min", "max", "mean", "std"):
                    self.assertTrue(
                        (held_out.meta.stats[key][stat] == train.meta.stats[key][stat]).all()
                    )
            self.assertEqual(held_out.start_pose_noise, 0.0)
            self.assertEqual(train.start_pose_noise, 0.05)


if __name__ == "__main__":
    unittest.main()
