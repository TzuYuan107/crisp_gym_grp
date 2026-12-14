"""Tests for crisp_gym.umi.dataset.UmiRelativeDataset on a small synthetic LeRobot dataset.

Needs LeRobot (any pixi env with the ``dataset`` extra); no robot, ROS or GPU.

Run with:
    pixi run -e jazzy-lerobot python -m unittest tests.test_umi_dataset -v
"""

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from lerobot.datasets import LeRobotDataset
except ModuleNotFoundError as e:  # e.g. the lint-only "dev" environment
    raise unittest.SkipTest(f"missing dependency: {e.name}") from e

from crisp_gym.umi import relative_features as rf
from crisp_gym.umi.dataset import (
    UmiRelativeDataset,
    check_source_features,
    compute_relative_stats,
    load_episode_arrays,
)
from tests.umi_test_utils import make_synthetic_umi_dataset

FPS = 20
N_OBS, HORIZON = 2, 16
OBS_DELTAS = list(range(1 - N_OBS, 1))  # LeRobot diffusion: [-1, 0]
ACTION_DELTAS = list(range(1 - N_OBS, 1 - N_OBS + HORIZON))  # [-1 .. 14]


def delta_timestamps() -> dict:
    """The delta_timestamps lerobot-train would derive from a diffusion policy (2 obs, horizon 16)."""
    return {
        "observation.state": [d / FPS for d in OBS_DELTAS],
        "observation.images.front": [d / FPS for d in OBS_DELTAS],
        "action": [d / FPS for d in ACTION_DELTAS],
    }


def expected_sample(episodes: list[np.ndarray], ep: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Reference features for frame t of episode ep, padding windows like LeRobot."""
    state = episodes[ep].astype(np.float64)
    action = np.concatenate([state[1:], state[-1:]], axis=0)
    n = len(state)
    obs_idx = np.clip(t + np.array(OBS_DELTAS), 0, n - 1)
    act_idx = np.clip(t + np.array(ACTION_DELTAS), 0, n - 1)
    return rf.sample_to_relative(state[obs_idx], action[act_idx], state[0])


class TestUmiRelativeDataset(unittest.TestCase):
    """The wrapper returns UMI relative features and matching metadata."""

    @classmethod
    def setUpClass(cls) -> None:
        """Write the synthetic dataset once."""
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "umi_synthetic"
        cls.episodes = make_synthetic_umi_dataset(cls.root, fps=FPS)
        cls.base = LeRobotDataset(
            "local/umi_synthetic", root=cls.root, delta_timestamps=delta_timestamps()
        )
        cls.ds = UmiRelativeDataset(cls.base, start_pose_noise=0.0)

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the dataset."""
        cls.tmp.cleanup()

    def frame_index(self, idx: int) -> tuple[int, int]:
        """(episode, frame) of a global index."""
        lengths = [len(e) for e in self.episodes]
        ep = int(np.searchsorted(np.cumsum(lengths), idx, side="right"))
        return ep, idx - int(sum(lengths[:ep]))

    def test_every_sample_matches_reference(self) -> None:
        """All frames, including the padded ones at episode starts and ends, are correct."""
        self.assertEqual(len(self.ds), sum(len(e) for e in self.episodes))
        for idx in range(len(self.ds)):
            item = self.ds[idx]
            ep, t = self.frame_index(idx)
            self.assertEqual(int(item["episode_index"]), ep)
            state, action = expected_sample(self.episodes, ep, t)
            self.assertEqual(tuple(item["observation.state"].shape), (N_OBS, rf.STATE_DIM))
            self.assertEqual(tuple(item["action"].shape), (HORIZON, rf.ACTION_DIM))
            self.assertEqual(item["observation.state"].dtype, torch.float32)
            np.testing.assert_allclose(item["observation.state"].numpy(), state, atol=1e-5)
            np.testing.assert_allclose(item["action"].numpy(), action, atol=1e-5)

    def test_images_and_padding_pass_through(self) -> None:
        """Images and *_is_pad flags are untouched by the wrapper."""
        raw = self.base[0]
        item = self.ds[0]
        torch.testing.assert_close(
            item["observation.images.front"], raw["observation.images.front"]
        )
        torch.testing.assert_close(item["action_is_pad"], raw["action_is_pad"])
        self.assertTrue(bool(item["observation.state_is_pad"][0]))  # frame -1 does not exist

    def test_getitems_equals_getitem(self) -> None:
        """The batched path used by the DataLoader gives the same samples."""
        indices = [0, 5, 22, 23, 70]
        batch = self.ds.__getitems__(indices)
        for i, item in zip(indices, batch, strict=True):
            torch.testing.assert_close(item["action"], self.ds[i]["action"])
            torch.testing.assert_close(item["observation.state"], self.ds[i]["observation.state"])

    def test_meta_reports_relative_features(self) -> None:
        """Policy-facing metadata has the relative shapes; the rest is delegated."""
        meta = self.ds.meta
        self.assertEqual(tuple(meta.features["observation.state"]["shape"]), (rf.STATE_DIM,))
        self.assertEqual(tuple(meta.features["action"]["shape"]), (rf.ACTION_DIM,))
        self.assertEqual(meta.names["action"], list(rf.ACTION_NAMES))
        self.assertEqual(meta.shapes["observation.state"], (rf.STATE_DIM,))
        self.assertEqual(meta.camera_keys, ["observation.images.front"])
        self.assertEqual(meta.fps, FPS)
        self.assertEqual(self.ds.num_frames, len(self.ds))
        self.assertIn("observation.images.front", meta.stats)  # image stats kept
        self.assertEqual(self.base.meta.features["action"]["shape"], (7,))  # base not modified

    def test_stats_match_iteration_and_identity_dims(self) -> None:
        """Vectorized stats equal stats over the samples; 6D rotation dims are [-1, 1]."""
        states = np.concatenate(
            [self.ds[i]["observation.state"].numpy() for i in range(len(self.ds))]
        )
        actions = np.concatenate([self.ds[i]["action"].numpy() for i in range(len(self.ds))])
        stats = self.ds.meta.stats
        free_state = [d for d in range(rf.STATE_DIM) if d not in rf.STATE_IDENTITY_DIMS]
        free_action = [d for d in range(rf.ACTION_DIM) if d not in rf.ACTION_IDENTITY_DIMS]
        for key, values, free in (
            ("observation.state", states, free_state),
            ("action", actions, free_action),
        ):
            np.testing.assert_allclose(stats[key]["min"][free], values[:, free].min(0), atol=1e-5)
            np.testing.assert_allclose(stats[key]["max"][free], values[:, free].max(0), atol=1e-5)
            np.testing.assert_allclose(stats[key]["mean"][free], values[:, free].mean(0), atol=1e-5)
            self.assertEqual(int(stats[key]["count"][0]), len(values))
        np.testing.assert_array_equal(
            stats["observation.state"]["min"][list(rf.STATE_IDENTITY_DIMS)], -1
        )
        np.testing.assert_array_equal(stats["action"]["max"][list(rf.ACTION_IDENTITY_DIMS)], 1)

    def test_start_pose_noise_only_changes_rot_wrt_start(self) -> None:
        """Noise on the start pose affects the wrt-start rotation and nothing else."""
        noisy = UmiRelativeDataset(self.base, start_pose_noise=0.05, stats=self.ds.meta.stats)
        torch.manual_seed(0)
        a, b = noisy[30], self.ds[30]
        torch.testing.assert_close(a["action"], b["action"])
        torch.testing.assert_close(a["observation.state"][:, :10], b["observation.state"][:, :10])
        self.assertFalse(
            torch.allclose(a["observation.state"][:, 10:], b["observation.state"][:, 10:])
        )

    def test_pickle_round_trip(self) -> None:
        """The wrapper survives pickling (DataLoader workers)."""
        clone = pickle.loads(pickle.dumps(self.ds))
        torch.testing.assert_close(clone[40]["action"], self.ds[40]["action"])

    def test_episode_subset(self) -> None:
        """With an episode subset (train/eval split) start poses and stats use those episodes."""
        base = LeRobotDataset(
            "local/umi_synthetic",
            root=self.root,
            episodes=[1, 2],
            delta_timestamps=delta_timestamps(),
        )
        ds = UmiRelativeDataset(base, start_pose_noise=0.0)
        self.assertEqual(len(ds), len(self.episodes[1]) + len(self.episodes[2]))
        item = ds[0]
        state, action = expected_sample(self.episodes, 1, 0)
        np.testing.assert_allclose(item["observation.state"].numpy(), state, atol=1e-5)
        expected_stats = compute_relative_stats(
            load_episode_arrays(base), OBS_DELTAS, ACTION_DELTAS
        )
        np.testing.assert_allclose(ds.meta.stats["action"]["max"], expected_stats["action"]["max"])

    def test_rejects_non_umi_schema(self) -> None:
        """A crisp_gym recording (x, y, z, roll, ...) is rejected with a conversion hint."""
        features = {
            "observation.state": {"names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]},
            "action": {"names": list(rf.SOURCE_STATE_NAMES)},
        }
        with self.assertRaisesRegex(ValueError, "convert_crisp_dataset"):
            check_source_features(features)

    def test_requires_delta_timestamps(self) -> None:
        """Without an observation window / action chunk the wrapper refuses to run."""
        base = LeRobotDataset("local/umi_synthetic", root=self.root)
        with self.assertRaisesRegex(ValueError, "delta_timestamps"):
            UmiRelativeDataset(base)


if __name__ == "__main__":
    unittest.main()
