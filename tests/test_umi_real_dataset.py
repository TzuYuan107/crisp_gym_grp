"""Sanity checks of the UMI relative features on the real FastUMI teapot dataset (if present).

Reads only the parquet data (no video), so it is fast. Skipped when the dataset is not on this
machine; point ``UMI_LEROBOT_DATASET`` at a local copy of a converted FastUMI dataset to run it.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from crisp_gym.umi.dataset import episode_features
from tests.umi_test_utils import REPO_ROOT

DEFAULT_DATASET = (
    REPO_ROOT.parents[1]
    / "umi_setup/master_thesis_difussion_il/src/FastUMI_Data/dataset/lerobot"
    / "ian_pick_teapot_v1_combined"
)
DATASET = Path(os.environ.get("UMI_LEROBOT_DATASET", DEFAULT_DATASET))
OBS_DELTAS = [-1, 0]
ACTION_DELTAS = list(range(-1, 15))


def _load_episodes() -> list[tuple[np.ndarray, np.ndarray]]:
    """(state, action) arrays per episode from the parquet files."""
    import pyarrow.parquet as pq

    tables = [pq.read_table(p) for p in sorted((DATASET / "data").glob("*/*.parquet"))]
    episodes: dict[int, list] = {}
    for table in tables:
        ep = table.column("episode_index").to_numpy()
        frame = table.column("frame_index").to_numpy()
        state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False))
        action = np.stack(table.column("action").to_numpy(zero_copy_only=False))
        for e in np.unique(ep):
            mask = ep == e
            order = np.argsort(frame[mask])
            episodes[int(e)] = [state[mask][order], action[mask][order]]
    return [tuple(episodes[e]) for e in sorted(episodes)]


@unittest.skipUnless((DATASET / "data").is_dir(), f"dataset not found at {DATASET}")
class TestRealDataset(unittest.TestCase):
    """Units and ranges of the relative features on real handheld data."""

    @classmethod
    def setUpClass(cls):
        """Compute the relative features of the first 20 episodes."""
        cls.episodes = _load_episodes()
        features = [episode_features(s, a, OBS_DELTAS, ACTION_DELTAS) for s, a in cls.episodes[:20]]
        cls.obs = np.concatenate([f[0] for f in features])
        cls.act = np.concatenate([f[1] for f in features])

    def test_finite_and_ranges(self):
        """Features are finite, rot6d entries are in [-1, 1], gripper_closed in [0, 1]."""
        self.assertTrue(np.isfinite(self.obs).all() and np.isfinite(self.act).all())
        self.assertLessEqual(np.abs(self.obs[..., 3:9]).max(), 1.0 + 1e-5)
        self.assertLessEqual(np.abs(self.obs[..., 10:]).max(), 1.0 + 1e-5)
        closed = self.act[..., 9]
        self.assertGreaterEqual(closed.min(), 0.0)
        self.assertLessEqual(closed.max(), 1.0)

    def test_motion_scale_is_metres_per_frame(self):
        """One 50 ms step moves a hand-held gripper millimetres to centimetres (metre units)."""
        step = np.linalg.norm(self.act[:, 1, :3], axis=-1)  # pose t+1 relative to pose t
        self.assertLess(float(np.percentile(step, 99)), 0.05)
        self.assertGreater(float(np.median(step)), 1e-4)

    def test_action_starts_at_current_pose(self):
        """Action index 0 is ``action[t-1] = state[t]``: the identity relative to the current pose."""
        identity = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
        inner = self.act[1:-1, 0, :9]  # away from the clamped episode start
        np.testing.assert_allclose(np.median(inner, axis=0), identity, atol=1e-4)

    def test_gripper_bimodal(self):
        """The teapot data has an open and a closed (holding) mode, mapped to 0 / ~0.5 closed."""
        closed = np.concatenate([1.0 - s[:, 6] for s, _ in self.episodes])
        self.assertLess(float(np.percentile(closed, 10)), 0.1)
        self.assertGreater(float(np.percentile(closed, 90)), 0.3)


if __name__ == "__main__":
    unittest.main()
