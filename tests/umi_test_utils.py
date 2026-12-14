"""Shared helpers for the UMI tests (not a test module itself).

The reference implementation below is built from UMI's *own* functions
(``umi/common/pose_util.py`` and ``diffusion_policy/common/pose_repr_util.py``), loaded by file
path from the UMI repository, so the tests compare against the real UMI code instead of a copy.
Set ``UMI_REPO`` to point at another checkout; tests that need it are skipped when it is absent.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UMI_REPO = (
    REPO_ROOT.parents[1]
    / "umi_setup"
    / "master_thesis_difussion_il"
    / "src"
    / "universal_manipulation_interface"
)
UMI_REPO = Path(os.environ.get("UMI_REPO", DEFAULT_UMI_REPO))


def load_umi_module(relative_path: str) -> ModuleType | None:
    """Load one file of the UMI repo as a module, or return None if it is not available."""
    path = UMI_REPO / relative_path
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(f"umi_ref_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError:  # e.g. scipy missing
        return None
    return module


def random_poses(rng: np.random.Generator, n: int, max_angle: float = np.pi) -> np.ndarray:
    """Random poses (n, 6) ``[pos, axis-angle]`` with rotation angles up to ``max_angle``."""
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = rng.uniform(0.0, max_angle, size=(n, 1))
    pos = rng.uniform(-0.8, 0.8, size=(n, 3))
    return np.concatenate([pos, axis * angle], axis=-1)


def random_trajectory(rng: np.random.Generator, length: int) -> np.ndarray:
    """A smooth-ish random trajectory in the absolute UMI schema (length, 7)."""
    start = random_poses(rng, 1, max_angle=2.5)[0]
    steps = np.cumsum(rng.normal(scale=[0.01] * 3 + [0.03] * 3, size=(length, 6)), axis=0)
    pose = start + steps
    gripper = np.clip(0.75 + 0.3 * np.sin(np.linspace(0, 3, length)), 0.0, 1.0)
    return np.concatenate([pose, gripper[:, None]], axis=-1)


def make_synthetic_umi_dataset(
    root: Path,
    lengths: tuple[int, ...] = (23, 30, 19),
    image_shape: tuple[int, int, int] = (64, 64, 3),
    fps: int = 20,
    seed: int = 0,
) -> list[np.ndarray]:
    """Write a small LeRobot v3 dataset in the absolute UMI schema (like FastUMI's converter).

    ``action[t] = state[t+1]`` per episode, the last action repeats the last state. Images are
    stored as ``image`` features (no video encoder needed) and encode the frame index so tests
    can check alignment. Returns the per-episode state arrays (length, 7).
    """
    from lerobot.datasets import LeRobotDataset

    from crisp_gym.umi.relative_features import SOURCE_STATE_NAMES

    vec = {"dtype": "float32", "shape": (7,), "names": list(SOURCE_STATE_NAMES)}
    features = {
        "observation.state": dict(vec),
        "action": dict(vec),
        "observation.images.front": {
            "dtype": "image",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
    }
    dataset = LeRobotDataset.create(
        repo_id="local/umi_synthetic", fps=fps, features=features, root=root, use_videos=False
    )
    rng = np.random.default_rng(seed)
    episodes = []
    for length in lengths:
        state = random_trajectory(rng, length).astype(np.float32)
        action = np.concatenate([state[1:], state[-1:]], axis=0)
        for t in range(length):
            image = np.full(image_shape, t % 256, dtype=np.uint8)
            dataset.add_frame(
                {
                    "observation.state": state[t],
                    "action": action[t],
                    "observation.images.front": image,
                    "task": "pick up the teapot",
                }
            )
        dataset.save_episode()
        episodes.append(state)
    dataset.finalize()
    return episodes


def umi_reference_sample(
    pose_util: ModuleType,
    pose_repr_util: ModuleType,
    obs_source: np.ndarray,
    action_source: np.ndarray,
    start_pose6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute one sample exactly like UMI's ``UmiDataset.__getitem__`` (single robot).

    Returns the features in this repo's layout (state 16, action 10, gripper as 1 - width) so
    they can be compared element-wise with :func:`crisp_gym.umi.relative_features.sample_to_relative`.
    """
    pose_mat = pose_util.pose_to_mat(obs_source[:, :6])
    start_mat = pose_util.pose_to_mat(start_pose6)
    rel_start = pose_repr_util.convert_pose_mat_rep(
        pose_mat, base_pose_mat=start_mat, pose_rep="relative", backward=False
    )
    rot_wrt_start = pose_util.mat_to_pose10d(rel_start)[:, 3:]
    action_mat = pose_util.pose_to_mat(action_source[:, :6])
    obs_pose_mat = pose_repr_util.convert_pose_mat_rep(
        pose_mat, base_pose_mat=pose_mat[-1], pose_rep="relative", backward=False
    )
    action_pose_mat = pose_repr_util.convert_pose_mat_rep(
        action_mat, base_pose_mat=pose_mat[-1], pose_rep="relative", backward=False
    )
    obs_pose = pose_util.mat_to_pose10d(obs_pose_mat)
    action_pose = pose_util.mat_to_pose10d(action_pose_mat)
    state = np.concatenate([obs_pose, 1.0 - obs_source[:, 6:7], rot_wrt_start], axis=-1)
    action = np.concatenate([action_pose, 1.0 - action_source[:, 6:7]], axis=-1)
    return state, action
