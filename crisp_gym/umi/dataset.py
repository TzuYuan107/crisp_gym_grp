"""LeRobot dataset wrapper that turns absolute UMI poses into UMI's relative representation.

``UmiRelativeDataset`` wraps a ``LeRobotDataset`` whose ``observation.state`` and ``action`` use
the absolute UMI schema (see :mod:`crisp_gym.umi.relative_features`) and was loaded with
``delta_timestamps`` (an observation window and an action chunk). Every sample is converted with
:func:`crisp_gym.umi.relative_features.sample_to_relative`, exactly as UMI's
``UmiDataset.__getitem__`` does, because the relative frame changes with every sample and can
not be stored in the dataset.

The wrapper also exposes a ``meta`` object whose ``features`` and ``stats`` describe the
*relative* features, so that LeRobot builds the policy with the right shapes and fits its
normalizer to the relative values. Everything else is delegated to the wrapped dataset.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from crisp_gym.umi import relative_features as rf

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset

logger = logging.getLogger(__name__)

STATE_KEY = "observation.state"
ACTION_KEY = "action"
STATS_QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
DEFAULT_START_POSE_NOISE = 0.05  # UMI umi_dataset.py: N(0, 0.05) on the start pose's 6 numbers


def _feature_names(feature: dict) -> list[str]:
    names = feature.get("names")
    if isinstance(names, dict):  # some datasets store {"motors": [...]}
        names = next(iter(names.values()))
    return list(names or [])


def check_source_features(
    features: dict, state_key: str = STATE_KEY, action_key: str = ACTION_KEY
) -> None:
    """Raise if the dataset does not use the absolute UMI schema for state and action.

    Args:
        features: The dataset's ``meta.features``.
        state_key: Key of the absolute state.
        action_key: Key of the absolute action.

    Raises:
        ValueError: With a hint on how to convert the dataset.
    """
    for key in (state_key, action_key):
        if key not in features:
            raise ValueError(f"dataset has no '{key}' feature")
        names = _feature_names(features[key])
        if tuple(names) != rf.SOURCE_STATE_NAMES:
            raise ValueError(
                f"'{key}' must use the absolute UMI schema {list(rf.SOURCE_STATE_NAMES)}, got {names}. "
                "FastUMI data: convert with FastUMI_Data/convert_zarr_to_lerobot.sh. Data recorded with "
                "crisp_gym (e.g. teleop-umi): convert with `python -m crisp_gym.umi.convert_crisp_dataset`."
            )


def delta_indices(dataset: LeRobotDataset, key: str) -> list[int]:
    """Frame offsets that ``dataset`` returns for ``key`` (from its ``delta_timestamps``)."""
    timestamps = (dataset.delta_timestamps or {}).get(key)
    if not timestamps:
        raise ValueError(
            f"the dataset was loaded without delta_timestamps for '{key}'; the relative representation "
            "needs an observation window and an action chunk (lerobot-train sets them from the policy)."
        )
    return [int(round(ts * dataset.meta.fps)) for ts in timestamps]


def _numpy_column(table: Any, name: str) -> np.ndarray:
    """Read a column of a pyarrow table as a numpy array (list columns become 2D)."""
    return np.asarray(table.column(name).to_pylist(), dtype=np.float64)


def load_episode_arrays(dataset: LeRobotDataset) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Absolute state and action of every loaded episode, sorted by frame index.

    Reads only the parquet columns (no video decoding). Returns ``{episode_index: (state, action)}``.
    """
    table = dataset.hf_dataset.data  # underlying pyarrow table, no torch transform
    episodes = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
    frames = np.asarray(table.column("frame_index").to_pylist(), dtype=np.int64)
    state = _numpy_column(table, STATE_KEY)
    action = _numpy_column(table, ACTION_KEY)
    selected = set(dataset.episodes) if dataset.episodes is not None else None
    out = {}
    for ep in np.unique(episodes):
        if selected is not None and int(ep) not in selected:
            continue
        rows = np.flatnonzero(episodes == ep)
        rows = rows[np.argsort(frames[rows])]
        out[int(ep)] = (state[rows], action[rows])
    return out


def episode_features(
    state: np.ndarray,
    action: np.ndarray,
    obs_deltas: list[int],
    action_deltas: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Relative features for every frame of one episode, as the wrapper would return them.

    Windows are clamped to the episode exactly like LeRobot's ``delta_window`` (padding repeats
    the first / last frame). No start-pose noise.

    Returns:
        ``(observation.state (L, T, 16), action (L, H, 10))``.
    """
    n = len(state)
    t = np.arange(n)[:, None]
    obs_idx = np.clip(t + np.asarray(obs_deltas)[None, :], 0, n - 1)
    act_idx = np.clip(t + np.asarray(action_deltas)[None, :], 0, n - 1)
    state_mats = rf.source_to_mats(state)
    action_mats = rf.source_to_mats(action)
    obs = rf.build_observation_state(state_mats[obs_idx], state[obs_idx, 6], state_mats[0])
    act = rf.build_action(state_mats[obs_idx[:, -1]], action_mats[act_idx], action[act_idx, 6])
    return obs, act


def _stats(values: np.ndarray, identity_dims: tuple[int, ...]) -> dict[str, np.ndarray]:
    """LeRobot-style stats over rows of ``values`` (N, D); ``identity_dims`` map to [-1, 1]."""
    values = values.astype(np.float64)
    stats = {
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "count": np.array([len(values)]),
    }
    for q in STATS_QUANTILES:
        stats[f"q{int(round(q * 100)):02d}"] = np.quantile(values, q, axis=0)
    dims = list(identity_dims)
    # MIN_MAX maps [min, max] to [-1, 1], so min=-1 / max=1 is the identity (UMI leaves 6D
    # rotations un-normalized). MEAN_STD and QUANTILES get the same treatment.
    stats["min"][dims], stats["max"][dims] = -1.0, 1.0
    stats["mean"][dims], stats["std"][dims] = 0.0, 1.0
    for q in STATS_QUANTILES:
        key = f"q{int(round(q * 100)):02d}"
        stats[key][dims] = {0.01: -1.0, 0.10: -1.0, 0.50: 0.0, 0.90: 1.0, 0.99: 1.0}[q]
    return {k: v.astype(np.float32) for k, v in stats.items()}


def compute_relative_stats(
    episodes: dict[int, tuple[np.ndarray, np.ndarray]],
    obs_deltas: list[int],
    action_deltas: list[int],
) -> dict[str, dict[str, np.ndarray]]:
    """Normalization stats of the relative features over all frames and window steps.

    Like UMI's ``get_normalizer``, every (frame, step) pair is one row; 6D-rotation dimensions
    get identity stats.
    """
    obs_rows, act_rows = [], []
    for state, action in episodes.values():
        obs, act = episode_features(state, action, obs_deltas, action_deltas)
        obs_rows.append(obs.reshape(-1, rf.STATE_DIM))
        act_rows.append(act.reshape(-1, rf.ACTION_DIM))
    return {
        STATE_KEY: _stats(np.concatenate(obs_rows), rf.STATE_IDENTITY_DIMS),
        ACTION_KEY: _stats(np.concatenate(act_rows), rf.ACTION_IDENTITY_DIMS),
    }


def relative_features_schema(source_features: dict) -> dict:
    """Copy of the dataset features with ``observation.state`` and ``action`` replaced."""
    features = copy.deepcopy(source_features)
    features[STATE_KEY] = {
        "dtype": "float32",
        "shape": (rf.STATE_DIM,),
        "names": list(rf.STATE_NAMES),
    }
    features[ACTION_KEY] = {
        "dtype": "float32",
        "shape": (rf.ACTION_DIM,),
        "names": list(rf.ACTION_NAMES),
    }
    return features


class UmiDatasetMetadataView:
    """Metadata of the wrapped dataset, with relative ``features`` and ``stats``.

    Attribute access falls through to the wrapped ``LeRobotDatasetMetadata``. ``info`` is *not*
    rewritten (it still describes the files on disk).
    """

    def __init__(self, base_meta: Any, features: dict, stats: dict):
        """Create the view.

        Args:
            base_meta: The wrapped dataset's ``LeRobotDatasetMetadata``.
            features: Feature schema to report.
            stats: Stats to report.
        """
        self._base_meta = base_meta
        self._features = features
        self._stats = stats

    @property
    def features(self) -> dict:
        """Feature schema with relative ``observation.state`` and ``action``."""
        return self._features

    @property
    def stats(self) -> dict:
        """Stats with relative ``observation.state`` and ``action``."""
        return self._stats

    @stats.setter
    def stats(self, value: dict) -> None:
        self._stats = value

    @property
    def names(self) -> dict:
        """Names of the dimensions of every feature."""
        return {key: ft["names"] for key, ft in self._features.items()}

    @property
    def shapes(self) -> dict:
        """Shape of every feature."""
        return {key: tuple(ft["shape"]) for key, ft in self._features.items()}

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else to the wrapped metadata."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._base_meta, name)


class UmiRelativeDataset(torch.utils.data.Dataset):
    """A ``LeRobotDataset`` seen through UMI's relative-pose representation."""

    def __init__(
        self,
        dataset: LeRobotDataset,
        start_pose_noise: float = DEFAULT_START_POSE_NOISE,
        stats: dict | None = None,
    ):
        """Wrap ``dataset``.

        Args:
            dataset: A map-style ``LeRobotDataset`` in the absolute UMI schema, loaded with
                ``delta_timestamps`` for ``observation.state`` and ``action``.
            start_pose_noise: Std of the Gaussian noise added to the episode start pose (UMI's
                augmentation of ``rot_wrt_start``); 0 disables it.
            stats: Precomputed relative stats; computed from the dataset when None.
        """
        check_source_features(dataset.meta.features)
        self._base = dataset
        self._obs_deltas = delta_indices(dataset, STATE_KEY)
        self._action_deltas = delta_indices(dataset, ACTION_KEY)
        if self._obs_deltas[-1] != 0:
            raise ValueError(
                f"the last observation offset must be 0 (current frame), got {self._obs_deltas}"
            )
        self.start_pose_noise = float(start_pose_noise)

        episodes = load_episode_arrays(dataset)
        self._start_states = {ep: state[0].copy() for ep, (state, _) in episodes.items()}
        if stats is None:
            stats = compute_relative_stats(episodes, self._obs_deltas, self._action_deltas)
        merged_stats = copy.deepcopy(dataset.meta.stats) if dataset.meta.stats else {}
        merged_stats.update(stats)
        self._meta = UmiDatasetMetadataView(
            dataset.meta, relative_features_schema(dataset.meta.features), merged_stats
        )
        logger.info(
            "UMI relative dataset: %d episodes, obs offsets %s, action offsets %s..%s, start-pose noise %.3f",
            len(episodes),
            self._obs_deltas,
            self._action_deltas[0],
            self._action_deltas[-1],
            self.start_pose_noise,
        )

    @property
    def meta(self) -> UmiDatasetMetadataView:
        """Metadata describing the relative features."""
        return self._meta

    @property
    def features(self) -> dict:
        """Feature schema with relative ``observation.state`` and ``action``."""
        return self._meta.features

    @property
    def base_dataset(self) -> LeRobotDataset:
        """The wrapped dataset."""
        return self._base

    def __len__(self) -> int:
        """Number of frames."""
        return len(self._base)

    def _start_noise(self) -> np.ndarray | None:
        if self.start_pose_noise <= 0:
            return None
        # torch's RNG is re-seeded per DataLoader worker; numpy's global RNG is not.
        return (torch.randn(6, dtype=torch.float64) * self.start_pose_noise).numpy()

    def transform_item(self, item: dict) -> dict:
        """Replace absolute ``observation.state`` / ``action`` of one sample by relative ones."""
        obs = np.asarray(item[STATE_KEY], dtype=np.float64)
        action = np.asarray(item[ACTION_KEY], dtype=np.float64)
        squeeze = obs.ndim == 1
        if squeeze:
            obs = obs[None]
        episode = int(item["episode_index"])
        state, rel_action = rf.sample_to_relative(
            obs, action, self._start_states[episode], self._start_noise()
        )
        item[STATE_KEY] = torch.from_numpy(state[-1] if squeeze else state)
        item[ACTION_KEY] = torch.from_numpy(rel_action)
        return item

    def __getitem__(self, idx: int) -> dict:
        """One relative sample."""
        return self.transform_item(self._base[idx])

    def __getitems__(self, indices: list[int]) -> list[dict]:
        """A batch of relative samples (used by the DataLoader)."""
        if hasattr(self._base, "__getitems__"):
            items = self._base.__getitems__(indices)
        else:
            items = [self._base[i] for i in indices]
        return [self.transform_item(item) for item in items]

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else (episodes, num_frames, hf_dataset, ...) to the wrapped dataset."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._base, name)
