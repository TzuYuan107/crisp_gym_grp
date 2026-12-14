"""The UMI relative-pose feature representation, shared by training and deployment.

This is the single source of truth for what the policy sees. Training
(:mod:`crisp_gym.umi.dataset`) and deployment (:mod:`crisp_gym.umi.deploy`) both call these
functions, so the two can not drift apart.

Input ("absolute UMI schema", as written by FastUMI's ``convert_zarr_to_lerobot.py`` and by
:mod:`crisp_gym.umi.convert_crisp_dataset`): one 7-vector per frame,
``[x, y, z, rx, ry, rz, gripper_width_normalized]``. The pose is the UMI TCP in an arbitrary
world frame (T265 odometry or the robot base); the gripper is the opening as a fraction of the
maximum width (1 = open).

Output, following UMI's ``umi.yaml`` (``obs_pose_repr`` / ``action_pose_repr`` = relative), with
``T_t`` the current (last observed) TCP pose and ``T_start`` the first pose of the episode:

- ``observation.state`` per observation step k (16 values)::

      [
          pos(inv(T_t) @ T_k)(3),
          rot6d(inv(T_t) @ T_k)(6),
          gripper_closed(1),
          rot6d(inv(T_start) @ T_k)(6),
      ]

- ``action`` per future step j (10 values)::

      [pos(inv(T_t) @ T_j)(3), rot6d(inv(T_t) @ T_j)(6), gripper_closed(1)]

``gripper_closed = 1 - gripper_width_normalized``: the policy uses the teleop polarity
(0 = open, 1 = closed, as ``observation.state.gripper`` / the gripper action in crisp_gym), see
docs/umi-lerobot.md, decision D7. The relative frame removes the world frame entirely, which is
what lets FastUMI data recorded in T265 odometry be executed in the robot base frame.
"""

from __future__ import annotations

import numpy as np

from crisp_gym.umi import pose_repr

# --- Absolute ("source") schema -------------------------------------------------------------------
SOURCE_STATE_NAMES = (
    "eef_pos_x",
    "eef_pos_y",
    "eef_pos_z",
    "eef_rot_axis_angle_x",
    "eef_rot_axis_angle_y",
    "eef_rot_axis_angle_z",
    "gripper_width_normalized",
)
SOURCE_DIM = len(SOURCE_STATE_NAMES)

# --- Relative ("policy") schema -------------------------------------------------------------------
_POS = ["eef_pos_rel_x", "eef_pos_rel_y", "eef_pos_rel_z"]
_ROT = [f"eef_rot6d_rel_{i}" for i in range(6)]
_ROT_START = [f"eef_rot6d_wrt_start_{i}" for i in range(6)]
STATE_NAMES = tuple(_POS + _ROT + ["gripper_closed"] + _ROT_START)
ACTION_NAMES = tuple(_POS + _ROT + ["gripper_closed"])
STATE_DIM = len(STATE_NAMES)  # 16
ACTION_DIM = len(ACTION_NAMES)  # 10

# 6D-rotation dimensions are not rescaled (UMI uses an identity normalizer for them). With
# LeRobot's MIN_MAX normalization this is done by setting their stats to min=-1, max=1.
STATE_IDENTITY_DIMS = tuple(range(3, 9)) + tuple(range(10, 16))
ACTION_IDENTITY_DIMS = tuple(range(3, 9))
GRIPPER_STATE_DIM = 9
GRIPPER_ACTION_DIM = 9


def width_to_closed(width_normalized: np.ndarray) -> np.ndarray:
    """Gripper opening fraction (1 = open) -> teleop polarity (0 = open, 1 = closed)."""
    return 1.0 - np.asarray(width_normalized)


def closed_to_width(closed: np.ndarray) -> np.ndarray:
    """Teleop polarity (0 = open, 1 = closed) -> gripper opening fraction (1 = open)."""
    return 1.0 - np.asarray(closed)


def source_to_mats(source: np.ndarray) -> np.ndarray:
    """Pose part of absolute-schema vectors (..., 7) as 4x4 matrices (..., 4, 4)."""
    source = np.asarray(source)
    if source.shape[-1] != SOURCE_DIM:
        raise ValueError(f"expected {SOURCE_DIM} values per frame, got shape {source.shape}")
    return pose_repr.pose_to_mat(source[..., :6])


def build_observation_state(
    obs_poses: np.ndarray,
    obs_width: np.ndarray,
    start_pose: np.ndarray,
) -> np.ndarray:
    """Relative observation features.

    Args:
        obs_poses: TCP poses of the observation window (..., T, 4, 4), oldest first; the last one
            is the current pose ``T_t``.
        obs_width: Gripper opening fraction (1 = open) for the same frames (..., T).
        start_pose: TCP pose at the start of the episode (..., 4, 4).

    Returns:
        ``observation.state`` features (..., T, 16), float32.
    """
    obs_poses = np.asarray(obs_poses, dtype=np.float64)
    current = obs_poses[..., -1:, :, :]
    rel = pose_repr.relative_to(current, obs_poses)
    wrt_start = pose_repr.relative_to(
        np.asarray(start_pose, dtype=np.float64)[..., None, :, :], obs_poses
    )
    closed = width_to_closed(np.asarray(obs_width, dtype=np.float64))[..., None]
    out = np.concatenate(
        [pose_repr.mat_to_pose9d(rel), closed, pose_repr.mat_to_rot6d(wrt_start[..., :3, :3])],
        axis=-1,
    )
    return out.astype(np.float32)


def build_action(
    current_pose: np.ndarray,
    action_poses: np.ndarray,
    action_width: np.ndarray,
) -> np.ndarray:
    """Relative action features.

    Args:
        current_pose: Current TCP pose ``T_t`` (..., 4, 4), i.e. the last observation frame.
        action_poses: Target TCP poses of the action chunk (..., H, 4, 4).
        action_width: Target gripper opening fraction (1 = open) (..., H).

    Returns:
        ``action`` features (..., H, 10), float32.
    """
    current = np.asarray(current_pose, dtype=np.float64)[..., None, :, :]
    rel = pose_repr.relative_to(current, np.asarray(action_poses, dtype=np.float64))
    closed = width_to_closed(np.asarray(action_width, dtype=np.float64))[..., None]
    return np.concatenate([pose_repr.mat_to_pose9d(rel), closed], axis=-1).astype(np.float32)


def action_to_absolute(
    current_pose: np.ndarray, action: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`build_action`: relative action chunk -> absolute TCP targets.

    Args:
        current_pose: TCP pose ``T_t`` (4, 4) at the time the chunk was predicted.
        action: Relative action features (H, 10) as returned by the policy (un-normalized).

    Returns:
        ``(target_poses (H, 4, 4), gripper_closed (H,))``. The gripper keeps the policy's
        continuous value; turning it into an open/close command is the deploy code's job.
    """
    action = np.asarray(action, dtype=np.float64)
    if action.shape[-1] != ACTION_DIM:
        raise ValueError(f"expected {ACTION_DIM} action values, got shape {action.shape}")
    targets = np.asarray(current_pose, dtype=np.float64) @ pose_repr.pose9d_to_mat(action[..., :9])
    return targets, action[..., GRIPPER_ACTION_DIM]


def sample_to_relative(
    obs_source: np.ndarray,
    action_source: np.ndarray,
    start_source: np.ndarray,
    start_noise: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one training sample from the absolute schema to the policy features.

    Args:
        obs_source: Observation window (T, 7), oldest first.
        action_source: Action chunk (H, 7); in the FastUMI dataset ``action[t] = state[t+1]``.
        start_source: First frame of the episode (7,).
        start_noise: Optional noise (6,) added to the start pose's ``[pos, axis-angle]`` before
            it is used (UMI's augmentation, ``umi_dataset.py``). Only its rotation part matters.

    Returns:
        ``(observation.state (T, 16), action (H, 10))``.
    """
    obs_source = np.asarray(obs_source, dtype=np.float64)
    action_source = np.asarray(action_source, dtype=np.float64)
    start = np.asarray(start_source, dtype=np.float64)[:6].copy()
    if start_noise is not None:
        start = start + np.asarray(start_noise, dtype=np.float64)
    obs_mats = source_to_mats(obs_source)
    state = build_observation_state(obs_mats, obs_source[:, 6], pose_repr.pose_to_mat(start))
    action = build_action(obs_mats[-1], source_to_mats(action_source), action_source[:, 6])
    return state, action
