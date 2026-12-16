"""Run a UMI relative-pose policy on the robot: observation history in, absolute targets out.

This module has no ROS, crisp_py or torch dependency, so the whole deploy-time data path can be
tested offline. :class:`crisp_gym.policy.umi_lerobot_policy.UmiLerobotPolicy` feeds it the robot
state each control step and sends the returned action to a crisp_gym env configured with
``use_relative_actions: false`` and ``orientation_representation: angle_axis``.

Per control step (``UmiDeployAdapter.act``):

1. Observe: the end-effector pose ``T_ee`` (crisp: ``panda_hand_tcp``) is moved to the UMI TCP,
   ``T_tcp = T_ee @ X`` with ``X = ee_to_tcp`` (default: 0.09 m along z, see docs/umi-lerobot.md).
   With ``gripper_mask`` (default) the gripper region of each image is blacked out, as UMI's
   ``eval_real.py`` does without ``-ngm`` (:mod:`crisp_gym.umi.image_mask`). The first observation after :meth:`UmiDeployAdapter.reset` is the episode start pose, the
   reference of ``rot6d_wrt_start``. The history is padded with the first frame, as LeRobot does at
   the start of an episode during training.
2. When the queue of actions is empty, predict: build ``observation.state`` with the same
   function as training (:func:`crisp_gym.umi.relative_features.build_observation_state`), call the
   policy, turn the relative chunk into absolute TCP targets with the pose ``T_t`` of the latest
   observation, then back to end-effector targets ``T_ee = T_tcp @ inv(X)``.
3. Execute ``steps_per_inference`` of them (UMI ``-si 8``). The gripper command is decided once per
   prediction by :class:`crisp_gym.umi.gripper.GripperCommander` from the whole predicted chunk.

The returned action is ``[x, y, z, rx, ry, rz, gripper]``: an absolute end-effector pose in the
robot base frame (axis-angle) and the crisp gripper command (1.0 = close, 0.0 = open).
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from crisp_gym.umi import pose_repr
from crisp_gym.umi.gripper import GripperCommander, GripperLogicConfig
from crisp_gym.umi.image_mask import apply_gripper_mask
from crisp_gym.umi.relative_features import (
    ACTION_DIM,
    action_to_absolute,
    build_observation_state,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

STATE_KEY = "observation.state"
DEFAULT_EE_TO_TCP_XYZ = (0.0, 0.0, 0.09)
DEFAULT_EE_TO_TCP_RPY_DEG = (0.0, 0.0, 0.0)


@dataclass
class UmiDeployConfig:
    """Deploy-time parameters (the policy's own sizes come from its checkpoint)."""

    n_obs_steps: int = 2
    """Observation frames per prediction; must equal the policy's ``n_obs_steps``."""

    steps_per_inference: int = 8
    """Actions executed per prediction (UMI ``-si``); at most the number the policy returns."""

    ee_to_tcp_xyz: tuple[float, float, float] = DEFAULT_EE_TO_TCP_XYZ
    """Translation [m] from the robot end-effector frame to the UMI TCP, in the EE frame."""

    ee_to_tcp_rpy_deg: tuple[float, float, float] = DEFAULT_EE_TO_TCP_RPY_DEG
    """Rotation (extrinsic xyz Euler, degrees) from the end-effector frame to the UMI TCP."""

    gripper: GripperLogicConfig = field(default_factory=GripperLogicConfig)
    """How predicted gripper values become open / close commands."""

    gripper_mask: bool = True
    """Black out the gripper region of every live image (UMI ``eval_real.py`` without ``-ngm``).
    Must match the training data: True for datasets masked like UMI's, False for unmasked ones."""

    def __post_init__(self) -> None:
        """Validate the sizes."""
        if self.n_obs_steps < 1:
            raise ValueError("n_obs_steps must be at least 1")
        if self.steps_per_inference < 1:
            raise ValueError("steps_per_inference must be at least 1")

    @property
    def ee_to_tcp(self) -> np.ndarray:
        """``X``: 4x4 transform with ``T_tcp = T_ee @ X``."""
        return pose_repr.make_transform(self.ee_to_tcp_xyz, self.ee_to_tcp_rpy_deg)


@dataclass
class _Observation:
    """One control step's observation, already in the UMI TCP frame."""

    tcp_pose: np.ndarray
    width_fraction: float
    images: dict[str, np.ndarray]


class UmiDeployAdapter:
    """Stateful bridge between robot observations and a UMI relative-pose policy."""

    def __init__(self, config: UmiDeployConfig | None = None):
        """Create the adapter; call :meth:`reset` before each episode."""
        self.config = config if config is not None else UmiDeployConfig()
        self._ee_to_tcp = self.config.ee_to_tcp
        self._tcp_to_ee = pose_repr.invert_transform(self._ee_to_tcp)
        self.gripper = GripperCommander(self.config.gripper)
        self._history: deque[_Observation] = deque(maxlen=self.config.n_obs_steps)
        self._queue: deque[np.ndarray] = deque()
        self._start_tcp: np.ndarray | None = None
        self.num_predictions = 0
        self.last_chunk: np.ndarray | None = None
        self.last_targets_ee: np.ndarray | None = None

    # --- episode state -------------------------------------------------------------------------
    def reset(self) -> None:
        """Forget the episode: history, start pose, queued actions and gripper state."""
        self._history.clear()
        self._queue.clear()
        self._start_tcp = None
        self.num_predictions = 0
        self.last_chunk = None
        self.last_targets_ee = None

    @property
    def start_pose(self) -> np.ndarray | None:
        """TCP pose of the first observation of the episode (None before it)."""
        return self._start_tcp

    @property
    def needs_prediction(self) -> bool:
        """Whether the next :meth:`next_action` needs a new policy prediction first."""
        return not self._queue

    # --- observations --------------------------------------------------------------------------
    def width_fraction(self, gripper_width: float) -> float:
        """Measured gripper width [m] -> opening fraction (1 = open), as in the dataset."""
        max_width = self.config.gripper.gripper_max_width
        return float(np.clip(gripper_width / max_width, 0.0, 1.0))

    def observe(
        self,
        ee_pose: np.ndarray,
        gripper_width: float,
        images: Mapping[str, np.ndarray],
    ) -> None:
        """Add one control step's observation.

        Args:
            ee_pose: End-effector pose in the robot base frame, 4x4 matrix.
            gripper_width: Measured gripper width [m].
            images: Policy image key -> uint8 image (H, W, 3), RGB, at the policy's input size.
                With ``gripper_mask`` the adapter keeps a masked copy; the arrays passed in are
                not changed.
        """
        ee_pose = np.asarray(ee_pose, dtype=np.float64)
        if ee_pose.shape != (4, 4):
            raise ValueError(f"ee_pose must be a 4x4 matrix, got shape {ee_pose.shape}")
        if self.config.gripper_mask:
            stored = {key: apply_gripper_mask(np.asarray(img)) for key, img in images.items()}
        else:
            stored = {key: np.asarray(img) for key, img in images.items()}
        obs = _Observation(
            tcp_pose=ee_pose @ self._ee_to_tcp,
            width_fraction=self.width_fraction(gripper_width),
            images=stored,
        )
        if self._start_tcp is None:
            self._start_tcp = obs.tcp_pose.copy()
            self.gripper.reset(measured_width=float(gripper_width))
            for _ in range(self.config.n_obs_steps - 1):  # pad like LeRobot at episode start
                self._history.append(obs)
        self._history.append(obs)

    def policy_inputs(self) -> dict[str, np.ndarray]:
        """The policy input of the current history (no batch dimension).

        Returns:
            ``observation.state`` (n_obs_steps, 16) float32 and every image key
            (n_obs_steps, H, W, 3) uint8, oldest frame first.
        """
        if self._start_tcp is None:
            raise RuntimeError("observe() must be called before policy_inputs()")
        history = list(self._history)
        poses = np.stack([obs.tcp_pose for obs in history])
        widths = np.array([obs.width_fraction for obs in history])
        inputs = {STATE_KEY: build_observation_state(poses, widths, self._start_tcp)}
        for key in history[-1].images:
            inputs[key] = np.stack([obs.images[key] for obs in history])
        return inputs

    # --- actions -------------------------------------------------------------------------------
    def apply_prediction(self, chunk: np.ndarray) -> None:
        """Queue the actions of a new prediction made from the current history.

        Args:
            chunk: Un-normalized relative actions (K, 10) for the steps after the latest
                observation: the policy's prediction for the full remaining horizon, of which the
                first ``steps_per_inference`` are executed and all K feed the gripper logic.
        """
        if self._start_tcp is None:
            raise RuntimeError("observe() must be called before apply_prediction()")
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != ACTION_DIM or chunk.shape[0] < 1:
            raise ValueError(f"expected a chunk of shape (K, {ACTION_DIM}), got {chunk.shape}")
        n_exec = min(self.config.steps_per_inference, chunk.shape[0])
        if n_exec < self.config.steps_per_inference:
            logger.warning(
                "Policy returned %d actions, fewer than steps_per_inference=%d.",
                chunk.shape[0],
                self.config.steps_per_inference,
            )
        targets_tcp, gripper_closed = action_to_absolute(self._history[-1].tcp_pose, chunk)
        targets_ee = targets_tcp @ self._tcp_to_ee
        self.gripper.update(gripper_closed, executed_steps=n_exec)
        command = self.gripper.command
        self._queue.clear()
        for target in targets_ee[:n_exec]:
            pose = pose_repr.mat_to_pose(target)
            self._queue.append(np.concatenate([pose, [command]]).astype(np.float32))
        self.num_predictions += 1
        self.last_chunk = chunk
        self.last_targets_ee = targets_ee

    def next_action(self) -> np.ndarray:
        """Pop the next action ``[x, y, z, rx, ry, rz, gripper]`` (absolute, base frame)."""
        if not self._queue:
            raise RuntimeError("no queued action: call apply_prediction() first")
        return self._queue.popleft()

    def act(
        self,
        ee_pose: np.ndarray,
        gripper_width: float,
        images: Mapping[str, np.ndarray],
        predict: Callable[[dict[str, np.ndarray]], np.ndarray],
    ) -> np.ndarray:
        """One control step: observe, predict if the queue is empty, return the next action.

        Args:
            ee_pose: End-effector pose in the robot base frame, 4x4 matrix.
            gripper_width: Measured gripper width [m].
            images: Policy image key -> uint8 image (H, W, 3), RGB.
            predict: Maps :meth:`policy_inputs` to an un-normalized relative chunk (K, 10).

        Returns:
            The action for the env, ``[x, y, z, rx, ry, rz, gripper]``.
        """
        self.observe(ee_pose, gripper_width, images)
        if self.needs_prediction:
            self.apply_prediction(predict(self.policy_inputs()))
        return self.next_action()
