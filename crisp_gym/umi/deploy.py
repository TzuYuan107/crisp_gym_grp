"""Run a UMI relative-pose policy on the robot: observation history in, end-effector targets out.

This module has no ROS, crisp_py or torch dependency, so the whole deploy-time data path can be
tested offline. :class:`crisp_gym.policy.umi_lerobot_policy.UmiLerobotPolicy` feeds it the robot
state each control step and sends the returned action to a crisp_gym env with
``orientation_representation: angle_axis``. ``UmiDeployConfig.relative_actions`` must match the
env's ``use_relative_actions``; the wrapper sets it from the env.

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
3. Execute ``steps_per_inference`` of them (UMI ``-si 8``), starting ``action_offset_steps`` into
   the chunk: with the default 7 the poses t+8 .. t+15, the window UMI's ``eval_real.py`` reaches
   by dropping the steps already in the past and sending the rest ``robot_action_latency`` early
   (docs/umi-lerobot.md, D22). The gripper command is decided once per prediction by
   :class:`crisp_gym.umi.gripper.GripperCommander` from the whole predicted chunk.
4. With ``relative_actions`` (env ``use_relative_actions: true``, the ``umi_gopro_panda.yaml``
   default) the queued actions are the changes between consecutive targets. The env adds each one
   to its last target, as for crisp teleop policies, so a lagging arm is not set back to its
   measured pose at every chunk (D23). The first change of a chunk starts from the chunk step
   before the executed ones (from the measured pose when they start at step 0), so chunks join
   without a jump. Without it, the targets are absolute poses built on the measured pose ``T_t``,
   as in UMI's ``eval_real.py``.

The returned action is ``[x, y, z, rx, ry, rz, gripper]`` in the robot base frame, rotation as
axis-angle: an absolute end-effector pose, or with ``relative_actions`` the change from the
previous target (:func:`pose_deltas`). The gripper value is the crisp command (1.0 = close,
0.0 = open) in both cases.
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
DEFAULT_ACTION_OFFSET_STEPS = 7
DEFAULT_TARGET_GAP_WARN_M = 0.05
DEFAULT_TARGET_GAP_WARN_DEG = 15.0


def pose_deltas(previous: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-step changes that move ``previous`` through ``targets`` as crisp's env applies them.

    A crisp_gym env with ``use_relative_actions: true`` and ``angle_axis`` moves its target by
    ``p += dp`` and ``R = Rotation.from_rotvec(dr) * R``: translation and rotation in the robot base
    frame, the rotation applied on the left.

    Args:
        previous: Pose (4, 4) before the first target.
        targets: Poses (N, 4, 4).

    Returns:
        (N, 6) ``[dx, dy, dz, drx, dry, drz]``: ``p_k - p_{k-1}`` and the axis-angle of
        ``R_k @ R_{k-1}^T``, with ``previous`` as pose ``-1``.
    """
    previous = np.asarray(previous, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if previous.shape != (4, 4) or targets.ndim != 3 or targets.shape[1:] != (4, 4):
        raise ValueError(f"expected (4, 4) and (N, 4, 4), got {previous.shape} and {targets.shape}")
    chain = np.concatenate([previous[None], targets], axis=0)
    d_pos = chain[1:, :3, 3] - chain[:-1, :3, 3]
    d_rot = chain[1:, :3, :3] @ np.swapaxes(chain[:-1, :3, :3], -1, -2)
    return np.concatenate([d_pos, pose_repr.mat_to_rotvec(d_rot)], axis=-1)


def target_gap(target: np.ndarray, measured: np.ndarray) -> tuple[float, float]:
    """Distance [m] and rotation angle [deg] between two poses (4, 4)."""
    target = np.asarray(target, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    distance = float(np.linalg.norm(target[:3, 3] - measured[:3, 3]))
    rotation = pose_repr.mat_to_rotvec(measured[:3, :3].T @ target[:3, :3])
    return distance, float(np.degrees(np.linalg.norm(rotation)))


@dataclass
class TargetGapMonitor:
    """Reports when the commanded target gets far from the measured pose.

    With relative actions the target keeps moving even if the arm does not follow, for example
    when it is blocked by contact (crisp's error clip, 0.1 m / 0.5 rad, limits the force). The
    monitor reports each such excursion once, when it starts.
    """

    max_distance_m: float = DEFAULT_TARGET_GAP_WARN_M
    """Warn above this distance between target and arm [m]."""

    max_angle_deg: float = DEFAULT_TARGET_GAP_WARN_DEG
    """Warn above this rotation between target and arm [deg]."""

    _over: bool = field(default=False, init=False, repr=False)

    def reset(self) -> None:
        """Forget the current excursion (new episode)."""
        self._over = False

    def check(self, target: np.ndarray, measured: np.ndarray) -> str | None:
        """Warning text when the gap first exceeds a limit, else None.

        Args:
            target: Commanded end-effector pose (4, 4).
            measured: Measured end-effector pose (4, 4).

        Returns:
            The text on the first step over a limit; None while it stays over or when within.
        """
        distance, angle = target_gap(target, measured)
        over = distance > self.max_distance_m or angle > self.max_angle_deg
        message = None
        if over and not self._over:
            message = (
                f"Target is {100 * distance:.1f} cm / {angle:.1f} deg from the arm (warning above "
                f"{100 * self.max_distance_m:g} cm / {self.max_angle_deg:g} deg): the arm does not "
                "follow, e.g. blocked by contact."
            )
        self._over = over
        return message


@dataclass
class UmiDeployConfig:
    """Deploy-time parameters (the policy's own sizes come from its checkpoint)."""

    n_obs_steps: int = 2
    """Observation frames per prediction; must equal the policy's ``n_obs_steps``."""

    steps_per_inference: int = 8
    """Actions executed per prediction (UMI ``-si``); at most the number the policy returns."""

    action_offset_steps: int = DEFAULT_ACTION_OFFSET_STEPS
    """Predicted steps skipped before the executed ones. Executed are the chunk steps
    ``action_offset_steps`` .. ``action_offset_steps + steps_per_inference - 1``, i.e. the poses
    ``t + action_offset_steps + 1`` onwards (0 = from t+1). 7 runs t+8 .. t+15 like UMI's
    ``eval_real.py``, so the targets lead the arm (docs/umi-lerobot.md, D22)."""

    relative_actions: bool = False
    """Queue per-step changes instead of absolute poses, for an env with
    ``use_relative_actions: true``. The env adds each change to its last target, as for crisp
    teleop policies, so the target keeps moving while the arm lags (D23). False queues absolute
    poses built on the measured pose of the latest observation, as UMI's ``eval_real.py`` does.
    :class:`~crisp_gym.policy.umi_lerobot_policy.UmiLerobotPolicy` sets it from the env."""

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
        offset = self.action_offset_steps
        if isinstance(offset, bool) or not isinstance(offset, (int, np.integer)) or offset < 0:
            raise ValueError(f"action_offset_steps must be an integer >= 0, got {offset!r}")
        if not isinstance(self.relative_actions, (bool, np.bool_)):
            raise ValueError(
                f"relative_actions must be true or false, got {self.relative_actions!r}"
            )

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
        self.last_executed: tuple[int, int] | None = None
        self._warned_short_chunk = False
        self.gap_monitor = TargetGapMonitor()

    # --- episode state -------------------------------------------------------------------------
    def reset(self) -> None:
        """Forget the episode: history, start pose, queued actions and gripper state."""
        self._history.clear()
        self._queue.clear()
        self._start_tcp = None
        self.num_predictions = 0
        self.last_chunk = None
        self.last_targets_ee = None
        self.last_executed = None
        self.gap_monitor.reset()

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
                observation (step k is the pose t+k+1): the policy's prediction for the full
                remaining horizon. Steps ``action_offset_steps`` onwards are executed, at most
                ``steps_per_inference`` of them (at least the last step if the offset is past the
                end). All K feed the gripper logic, which also sees the first
                ``steps_per_inference`` as the executed horizon, as in UMI. With
                ``relative_actions`` the queued actions are the changes between consecutive
                targets, the first one from the step before the executed window.
        """
        if self._start_tcp is None:
            raise RuntimeError("observe() must be called before apply_prediction()")
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != ACTION_DIM or chunk.shape[0] < 1:
            raise ValueError(f"expected a chunk of shape (K, {ACTION_DIM}), got {chunk.shape}")
        n_steps = chunk.shape[0]
        start = min(int(self.config.action_offset_steps), n_steps - 1)
        stop = min(start + self.config.steps_per_inference, n_steps)
        if stop - start < self.config.steps_per_inference and not self._warned_short_chunk:
            logger.warning(
                "Policy returned %d actions: with action_offset_steps=%d only %d of "
                "steps_per_inference=%d are executed (chunk steps %d..%d).",
                n_steps,
                self.config.action_offset_steps,
                stop - start,
                self.config.steps_per_inference,
                start,
                stop - 1,
            )
            self._warned_short_chunk = True
        targets_tcp, gripper_closed = action_to_absolute(self._history[-1].tcp_pose, chunk)
        targets_ee = targets_tcp @ self._tcp_to_ee
        self.gripper.update(
            gripper_closed, executed_steps=min(self.config.steps_per_inference, n_steps)
        )
        command = self.gripper.command
        executed = targets_ee[start:stop]
        if self.config.relative_actions:
            if start > 0:
                previous = targets_ee[start - 1]
            else:
                previous = self._history[-1].tcp_pose @ self._tcp_to_ee
            poses = pose_deltas(previous, executed)
        else:
            poses = pose_repr.mat_to_pose(executed)
        self._queue.clear()
        for pose in poses:
            self._queue.append(np.concatenate([pose, [command]]).astype(np.float32))
        self.num_predictions += 1
        self.last_chunk = chunk
        self.last_targets_ee = targets_ee
        self.last_executed = (start, stop)

    def next_action(self) -> np.ndarray:
        """Pop the next action ``[x, y, z, rx, ry, rz, gripper]`` (base frame).

        The pose part is absolute, or with ``relative_actions`` the change from the previous target.
        """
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
            The action for the env, ``[x, y, z, rx, ry, rz, gripper]`` (see :meth:`next_action`).
        """
        self.observe(ee_pose, gripper_width, images)
        if self.needs_prediction:
            self.apply_prediction(predict(self.policy_inputs()))
        return self.next_action()
