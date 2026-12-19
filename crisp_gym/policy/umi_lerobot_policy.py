"""Deploy a UMI relative-pose LeRobot policy (FastUMI data) with crisp_gym.

Used through ``crisp_gym/scripts/deploy_vla.py`` with ``--policy-config umi_config`` (see
``crisp_gym/scripts/deploy_umi.sh``). The control loop is the one of
:class:`~crisp_gym.policy.vla_lerobot_policy.VlaLerobotPolicy`: the deploy script calls the data
function at the recording rate, it observes the robot, steps the env and returns
``(observation, action)`` for recording. What differs:

- Feature construction and the relative -> absolute conversion run in the main process in
  :class:`crisp_gym.umi.deploy.UmiDeployAdapter` (pure numpy, unit tested); the spawned worker
  only runs :class:`crisp_gym.umi.inference.UmiPolicyRunner` on a ready observation window.
- The pose comes from ``env.robot.end_effector_pose`` (a rotation, not the env's axis-angle
  observation, whose sign "flip" is not a valid rotation change far from 180 degrees).
- The env must use ``orientation_representation: angle_axis``
  (``crisp_gym/config/envs/umi_gopro_panda.yaml``). Its ``use_relative_actions`` chooses how the
  predicted chunk reaches the robot: true (the YAML's default) sends the per-step changes, which
  the env adds to its last target as for crisp teleop policies; false sends absolute poses built
  on the measured pose at each prediction, as UMI's ``eval_real.py`` (docs/umi-lerobot.md, D23).
  A warning is logged when the target gets far from the arm.
- The gripper prediction goes through UMI's state machine (``-gb -gtao``) and becomes the crisp
  command 1.0 = close / 0.0 = open.
- Live images get UMI's gripper mask unless ``gripper_mask`` is false (like ``-ngm``). It is a
  parameter of this wrapper, set in the policy YAML or with ``--policy.gripper_mask=false``; that
  one ``--policy.`` key is taken out before the others go to the checkpoint's config.
- Every episode starts with the gripper open, as in UMI's ``eval_real.py``: :meth:`reset` (called
  by ``deploy_vla.py`` after homing) opens it and waits until it reads fully open
  (``open_gripper_on_reset``).

Design decisions are logged in docs/umi-lerobot.md.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
import traceback
from typing import TYPE_CHECKING, Any, Callable, Tuple

import numpy as np
from typing_extensions import override

from crisp_gym.policy.policy import Action, Observation, Policy, register_policy
from crisp_gym.umi.deploy import DEFAULT_ACTION_OFFSET_STEPS, UmiDeployAdapter, UmiDeployConfig
from crisp_gym.umi.gripper import GripperCommand, GripperLogicConfig
from crisp_gym.umi.inference import parse_override
from crisp_gym.util.gripper_command import open_gripper

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from crisp_gym.envs.manipulator_env import ManipulatorBaseEnv

logger = logging.getLogger(__name__)

IMAGE_PREFIX = "observation.images."
READY_TIMEOUT_S = 600.0
GRIPPER_OPEN_TIMEOUT_S = 3.0
GRIPPER_OPEN_POLL_S = 0.05


def _enum_value(value: Any) -> Any:
    """``Enum`` member -> its value; anything else unchanged."""
    return getattr(value, "value", value)


def check_env_for_umi(
    env: Any,
    image_keys: list[str],
    image_shapes: dict[str, tuple[int, ...]] | None = None,
    expected_fps: float | None = None,
) -> tuple[list[str], list[str]]:
    """Check that an env can run a UMI policy.

    Args:
        env: The crisp_gym env (only ``config``, ``ctrl_type`` and ``cameras`` are read).
        image_keys: Policy image keys, e.g. ``["observation.images.front"]``.
        image_shapes: Policy image key -> (C, H, W) as trained, to compare camera resolutions.
        expected_fps: Frame rate of the training data, compared with the env's
            ``control_frequency``, which the deploy script sets from ``--fps``.

    Returns:
        ``(errors, warnings)``: errors make deployment wrong; warnings may degrade it.
    """
    errors: list[str] = []
    warnings: list[str] = []
    config = env.config
    ctrl_type = _enum_value(getattr(env, "ctrl_type", "cartesian"))
    if str(ctrl_type).lower() != "cartesian":
        errors.append(f"needs cartesian control, the env uses '{ctrl_type}' (drop --joint-control)")
    if _enum_value(config.orientation_representation) != "angle_axis":
        errors.append("set orientation_representation: angle_axis (actions are axis-angle)")
    if _enum_value(config.gripper_mode) not in ("absolute_binary", "absolute_continuous"):
        errors.append(
            f"gripper_mode {_enum_value(config.gripper_mode)} is not supported; use "
            "absolute_continuous (records the width) or absolute_binary"
        )
    cameras = {cam.config.camera_name: cam for cam in getattr(env, "cameras", [])}
    for key in image_keys:
        name = key.removeprefix(IMAGE_PREFIX)
        if name not in cameras:
            errors.append(f"no camera named '{name}' for policy input {key}")
            continue
        resolution = getattr(cameras[name].config, "resolution", None)
        if image_shapes and key in image_shapes and resolution is not None:
            trained_hw = tuple(image_shapes[key][-2:])
            if tuple(resolution) != trained_hw:
                warnings.append(
                    f"camera '{name}' resolution {tuple(resolution)} differs from the training "
                    f"images {trained_hw}"
                )
    if expected_fps and abs(float(config.control_frequency) - expected_fps) > 1e-6:
        warnings.append(
            f"deploy rate {float(config.control_frequency):g} Hz (--fps, FPS in deploy_umi.sh) "
            f"differs from the training data ({expected_fps:g} Hz)"
        )
    return errors, warnings


def ee_pose_matrix(pose: Any) -> np.ndarray:
    """crisp_py ``Pose`` (position + scipy rotation) -> 4x4 matrix."""
    mat = np.eye(4)
    mat[:3, :3] = pose.orientation.as_matrix()
    mat[:3, 3] = np.asarray(pose.position, dtype=np.float64)
    return mat


def open_gripper_and_wait(
    gripper: Any,
    open_width: float,
    timeout_s: float = GRIPPER_OPEN_TIMEOUT_S,
    poll_s: float = GRIPPER_OPEN_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Command the gripper open and wait until it reads at least ``open_width``.

    The command is :func:`crisp_gym.util.gripper_command.open_gripper`: with open/close status
    control it is ``set_target_status(False)``, the same call the env makes for an open action,
    which crisp_py keeps re-publishing. ``Gripper.open()`` publishes "open" once and leaves the
    stored status unchanged: after a close command, the re-published close closes the gripper
    again (docs/umi-lerobot.md, F7).

    Args:
        gripper: crisp_py ``Gripper`` (``config``, ``set_target_status`` / ``open`` and
            ``raw_value`` are used).
        open_width: Width [m] that counts as open.
        timeout_s: How long to wait.
        poll_s: Time between width readings.
        clock: Monotonic clock (replaceable in tests).
        sleep: Sleep function (replaceable in tests).

    Returns:
        True if the gripper reached ``open_width`` in time, False otherwise.
    """
    open_gripper(gripper)
    deadline = clock() + timeout_s
    while True:
        width = gripper.raw_value
        if width is not None and width >= open_width:
            return True
        if clock() >= deadline:
            return False
        sleep(poll_s)


def split_wrapper_overrides(
    overrides: dict | None,
    gripper_mask: bool,
    action_offset_steps: int = DEFAULT_ACTION_OFFSET_STEPS,
) -> tuple[dict, bool, int]:
    """Take the wrapper's own settings out of the ``--policy.`` overrides.

    ``gripper_mask`` and ``action_offset_steps`` belong to this wrapper; the rest is checkpoint
    config (e.g. ``num_inference_steps``).

    Args:
        overrides: ``--policy.key=value`` pairs of the deploy script (values may be strings).
        gripper_mask: The value from the policy YAML.
        action_offset_steps: The value from the policy YAML.

    Returns:
        The overrides for the checkpoint's policy config, and the gripper mask and action offset
        settings to use.
    """
    remaining = dict(overrides or {})
    if "gripper_mask" in remaining:
        value = parse_override(remaining.pop("gripper_mask"))
        if not isinstance(value, bool):
            raise ValueError(f"--policy.gripper_mask must be true or false, got {value!r}")
        gripper_mask = value
    if "action_offset_steps" in remaining:
        value = parse_override(remaining.pop("action_offset_steps"))
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"--policy.action_offset_steps must be an integer >= 0, got {value!r}")
        action_offset_steps = value
    return remaining, bool(gripper_mask), int(action_offset_steps)


def executed_window_warning(
    action_offset_steps: int, steps_per_inference: int, n_action_steps: int
) -> str | None:
    """Warning text if the executed window does not fit in the predicted chunk, else None.

    Args:
        action_offset_steps: Predicted steps skipped before the executed ones.
        steps_per_inference: Actions executed per prediction.
        n_action_steps: Actions the policy predicts per chunk.

    Returns:
        The warning text, or None when ``action_offset_steps + steps_per_inference`` fits.
    """
    if action_offset_steps + steps_per_inference <= n_action_steps:
        return None
    start = min(action_offset_steps, n_action_steps - 1)
    stop = min(start + steps_per_inference, n_action_steps)
    return (
        f"action_offset_steps={action_offset_steps} + steps_per_inference={steps_per_inference} "
        f"exceeds the {n_action_steps} predicted actions; executing chunk steps "
        f"{start}..{stop - 1} ({stop - start} actions) per prediction."
    )


def action_mode_text(relative_actions: bool) -> str:
    """One line for the log: how the predicted targets reach the robot."""
    if relative_actions:
        return (
            "per-step changes added to the env's last target (use_relative_actions: true, "
            "as crisp teleop policies, D23)"
        )
    return (
        "absolute poses from the measured pose at each prediction (use_relative_actions: false, "
        "as UMI's eval_real.py)"
    )


@register_policy("umi_lerobot_policy")
class UmiLerobotPolicy(Policy):
    """Runs a LeRobot policy trained by ``crisp_gym.umi.train`` on a crisp_gym env."""

    def __init__(
        self,
        pretrained_path: str,
        env: ManipulatorBaseEnv,
        overrides: dict | None = None,
        steps_per_inference: int = 8,
        action_offset_steps: int = DEFAULT_ACTION_OFFSET_STEPS,
        ee_to_tcp_xyz: list[float] | None = None,
        ee_to_tcp_rpy_deg: list[float] | None = None,
        gripper: dict | None = None,
        gripper_mask: bool = True,
        open_gripper_on_reset: bool = True,
        expected_fps: float | None = 20.0,
        device: str | None = None,
        warmup_runs: int = 3,
    ):
        """Start the inference worker and build the deploy adapter.

        Args:
            pretrained_path: ``pretrained_model`` directory of a ``crisp_gym.umi.train`` run.
            env: Cartesian crisp_gym env with angle-axis actions. Its ``use_relative_actions``
                chooses per-step changes (true, as crisp teleop policies) or absolute poses.
            overrides: Policy config overrides (``--policy.key=value`` of the deploy script),
                e.g. ``num_inference_steps``. ``gripper_mask`` and ``action_offset_steps`` are
                taken out and override the arguments below.
            steps_per_inference: Actions executed per prediction (UMI ``-si``).
            action_offset_steps: Predicted steps skipped before the executed ones; 7 executes
                the poses t+8 .. t+15 of each chunk, like UMI's ``eval_real.py`` (D22).
            ee_to_tcp_xyz: End-effector -> UMI TCP translation [m]; default (0, 0, 0.09).
            ee_to_tcp_rpy_deg: End-effector -> UMI TCP rotation (xyz Euler, degrees).
            gripper: Fields of :class:`crisp_gym.umi.gripper.GripperLogicConfig`.
            gripper_mask: Black out the gripper region of live images, as UMI's ``eval_real.py``
                without ``-ngm``. Must match the training data.
            open_gripper_on_reset: At each episode start, open the gripper and wait until it
                reads at least ``gripper.gripper_max_width`` (fully open for the policy), as
                UMI's eval opens it before every episode.
            expected_fps: Training frame rate; a different deploy rate (``--fps``, which sets
                the env's ``control_frequency``) is warned about. None disables the check.
            device: Inference device (default: CUDA if available).
            warmup_runs: Dummy predictions after loading, so the first real one is not slow.
        """
        overrides, gripper_mask, action_offset_steps = split_wrapper_overrides(
            overrides, gripper_mask, action_offset_steps
        )
        self.env = env
        context = mp.get_context("spawn")
        self.parent_conn, child_conn = context.Pipe()
        self.inf_proc = context.Process(
            target=umi_inference_worker,
            kwargs={
                "conn": child_conn,
                "pretrained_path": pretrained_path,
                "overrides": dict(overrides or {}),
                "device": device,
                "warmup_runs": warmup_runs,
            },
            daemon=True,
        )
        self.inf_proc.start()
        child_conn.close()
        info = self._wait_until_ready()
        logger.info("[UMI] Policy loaded: %s", info)

        errors, warnings = check_env_for_umi(
            env, list(info["image_shapes"]), info["image_shapes"], expected_fps
        )
        for message in warnings:
            logger.warning("[UMI] %s", message)
        if errors:
            self.shutdown()
            raise ValueError("Env config can not run a UMI policy:\n- " + "\n- ".join(errors))

        relative_actions = bool(env.config.use_relative_actions)
        deploy_config = UmiDeployConfig(
            n_obs_steps=info["n_obs_steps"],
            steps_per_inference=steps_per_inference,
            action_offset_steps=action_offset_steps,
            relative_actions=relative_actions,
            gripper=GripperLogicConfig(**(gripper or {})),
            gripper_mask=gripper_mask,
        )
        if ee_to_tcp_xyz is not None:
            deploy_config.ee_to_tcp_xyz = tuple(ee_to_tcp_xyz)
        if ee_to_tcp_rpy_deg is not None:
            deploy_config.ee_to_tcp_rpy_deg = tuple(ee_to_tcp_rpy_deg)
        message = executed_window_warning(
            action_offset_steps, steps_per_inference, info["n_action_steps"]
        )
        if message is not None:
            logger.warning("[UMI] %s", message)
        self.adapter = UmiDeployAdapter(deploy_config)
        self.open_gripper_on_reset = bool(open_gripper_on_reset)
        self.image_keys = list(info["image_shapes"])
        logger.info("[UMI] Deploy config: %s", deploy_config)
        logger.info("[UMI] Actions: %s", action_mode_text(relative_actions))

    def _wait_until_ready(self) -> dict:
        """Block until the worker has loaded the policy; raise if it failed."""
        deadline = time.time() + READY_TIMEOUT_S
        while time.time() < deadline:
            if self.parent_conn.poll(1.0):
                kind, payload = self.parent_conn.recv()
                if kind == "ready":
                    return payload
                self.inf_proc.join(timeout=5)
                raise RuntimeError(f"UMI inference worker failed to start:\n{payload}")
            if not self.inf_proc.is_alive():
                raise RuntimeError("UMI inference worker exited before it was ready")
        raise TimeoutError("UMI inference worker did not become ready in time")

    def _predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Send one observation window to the worker and wait for the chunk."""
        self.parent_conn.send(("predict", inputs))
        kind, payload = self.parent_conn.recv()
        if kind != "chunk":
            raise RuntimeError(f"UMI inference failed:\n{payload}")
        return payload

    @override
    def make_data_fn(self, task_description: str) -> Callable[[], Tuple[Observation, Action]]:
        """Data function for the recording manager: observe, act, return what to record."""
        logger.info("[UMI] Task '%s' (the policy is not language conditioned).", task_description)

        def _fn() -> tuple[Observation, Action]:
            obs_raw: Observation = self.env.get_obs()
            ee_pose = ee_pose_matrix(self.env.robot.end_effector_pose)
            width = float(self.env.gripper.raw_value)
            images = {key: obs_raw[key] for key in self.image_keys}
            predictions = self.adapter.num_predictions
            action = self.adapter.act(ee_pose, width, images, self._predict)
            if self.adapter.num_predictions != predictions:
                decision = self.adapter.gripper.last_decision
                if decision is not GripperCommand.HOLD:
                    logger.info("[UMI] Gripper %s", decision.value)
            try:
                self.env.step(action, block=False)
            except Exception as e:
                logger.exception(f"Error during environment step: {e}")
            self._check_target_gap(ee_pose)
            return obs_raw, action

        return _fn

    def _check_target_gap(self, ee_pose: np.ndarray) -> None:
        """Warn when the env's target gets far from the measured pose (log, never raise)."""
        try:
            target = ee_pose_matrix(self.env.robot.target_pose)
        except Exception:  # no target yet
            return
        message = self.adapter.gap_monitor.check(target, ee_pose)
        if message is not None:
            logger.warning("[UMI] %s", message)

    @override
    def reset(self) -> None:
        """Start a new episode: open the gripper; the next observation becomes the start pose."""
        if self.open_gripper_on_reset:
            self._open_gripper()
        self.adapter.reset()
        self.parent_conn.send(("reset", None))

    def _open_gripper(self) -> None:
        """Open the gripper before the first observation of the episode (log, never raise)."""
        open_width = self.adapter.config.gripper.gripper_max_width
        start = time.monotonic()
        try:
            opened = open_gripper_and_wait(
                self.env.gripper, open_width, timeout_s=GRIPPER_OPEN_TIMEOUT_S
            )
        except Exception:
            logger.exception("[UMI] Could not open the gripper at the episode start.")
            return
        width = self.env.gripper.raw_value
        if not opened:
            logger.warning(
                "[UMI] Gripper not open after %.1f s (width %s m, open = %.4f m); the episode "
                "starts with the gripper as it is.",
                GRIPPER_OPEN_TIMEOUT_S,
                None if width is None else round(float(width), 4),
                open_width,
            )
        elif time.monotonic() - start > GRIPPER_OPEN_POLL_S:
            logger.info(
                "[UMI] Opened the gripper (%.1f s, width %.4f m).", time.monotonic() - start, width
            )

    @override
    def shutdown(self) -> None:
        """Stop the inference worker."""
        if self.inf_proc.is_alive():
            try:
                self.parent_conn.send(None)
            except (BrokenPipeError, OSError):
                pass
            self.inf_proc.join(timeout=10)


def umi_inference_worker(
    conn: Connection,
    pretrained_path: str,
    overrides: dict,
    device: str | None,
    warmup_runs: int,
) -> None:
    """Inference process: load the policy, then answer ``("predict", inputs)`` with chunks.

    Protocol (tuples over ``conn``): sends ``("ready", info)`` or ``("error", traceback)`` once;
    then for ``("predict", inputs)`` replies ``("chunk", array (K, 10))`` or
    ``("error", traceback)``; ``("reset", None)`` resets the policy; ``None`` stops.
    """
    from crisp_gym.util.setup_logger import setup_logging

    setup_logging()
    log = logging.getLogger(__name__)
    try:
        try:
            from lerobot.utils.import_utils import register_third_party_plugins

            register_third_party_plugins()
        except ImportError:
            log.warning("[UMI] Could not register LeRobot third-party plugins.")
        from crisp_gym.umi.inference import UmiPolicyRunner

        runner = UmiPolicyRunner(pretrained_path, device=device, overrides=overrides)
        info = {
            "n_obs_steps": runner.n_obs_steps,
            "n_action_steps": int(runner.config.n_action_steps),
            "image_shapes": runner.image_shapes,
            "device": str(runner.device),
        }
        dummy = _dummy_inputs(runner)
        timings = []
        for _ in range(max(0, warmup_runs)):
            start = time.perf_counter()
            runner.predict(dummy)
            timings.append(time.perf_counter() - start)
        if timings:
            info["warmup_ms"] = round(1000 * float(np.median(timings)), 1)
        conn.send(("ready", info))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        conn.close()
        return

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        kind, payload = msg
        if kind == "reset":
            runner.reset()
            continue
        try:
            conn.send(("chunk", runner.predict(payload)))
        except Exception:
            log.exception("[UMI] Inference failed")
            conn.send(("error", traceback.format_exc()))
    conn.close()
    log.info("[UMI] Inference worker shutting down")


def _dummy_inputs(runner: Any) -> dict[str, np.ndarray]:
    """Zero observation window with the policy's shapes, for warm-up."""
    from crisp_gym.umi.relative_features import STATE_DIM

    n = runner.n_obs_steps
    inputs = {"observation.state": np.zeros((n, STATE_DIM), dtype=np.float32)}
    for key, (_, height, width) in runner.image_shapes.items():
        inputs[key] = np.zeros((n, height, width, 3), dtype=np.uint8)
    return inputs
