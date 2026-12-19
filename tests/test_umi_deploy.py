"""Tests for the UMI deploy path (crisp_gym.umi.deploy and the crisp_gym policy wrapper's checks).

The central check: on the same trajectory, the deploy adapter builds exactly the observation
features the training dataset builds, and a policy that predicts the true relative chunk makes the
adapter command the true future end-effector poses. No robot, ROS bring-up or GPU is needed.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
import unittest
import unittest.mock
from types import SimpleNamespace

import numpy as np
import yaml

from crisp_gym.umi import pose_repr
from crisp_gym.umi.deploy import (
    TargetGapMonitor,
    UmiDeployAdapter,
    UmiDeployConfig,
    pose_deltas,
    target_gap,
)
from crisp_gym.umi.gripper import CLOSE_COMMAND, OPEN_COMMAND, UMI_GRIPPER_MAX_WIDTH
from crisp_gym.umi.image_mask import apply_gripper_mask
from crisp_gym.umi.relative_features import build_action, sample_to_relative
from tests.umi_test_utils import REPO_ROOT, random_trajectory

IMAGE_KEY = "observation.images.front"


def _ee_trajectory(rng: np.random.Generator, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Random end-effector poses (length, 4, 4) and gripper widths [m] (length,)."""
    source = random_trajectory(rng, length)
    widths = source[:, 6] * UMI_GRIPPER_MAX_WIDTH
    return pose_repr.pose_to_mat(source[:, :6]), widths


def _image(t: int) -> np.ndarray:
    """A tiny image that encodes the step index."""
    return np.full((8, 8, 3), t % 256, dtype=np.uint8)


def _apply_relative(target: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Move a target pose (4, 4) by a relative action like crisp's env: ``p += dp``, ``R = dR R``.

    ``ManipulatorBaseEnv.step`` with ``use_relative_actions`` and angle-axis adds the translation
    and composes ``Rotation.from_rotvec(dr) * R`` (base frame, applied on the left).
    """
    out = np.array(target, dtype=np.float64)
    out[:3, 3] = out[:3, 3] + np.asarray(action[:3], dtype=np.float64)
    rotation = pose_repr.rotvec_to_mat(np.asarray(action[3:6], dtype=np.float64))
    out[:3, :3] = rotation @ out[:3, :3]
    return out


class OraclePolicy:
    """Predicts the true relative chunk of a known trajectory (what a perfect policy would do)."""

    def __init__(self, tcp: np.ndarray, widths_fraction: np.ndarray, horizon: int = 15):
        """Store the true TCP trajectory and gripper opening fractions."""
        self.tcp = tcp
        self.widths = widths_fraction
        self.horizon = horizon
        self.t = 0
        self.calls: list[int] = []
        self.inputs: list[dict] = []

    def __call__(self, inputs: dict) -> np.ndarray:
        """Chunk of the steps t+1 .. t+horizon relative to the pose at step t."""
        self.calls.append(self.t)
        self.inputs.append(inputs)
        idx = np.minimum(np.arange(self.t + 1, self.t + 1 + self.horizon), len(self.tcp) - 1)
        return build_action(self.tcp[self.t], self.tcp[idx], self.widths[idx]).astype(np.float64)


class TestDeployAdapter(unittest.TestCase):
    """The adapter matches training features and reproduces the true targets."""

    def setUp(self):
        """A random trajectory with a non-trivial end-effector -> TCP transform."""
        rng = np.random.default_rng(3)
        self.length = 40
        self.ee, self.widths = _ee_trajectory(rng, self.length)
        self.config = UmiDeployConfig(
            ee_to_tcp_xyz=(0.01, -0.02, 0.09), ee_to_tcp_rpy_deg=(0.0, 0.0, 30.0)
        )
        self.tcp = self.ee @ self.config.ee_to_tcp
        self.fraction = self.widths / UMI_GRIPPER_MAX_WIDTH

    def _run(self, adapter: UmiDeployAdapter, oracle: OraclePolicy) -> list[np.ndarray]:
        """Drive the adapter over the trajectory like the control loop does."""
        actions = []
        for t in range(self.length):
            oracle.t = t
            actions.append(adapter.act(self.ee[t], self.widths[t], {IMAGE_KEY: _image(t)}, oracle))
        return actions

    def test_observation_matches_training(self):
        """Deploy observation.state == training observation.state for the same frames."""
        adapter = UmiDeployAdapter(self.config)
        adapter.reset()
        oracle = OraclePolicy(self.tcp, self.fraction)
        self._run(adapter, oracle)
        source = np.concatenate([pose_repr.mat_to_pose(self.tcp), self.fraction[:, None]], axis=-1)
        for t, inputs in zip(oracle.calls, oracle.inputs):
            obs_idx = [max(t - 1, 0), t]  # LeRobot clamps to the episode start
            expected_state, _ = sample_to_relative(source[obs_idx], source[[t]], source[0])
            np.testing.assert_allclose(inputs["observation.state"], expected_state, atol=1e-5)
            images = inputs[IMAGE_KEY]
            self.assertEqual(images.shape, (2, 8, 8, 3))
            self.assertEqual([int(images[0, 0, 0, 0]), int(images[1, 0, 0, 0])], obs_idx)

    def test_oracle_chunk_reproduces_future_poses(self):
        """Relative chunk -> absolute targets gives the true future poses, shifted by the offset."""
        for offset in (0, 7):
            with self.subTest(action_offset_steps=offset):
                config = dataclasses.replace(self.config, action_offset_steps=offset)
                adapter = UmiDeployAdapter(config)
                adapter.reset()
                oracle = OraclePolicy(self.tcp, self.fraction)
                actions = self._run(adapter, oracle)
                self.assertEqual(oracle.calls, list(range(0, self.length, 8)))
                for t, action in enumerate(actions):
                    base = t - t % 8  # step of the prediction this action came from
                    target = min(base + offset + (t - base) + 1, self.length - 1)
                    np.testing.assert_allclose(action[:3], self.ee[target, :3, 3], atol=1e-5)
                    rot = pose_repr.rotvec_to_mat(action[3:6].astype(np.float64))
                    np.testing.assert_allclose(rot, self.ee[target, :3, :3], atol=1e-5)
                    self.assertEqual(action.shape, (7,))
                    self.assertEqual(action.dtype, np.float32)

    def test_action_offset_window(self):
        """The executed window starts action_offset_steps into the chunk (default 7: t+8..t+15)."""
        self.assertEqual(UmiDeployConfig().action_offset_steps, 7)
        chunk = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.0], (15, 1))
        chunk[:, 0] = 0.001 * np.arange(1, 16)  # step k moves (k + 1) mm along the TCP x axis
        cases = {0: list(range(0, 8)), 7: list(range(7, 15)), 10: list(range(10, 15)), 20: [14]}
        for offset, steps in cases.items():
            with self.subTest(action_offset_steps=offset):
                adapter = UmiDeployAdapter(UmiDeployConfig(action_offset_steps=offset))
                adapter.observe(np.eye(4), 0.06, {IMAGE_KEY: _image(0)})
                if offset + 8 > 15:
                    with self.assertLogs("crisp_gym.umi.deploy", level="WARNING"):
                        adapter.apply_prediction(chunk)
                else:
                    adapter.apply_prediction(chunk)
                self.assertEqual(adapter.last_executed, (steps[0], steps[-1] + 1))
                moved = [float(adapter.next_action()[0]) for _ in steps]
                np.testing.assert_allclose(moved, chunk[steps, 0], atol=1e-6)
                self.assertTrue(adapter.needs_prediction)
        for bad in (-1, 2.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                UmiDeployConfig(action_offset_steps=bad)

    def test_action_offset_keeps_gripper_horizon(self):
        """The gripper logic sees the whole chunk and the first steps_per_inference, any offset."""
        chunk = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.0], (15, 1))
        for offset in (0, 7):
            with self.subTest(action_offset_steps=offset):
                adapter = UmiDeployAdapter(UmiDeployConfig(action_offset_steps=offset))
                adapter.observe(np.eye(4), 0.06, {IMAGE_KEY: _image(0)})
                with unittest.mock.patch.object(adapter.gripper, "update") as update:
                    adapter.apply_prediction(chunk)
                (closed,) = update.call_args.args
                self.assertEqual(closed.shape, (15,))
                self.assertEqual(update.call_args.kwargs, {"executed_steps": 8})

    def test_relative_actions_follow_the_true_path(self):
        """Per-step changes added to the env's target trace the true future poses (D23)."""
        config = dataclasses.replace(self.config, action_offset_steps=0, relative_actions=True)
        adapter = UmiDeployAdapter(config)
        adapter.reset()
        oracle = OraclePolicy(self.tcp, self.fraction)
        actions = self._run(adapter, oracle)
        self.assertEqual(oracle.calls, list(range(0, self.length, 8)))
        target = self.ee[0]  # crisp sets the target to the measured pose at the episode start
        for t, action in enumerate(actions):
            target = _apply_relative(target, action)
            np.testing.assert_allclose(target, self.ee[min(t + 1, self.length - 1)], atol=1e-5)
            self.assertEqual(action.dtype, np.float32)

    def test_relative_actions_rebuild_each_chunk(self):
        """The changes lead from the step before the executed window through its targets."""
        for offset in (0, 7):
            with self.subTest(action_offset_steps=offset):
                config = dataclasses.replace(
                    self.config, action_offset_steps=offset, relative_actions=True
                )
                adapter = UmiDeployAdapter(config)
                adapter.observe(self.ee[5], self.widths[5], {IMAGE_KEY: _image(5)})
                oracle = OraclePolicy(self.tcp, self.fraction)
                oracle.t = 5
                adapter.apply_prediction(oracle(adapter.policy_inputs()))
                start, stop = adapter.last_executed
                targets = adapter.last_targets_ee
                pose = targets[start - 1] if start > 0 else self.ee[5]
                for k in range(start, stop):
                    pose = _apply_relative(pose, adapter.next_action())
                    np.testing.assert_allclose(pose, targets[k], atol=1e-5)
                self.assertTrue(adapter.needs_prediction)

    def test_relative_actions_keep_going_when_the_arm_lags(self):
        """An arm that does not move: relative targets keep advancing, absolute ones start over."""
        chunk = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.0], (15, 1))
        chunk[:, 0] = 0.001 * np.arange(1, 16)  # step k is (k + 1) mm along the TCP x axis
        for relative, expected_mm in ((True, 16.0), (False, 8.0)):
            with self.subTest(relative_actions=relative):
                config = UmiDeployConfig(action_offset_steps=0, relative_actions=relative)
                adapter = UmiDeployAdapter(config)
                target = np.eye(4)
                for _ in range(16):  # two chunks of 8; the measured pose stays at the start
                    action = adapter.act(np.eye(4), 0.06, {IMAGE_KEY: _image(0)}, lambda _: chunk)
                    if relative:
                        target = _apply_relative(target, action)
                    else:
                        target = pose_repr.pose_to_mat(action[:6].astype(np.float64))
                self.assertEqual(adapter.num_predictions, 2)
                self.assertAlmostEqual(1000 * target[0, 3], expected_mm, places=3)

    def test_relative_actions_setting(self):
        """Absolute poses stay the adapter's default; the env's flag must be a boolean."""
        self.assertIs(UmiDeployConfig().relative_actions, False)
        for bad in ("true", 1, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                UmiDeployConfig(relative_actions=bad)

    def test_pose_deltas_and_target_gap(self):
        """pose_deltas inverts crisp's relative update; target_gap is in metres and degrees."""
        rng = np.random.default_rng(7)
        poses = pose_repr.pose_to_mat(random_trajectory(rng, 6)[:, :6])
        deltas = pose_deltas(poses[0], poses[1:])
        self.assertEqual(deltas.shape, (5, 6))
        pose = poses[0]
        for delta, expected in zip(deltas, poses[1:]):
            pose = _apply_relative(pose, delta)
            np.testing.assert_allclose(pose, expected, atol=1e-9)
        with self.assertRaises(ValueError):
            pose_deltas(poses[0], poses[1])
        moved = np.eye(4)
        moved[:3, 3] = [0.03, 0.04, 0.0]
        moved[:3, :3] = pose_repr.rotvec_to_mat(np.array([0.0, 0.0, np.radians(20.0)]))
        distance, angle = target_gap(moved, np.eye(4))
        self.assertAlmostEqual(distance, 0.05)
        self.assertAlmostEqual(angle, 20.0)

    def test_target_gap_monitor_warns_once_per_excursion(self):
        """One warning when the target first gets too far, again after it came back or a reset."""
        monitor = TargetGapMonitor()
        near, far = np.eye(4), np.eye(4)
        near[0, 3], far[0, 3] = 0.01, 0.06
        tilted = np.eye(4)
        tilted[:3, :3] = pose_repr.rotvec_to_mat(np.array([0.0, np.radians(20.0), 0.0]))
        results = [monitor.check(p, np.eye(4)) for p in (near, far, far, near, tilted)]
        self.assertEqual([r is not None for r in results], [False, True, False, False, True])
        self.assertIn("6.0 cm", results[1])
        self.assertIn("20.0 deg", results[4])
        monitor.reset()  # new episode
        self.assertIsNotNone(monitor.check(far, np.eye(4)))
        adapter = UmiDeployAdapter()
        adapter.gap_monitor.check(far, np.eye(4))
        adapter.reset()
        self.assertIsNotNone(adapter.gap_monitor.check(far, np.eye(4)))

    def test_start_pose_and_padding(self):
        """The first observation is the start pose and fills the whole history."""
        adapter = UmiDeployAdapter(self.config)
        adapter.observe(self.ee[0], self.widths[0], {IMAGE_KEY: _image(0)})
        np.testing.assert_allclose(adapter.start_pose, self.tcp[0])
        state = adapter.policy_inputs()["observation.state"]
        identity = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
        for k in range(2):
            np.testing.assert_allclose(state[k, :9], identity, atol=1e-6)
            np.testing.assert_allclose(state[k, 10:], identity[3:], atol=1e-6)
        self.assertAlmostEqual(float(state[0, 9]), 1.0 - self.fraction[0], places=5)

    def test_reset_starts_a_new_episode(self):
        """After reset the next observation becomes the new start pose and the queue is empty."""
        adapter = UmiDeployAdapter(self.config)
        oracle = OraclePolicy(self.tcp, self.fraction)
        oracle.t = 0
        adapter.act(self.ee[0], self.widths[0], {IMAGE_KEY: _image(0)}, oracle)
        self.assertFalse(adapter.needs_prediction)
        adapter.reset()
        self.assertTrue(adapter.needs_prediction)
        self.assertIsNone(adapter.start_pose)
        adapter.observe(self.ee[5], self.widths[5], {IMAGE_KEY: _image(5)})
        np.testing.assert_allclose(adapter.start_pose, self.tcp[5])

    def test_world_frame_invariance(self):
        """Moving the whole scene (robot base) changes the targets but not the policy input."""
        offset = pose_repr.make_transform((0.3, -0.2, 0.1), (10.0, -20.0, 45.0))
        inputs = []
        for ee in (self.ee, offset @ self.ee):
            adapter = UmiDeployAdapter(self.config)
            for t in range(3):
                adapter.observe(ee[t], self.widths[t], {IMAGE_KEY: _image(t)})
            inputs.append(adapter.policy_inputs()["observation.state"])
        np.testing.assert_allclose(inputs[0], inputs[1], atol=1e-5)

    def test_identity_chunk_holds_pose(self):
        """A zero-motion prediction commands the current end-effector pose."""
        adapter = UmiDeployAdapter(UmiDeployConfig())
        chunk = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.0], (15, 1))
        action = adapter.act(self.ee[4], 0.06, {IMAGE_KEY: _image(4)}, lambda _: chunk)
        np.testing.assert_allclose(action[:3], self.ee[4, :3, 3], atol=1e-6)
        rot = pose_repr.rotvec_to_mat(action[3:6].astype(np.float64))
        np.testing.assert_allclose(rot, self.ee[4, :3, :3], atol=1e-6)

    def test_default_tcp_offset_is_90mm_along_z(self):
        """Default X is a pure 0.09 m translation along the end-effector z axis."""
        expected = np.eye(4)
        expected[2, 3] = 0.09
        np.testing.assert_allclose(UmiDeployConfig().ee_to_tcp, expected)

    def test_gripper_command_from_chunk(self):
        """Closing predictions become the crisp close command (1.0) after the trend threshold."""
        adapter = UmiDeployAdapter(UmiDeployConfig(steps_per_inference=1))
        commands = []
        for t, closed in enumerate(np.linspace(0.0, 0.6, 12)):
            chunk = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, closed], (15, 1))
            action = adapter.act(
                self.ee[0], UMI_GRIPPER_MAX_WIDTH, {IMAGE_KEY: _image(t)}, lambda _, c=chunk: c
            )
            commands.append(float(action[6]))
        self.assertEqual(commands[0], OPEN_COMMAND)
        self.assertEqual(commands[-1], CLOSE_COMMAND)

    def test_width_fraction_is_clipped(self):
        """Measured widths outside [0, max] map into [0, 1]."""
        adapter = UmiDeployAdapter()
        self.assertEqual(adapter.width_fraction(0.08), 1.0)
        self.assertEqual(adapter.width_fraction(-0.001), 0.0)
        self.assertAlmostEqual(adapter.width_fraction(UMI_GRIPPER_MAX_WIDTH / 2), 0.5)

    def test_gripper_mask_on_by_default(self):
        """Live images reach the policy with UMI's gripper mask; the caller's array is unchanged."""
        rng = np.random.default_rng(5)
        image = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        original = image.copy()
        adapter = UmiDeployAdapter()
        self.assertTrue(adapter.config.gripper_mask)
        adapter.observe(self.ee[0], 0.05, {IMAGE_KEY: image})
        images = adapter.policy_inputs()[IMAGE_KEY]
        np.testing.assert_array_equal(images[-1], apply_gripper_mask(original))
        np.testing.assert_array_equal(image, original)

    def test_gripper_mask_off(self):
        """gripper_mask=False (like eval_real.py -ngm) passes images through unchanged."""
        rng = np.random.default_rng(6)
        image = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        adapter = UmiDeployAdapter(UmiDeployConfig(gripper_mask=False))
        adapter.observe(self.ee[0], 0.05, {IMAGE_KEY: image})
        np.testing.assert_array_equal(adapter.policy_inputs()[IMAGE_KEY][-1], image)

    def test_short_chunk_and_errors(self):
        """Fewer actions than steps_per_inference execute what is there; bad input raises."""
        adapter = UmiDeployAdapter(UmiDeployConfig(steps_per_inference=8, action_offset_steps=0))
        with self.assertRaises(RuntimeError):
            adapter.policy_inputs()
        adapter.observe(self.ee[0], 0.05, {IMAGE_KEY: _image(0)})
        with self.assertRaises(ValueError):
            adapter.apply_prediction(np.zeros((4, 7)))
        with self.assertLogs("crisp_gym.umi.deploy", level="WARNING"):
            adapter.apply_prediction(np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.0], (3, 1)))
        for _ in range(3):
            adapter.next_action()
        self.assertTrue(adapter.needs_prediction)


try:
    from scipy.spatial.transform import Rotation

    from crisp_gym.config.home import HomeConfig
    from crisp_gym.config.path import find_config
    from crisp_gym.policy.umi_lerobot_policy import (
        UmiLerobotPolicy,
        action_mode_text,
        check_env_for_umi,
        executed_window_warning,
        open_gripper_and_wait,
        split_wrapper_overrides,
    )
    from crisp_gym.umi.gripper import GripperLogicConfig

    _WRAPPER_ERROR = None
except ModuleNotFoundError as e:  # e.g. the lint-only "dev" environment
    _WRAPPER_ERROR = e.name


def _fake_env(**overrides: object) -> SimpleNamespace:
    """An object with the attributes check_env_for_umi reads, configured for UMI."""
    config = dict(
        use_relative_actions=False,
        orientation_representation=SimpleNamespace(value="angle_axis"),
        gripper_mode=SimpleNamespace(value="absolute_continuous"),
        control_frequency=20.0,
    )
    config.update({k: v for k, v in overrides.items() if k != "cameras" and k != "ctrl_type"})
    cameras = overrides.get(
        "cameras",
        [SimpleNamespace(config=SimpleNamespace(camera_name="front", resolution=[224, 224]))],
    )
    ctrl = overrides.get("ctrl_type", SimpleNamespace(value="cartesian"))
    return SimpleNamespace(config=SimpleNamespace(**config), cameras=cameras, ctrl_type=ctrl)


class _RobotWithoutTarget:
    """A crisp_py robot before its first pose: reading the target raises."""

    @property
    def target_pose(self) -> None:
        """Raise like crisp_py's ``Robot.target_pose`` before any pose arrived."""
        raise RuntimeError("The robot has not received any poses yet.")


def _deploy_script_value(name: str) -> str:
    """Value of ``NAME="..."`` or ``NAME=value`` in deploy_umi.sh's edit block."""
    script = (REPO_ROOT / "crisp_gym" / "scripts" / "deploy_umi.sh").read_text()
    match = re.search(rf'^{name}=(?:"([^"]*)"|(\S+))', script, flags=re.MULTILINE)
    if match is None:
        raise AssertionError(f"{name} not set in deploy_umi.sh")
    return match.group(1) if match.group(1) is not None else match.group(2)


class FakeGripper:
    """Records crisp_py Gripper calls; the width follows a scripted sequence of readings."""

    def __init__(self, widths: list[float | None], log: list | None = None):
        """Readings returned one per ``raw_value`` access; the last one repeats."""
        self.config = SimpleNamespace(use_binary_status_control=True)  # crisp_py default
        self.widths = list(widths)
        self.log = log if log is not None else []

    def open(self) -> None:
        """Record a one-shot open (what the UMI path must not rely on, F7)."""
        self.log.append(("open",))

    def set_target_status(self, status: bool) -> None:
        """Record the command (True = close, False = open)."""
        self.log.append(("set_target_status", status))

    @property
    def raw_value(self) -> float | None:
        """The next scripted width reading [m]."""
        return self.widths.pop(0) if len(self.widths) > 1 else self.widths[0]


class FakeClock:
    """Monotonic clock that advances only when ``sleep`` is called."""

    def __init__(self):
        """Start at t = 0."""
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        """Current time [s]."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance the clock instead of sleeping."""
        self.sleeps.append(seconds)
        self.now += seconds


class FakeConn:
    """Records what the policy sends to its inference worker."""

    def __init__(self, log: list):
        """Append sent messages to ``log``."""
        self.log = log

    def send(self, msg: object) -> None:
        """Record the message."""
        self.log.append(("send", msg))


@unittest.skipIf(_WRAPPER_ERROR is not None, f"missing dependency: {_WRAPPER_ERROR}")
class TestOpenGripperOnReset(unittest.TestCase):
    """Each episode starts with the gripper open, as in UMI's eval_real.py (D20)."""

    def test_waits_until_open(self):
        """The open command is the re-published target status; returns once the width is open."""
        gripper = FakeGripper([0.0, 0.03, 0.066])
        clock = FakeClock()
        opened = open_gripper_and_wait(gripper, 0.0652, clock=clock, sleep=clock.sleep)
        self.assertTrue(opened)
        self.assertEqual(gripper.log, [("set_target_status", False)])
        self.assertEqual(len(clock.sleeps), 2)

    def test_already_open_does_not_wait(self):
        """A gripper that is already open (the robot reads ~0.08 m) returns at once."""
        clock = FakeClock()
        gripper = FakeGripper([0.0799])
        self.assertTrue(open_gripper_and_wait(gripper, 0.0652, clock=clock, sleep=clock.sleep))
        self.assertEqual(clock.sleeps, [])

    def test_timeout(self):
        """A gripper that does not open (or has no reading yet) returns False after the timeout."""
        for widths in ([0.01], [None]):
            with self.subTest(widths=widths):
                clock = FakeClock()
                opened = open_gripper_and_wait(
                    FakeGripper(widths), 0.0652, timeout_s=1.0, clock=clock, sleep=clock.sleep
                )
                self.assertFalse(opened)
                self.assertGreaterEqual(clock.now, 1.0)
                self.assertLess(clock.now, 1.2)

    def _policy(self, open_gripper_on_reset: bool, widths: list[float]) -> tuple[object, list]:
        """A UmiLerobotPolicy without its inference worker, with fake gripper and pipe."""
        log: list = []
        policy = UmiLerobotPolicy.__new__(UmiLerobotPolicy)
        policy.env = SimpleNamespace(gripper=FakeGripper(widths, log))
        policy.adapter = UmiDeployAdapter(UmiDeployConfig())
        policy.parent_conn = FakeConn(log)
        policy.open_gripper_on_reset = open_gripper_on_reset
        return policy, log

    def test_reset_opens_before_the_episode(self):
        """reset() opens the gripper before the worker reset; the first observation sees it open."""
        policy, log = self._policy(True, [0.0799])
        policy.adapter.observe(np.eye(4), 0.0, {})  # state of the previous episode
        policy.reset()
        self.assertEqual(log, [("set_target_status", False), ("send", ("reset", None))])
        self.assertIsNone(policy.adapter.start_pose)

    def test_reset_without_opening(self):
        """open_gripper_on_reset false leaves the gripper alone."""
        policy, log = self._policy(False, [0.0])
        policy.reset()
        self.assertEqual(log, [("send", ("reset", None))])

    def test_reset_logs_when_the_gripper_stays_closed(self):
        """A gripper that does not open is a warning, not an error: the episode still starts."""
        policy, log = self._policy(True, [0.0])
        policy_module = "crisp_gym.policy.umi_lerobot_policy"
        with unittest.mock.patch(f"{policy_module}.GRIPPER_OPEN_TIMEOUT_S", 0.0):
            with unittest.mock.patch(f"{policy_module}.time.sleep"):
                with self.assertLogs(policy_module, level="WARNING"):
                    policy._open_gripper()


@unittest.skipIf(_WRAPPER_ERROR is not None, f"missing dependency: {_WRAPPER_ERROR}")
class TestPolicyWrapperConfig(unittest.TestCase):
    """Env checks and the shipped YAML configs of the UMI deploy path."""

    shapes = {IMAGE_KEY: (3, 224, 224)}

    def test_valid_env(self):
        """The intended env passes without errors or warnings, with relative or absolute actions."""
        for relative in (True, False):
            with self.subTest(use_relative_actions=relative):
                env = _fake_env(use_relative_actions=relative)
                errors, warnings = check_env_for_umi(env, [IMAGE_KEY], self.shapes, 20.0)
                self.assertEqual((errors, warnings), ([], []))

    def test_action_mode_text(self):
        """The start-up log names the env flag of each action mode (D23)."""
        self.assertIn("use_relative_actions: true", action_mode_text(True))
        self.assertIn("use_relative_actions: false", action_mode_text(False))

    def test_relative_actions_match_crisp_env_update(self):
        """The changes reproduce the targets with crisp's own update (scipy, as in env.step)."""
        rng = np.random.default_rng(11)
        poses = pose_repr.pose_to_mat(random_trajectory(rng, 5)[:, :6])
        position = poses[0, :3, 3].copy()
        orientation = Rotation.from_matrix(poses[0, :3, :3])
        for delta, expected in zip(pose_deltas(poses[0], poses[1:]), poses[1:]):
            position = position + delta[:3]
            orientation = Rotation.from_rotvec(delta[3:6]) * orientation
            np.testing.assert_allclose(position, expected[:3, 3], atol=1e-9)
            np.testing.assert_allclose(orientation.as_matrix(), expected[:3, :3], atol=1e-9)

    def test_target_gap_warning(self):
        """The wrapper warns when the env's target is far from the arm; a missing target is fine."""
        policy = UmiLerobotPolicy.__new__(UmiLerobotPolicy)
        policy.adapter = UmiDeployAdapter(UmiDeployConfig())
        target = SimpleNamespace(
            position=np.array([0.1, 0.0, 0.0]), orientation=Rotation.identity()
        )
        policy.env = SimpleNamespace(robot=SimpleNamespace(target_pose=target))
        with self.assertLogs("crisp_gym.policy.umi_lerobot_policy", level="WARNING") as logs:
            policy._check_target_gap(np.eye(4))
        self.assertIn("10.0 cm", logs.output[0])
        policy.adapter.reset()
        policy.env = SimpleNamespace(robot=_RobotWithoutTarget())
        policy._check_target_gap(np.eye(4))  # nothing to compare yet

    def test_invalid_envs(self):
        """Euler, joint control, no gripper or a missing camera are errors."""
        cases = [
            dict(orientation_representation=SimpleNamespace(value="euler")),
            dict(gripper_mode=SimpleNamespace(value="none")),
            dict(cameras=[]),
            dict(ctrl_type=SimpleNamespace(value="joint")),
        ]
        for case in cases:
            with self.subTest(case=case):
                errors, _ = check_env_for_umi(_fake_env(**case), [IMAGE_KEY], self.shapes, 20.0)
                self.assertEqual(len(errors), 1)

    def test_warnings(self):
        """A different camera resolution or control rate is a warning."""
        cam = SimpleNamespace(config=SimpleNamespace(camera_name="front", resolution=[256, 342]))
        env = _fake_env(cameras=[cam], control_frequency=15.0)
        errors, warnings = check_env_for_umi(env, [IMAGE_KEY], self.shapes, 20.0)
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 2)

    def test_policy_yaml_matches_wrapper(self):
        """Every key of umi_config.yaml is a parameter of the wrapper / gripper config."""
        path = find_config("policy/umi/umi_config.yaml")
        self.assertIsNotNone(path)
        config = yaml.safe_load(path.read_text())
        self.assertEqual(config.pop("name"), "umi_lerobot_policy")
        params = inspect.signature(UmiLerobotPolicy.__init__).parameters
        for key in config:
            self.assertIn(key, params)
        gripper = GripperLogicConfig(**config["gripper"])
        self.assertEqual(gripper, GripperLogicConfig())  # the YAML documents the defaults
        self.assertEqual(config["ee_to_tcp_xyz"], [0.0, 0.0, 0.09])
        self.assertIs(config["gripper_mask"], True)
        self.assertIs(config["open_gripper_on_reset"], True)
        self.assertEqual(config["action_offset_steps"], 7)
        self.assertEqual(params["action_offset_steps"].default, 7)

    def test_gripper_mask_override(self):
        """--policy.gripper_mask is the wrapper's switch, not a checkpoint config field."""
        overrides = {"gripper_mask": "false", "num_inference_steps": "8"}
        self.assertEqual(
            split_wrapper_overrides(overrides, True), ({"num_inference_steps": "8"}, False, 7)
        )
        self.assertEqual(overrides["gripper_mask"], "false")  # the caller's dict is not changed
        self.assertEqual(split_wrapper_overrides(None, True), ({}, True, 7))
        self.assertEqual(split_wrapper_overrides({"gripper_mask": "true"}, False), ({}, True, 7))
        with self.assertRaises(ValueError):
            split_wrapper_overrides({"gripper_mask": "sometimes"}, True)

    def test_action_offset_override(self):
        """--policy.action_offset_steps is a wrapper setting; it must be an integer >= 0."""
        overrides = {"action_offset_steps": "0", "num_inference_steps": "8"}
        self.assertEqual(
            split_wrapper_overrides(overrides, True, 7), ({"num_inference_steps": "8"}, True, 0)
        )
        self.assertEqual(split_wrapper_overrides({}, True, 5), ({}, True, 5))
        for bad in ("-1", "2.5", "true", "seven"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                split_wrapper_overrides({"action_offset_steps": bad}, True)

    def test_executed_window_warning(self):
        """A window past the predicted chunk is reported with the steps that do run."""
        self.assertIsNone(executed_window_warning(7, 8, 15))
        self.assertIsNone(executed_window_warning(0, 8, 15))
        self.assertIn("chunk steps 10..14 (5 actions)", executed_window_warning(10, 8, 15))
        self.assertIn("chunk steps 14..14 (1 actions)", executed_window_warning(20, 8, 15))

    def test_deploy_script_sets_action_offset(self):
        """deploy_umi.sh runs the UMI window (7) by default and passes it to the wrapper (D22)."""
        script = (REPO_ROOT / "crisp_gym" / "scripts" / "deploy_umi.sh").read_text()
        self.assertIn("\nACTION_OFFSET_STEPS=7 ", script)
        self.assertIn('"--policy.action_offset_steps=$ACTION_OFFSET_STEPS"', script)

    def test_deploy_script_sets_gripper_mask(self):
        """deploy_umi.sh turns the live mask on by default and passes it to the wrapper."""
        script = (REPO_ROOT / "crisp_gym" / "scripts" / "deploy_umi.sh").read_text()
        self.assertIn("\nGRIPPER_MASK=true", script)
        self.assertIn('"--policy.gripper_mask=$GRIPPER_MASK"', script)

    def test_policy_yaml_not_in_prompt_list(self):
        """The UMI config does not change deploy_vla.py's policy prompt (top-level files only)."""
        policy_dir = REPO_ROOT / "crisp_gym" / "config" / "policy"
        self.assertFalse((policy_dir / "umi_config.yaml").exists())

    def test_home_matches_umi_eval(self):
        """The UMI home poses are eval_real.sh's --home_joints (November and 2026-12-16)."""
        november = [1.4947, 0.2323, 0.2581, -2.5552, -1.3159, 1.4375, 0.4515]
        dec_16 = [1.6669, 0.5065, 0.2236, -2.3537, -1.3439, 1.4323, 0.5338]
        self.assertEqual(HomeConfig.UMI_EVAL.value, november)
        self.assertEqual(HomeConfig.UMI_EVAL_20261216.value, dec_16)

    def test_deploy_script_home(self):
        """deploy_umi.sh starts episodes at the 2026-12-16 UMI eval home (D19)."""
        name = _deploy_script_value("HOME_CONFIG")
        self.assertEqual(name, "UMI_EVAL_20261216")
        self.assertIn(name, HomeConfig.__members__)

    def test_env_yaml(self):
        """umi_gopro_panda builds the env config the UMI policy needs."""
        try:
            from crisp_gym.envs.manipulator_env_config import make_env_config
        except ModuleNotFoundError as e:
            self.skipTest(f"missing dependency: {e.name}")
        # deploy_vla.py passes --fps (FPS in deploy_umi.sh) as control_frequency; the env YAML
        # has no rate of its own. FPS must be the training rate, or check_env_for_umi warns.
        fps = float(_deploy_script_value("FPS"))
        config = make_env_config("umi_gopro_panda", control_frequency=fps)
        env = SimpleNamespace(config=config, cameras=[], ctrl_type="cartesian")
        env.cameras = [SimpleNamespace(config=c) for c in config.camera_configs]
        errors, warnings = check_env_for_umi(env, [IMAGE_KEY], self.shapes, 20.0)
        self.assertEqual((errors, warnings), ([], []))
        home = HomeConfig[_deploy_script_value("HOME_CONFIG")]
        self.assertEqual(list(config.robot_config.home_config), home.value)
        # Aligned with the crisp teleop follower (D23): relative actions, homing time.
        teleop = make_env_config("gopro_panda_follower")
        self.assertIs(config.use_relative_actions, True)
        self.assertEqual(config.use_relative_actions, teleop.use_relative_actions)
        # Own gains file from crisp_gym (D24, D25), not crisp's defaults. The teleop-umi record
        # follower uses the same file (D27); the other teleop followers keep crisp's defaults.
        control_dir = REPO_ROOT / "crisp_gym" / "config" / "control"
        self.assertEqual(
            config.cartesian_control_param_config,
            (control_dir / "umi_cartesian_impedance_clipped.yaml").resolve(),
        )
        self.assertEqual(
            teleop.cartesian_control_param_config, config.cartesian_control_param_config
        )
        self.assertEqual(config.robot_config.time_to_home, 6.0)
        self.assertEqual(config.robot_config.time_to_home, teleop.robot_config.time_to_home)


if __name__ == "__main__":
    unittest.main()
