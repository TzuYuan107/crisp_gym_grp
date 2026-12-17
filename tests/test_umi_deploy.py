"""Tests for the UMI deploy path (crisp_gym.umi.deploy and the crisp_gym policy wrapper's checks).

The central check: on the same trajectory, the deploy adapter builds exactly the observation
features the training dataset builds, and a policy that predicts the true relative chunk makes the
adapter command the true future end-effector poses. No robot, ROS bring-up or GPU is needed.
"""

from __future__ import annotations

import inspect
import re
import unittest
import unittest.mock
from types import SimpleNamespace

import numpy as np
import yaml

from crisp_gym.umi import pose_repr
from crisp_gym.umi.deploy import UmiDeployAdapter, UmiDeployConfig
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
        """Relative chunk -> absolute targets returns the true future end-effector poses."""
        adapter = UmiDeployAdapter(self.config)
        adapter.reset()
        oracle = OraclePolicy(self.tcp, self.fraction)
        actions = self._run(adapter, oracle)
        self.assertEqual(oracle.calls, list(range(0, self.length, 8)))
        for t, action in enumerate(actions):
            base = t - t % 8  # step of the prediction this action came from
            target = min(base + (t - base) + 1, self.length - 1)
            np.testing.assert_allclose(action[:3], self.ee[target, :3, 3], atol=1e-5)
            rot = pose_repr.rotvec_to_mat(action[3:6].astype(np.float64))
            np.testing.assert_allclose(rot, self.ee[target, :3, :3], atol=1e-5)
            self.assertEqual(action.shape, (7,))
            self.assertEqual(action.dtype, np.float32)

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
        adapter = UmiDeployAdapter(UmiDeployConfig(steps_per_inference=8))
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
    from crisp_gym.config.home import HomeConfig
    from crisp_gym.config.path import find_config
    from crisp_gym.policy.umi_lerobot_policy import (
        UmiLerobotPolicy,
        check_env_for_umi,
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


def _deploy_script_value(name: str) -> str:
    """Value of ``NAME="..."`` in deploy_umi.sh's edit block."""
    script = (REPO_ROOT / "crisp_gym" / "scripts" / "deploy_umi.sh").read_text()
    match = re.search(rf'^{name}="([^"]*)"', script, flags=re.MULTILINE)
    if match is None:
        raise AssertionError(f"{name} not set in deploy_umi.sh")
    return match.group(1)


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
        """The intended env passes without errors or warnings."""
        errors, warnings = check_env_for_umi(_fake_env(), [IMAGE_KEY], self.shapes, 20.0)
        self.assertEqual((errors, warnings), ([], []))

    def test_invalid_envs(self):
        """Relative actions, Euler, joint control, no gripper or a missing camera are errors."""
        cases = [
            dict(use_relative_actions=True),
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

    def test_gripper_mask_override(self):
        """--policy.gripper_mask is the wrapper's switch, not a checkpoint config field."""
        overrides = {"gripper_mask": "false", "num_inference_steps": "8"}
        self.assertEqual(
            split_wrapper_overrides(overrides, True), ({"num_inference_steps": "8"}, False)
        )
        self.assertEqual(overrides["gripper_mask"], "false")  # the caller's dict is not changed
        self.assertEqual(split_wrapper_overrides(None, True), ({}, True))
        self.assertEqual(split_wrapper_overrides({"gripper_mask": "true"}, False), ({}, True))
        with self.assertRaises(ValueError):
            split_wrapper_overrides({"gripper_mask": "sometimes"}, True)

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
        config = make_env_config("umi_gopro_panda")
        env = SimpleNamespace(config=config, cameras=[], ctrl_type="cartesian")
        env.cameras = [SimpleNamespace(config=c) for c in config.camera_configs]
        errors, warnings = check_env_for_umi(env, [IMAGE_KEY], self.shapes, 20.0)
        self.assertEqual((errors, warnings), ([], []))
        home = HomeConfig[_deploy_script_value("HOME_CONFIG")]
        self.assertEqual(list(config.robot_config.home_config), home.value)


if __name__ == "__main__":
    unittest.main()
