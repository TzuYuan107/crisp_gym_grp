"""Tests for crisp_gym.umi.convert_crisp_dataset (teleop-umi recording -> absolute UMI schema).

A small synthetic dataset in the crisp_gym recording layout (Euler cartesian pose, gripper width
in metres, a non-square camera, crisp_meta.json) is converted, then checked against poses
computed independently with scipy, and finally fed through the UMI training wrapper.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from lerobot.datasets import LeRobotDataset
    from scipy.spatial.transform import Rotation

    from crisp_gym.umi import convert_crisp_dataset as conv
    from crisp_gym.umi.dataset import UmiRelativeDataset
    from crisp_gym.umi.gripper import UMI_GRIPPER_MAX_WIDTH
    from crisp_gym.umi.image_mask import apply_gripper_mask

    _MISSING = None
except ModuleNotFoundError as e:
    _MISSING = e.name

CAMERA = "gopro"
CAMERA_SHAPE = (48, 80, 3)  # non-square, like 1080x1920
CRISP_META = {
    "control_type": "CARTESIAN",
    "env_config": {
        "gripper_mode": "GripperMode.ABSOLUTE_CONTINUOUS",
        "orientation_representation": "OrientationRepresentation.EULER",
        "use_relative_actions": True,
    },
}


def _camera_image(t: int) -> np.ndarray:
    """Left/right thirds dark, center bright: the center crop must keep only the bright part."""
    image = np.zeros(CAMERA_SHAPE, dtype=np.uint8)
    image[:, 16:64] = (t * 7) % 200 + 50
    return image


def make_crisp_recording(root: Path, lengths: tuple[int, ...] = (12, 9), fps: int = 20) -> dict:
    """Write a crisp-style recording; return the per-frame ground truth."""
    names_cart = ["x", "y", "z", "roll", "pitch", "yaw"]
    features = {
        "observation.state.cartesian": {"dtype": "float32", "shape": (6,), "names": names_cart},
        "observation.state.gripper": {"dtype": "float32", "shape": (1,), "names": ["gripper"]},
        "observation.state": {"dtype": "float32", "shape": (7,), "names": names_cart + ["gripper"]},
        "action": {"dtype": "float32", "shape": (7,), "names": names_cart + ["gripper"]},
        f"observation.images.{CAMERA}": {
            "dtype": "image",
            "shape": CAMERA_SHAPE,
            "names": ["height", "width", "channels"],
        },
    }
    dataset = LeRobotDataset.create(
        repo_id="local/crisp_teleop_umi", fps=fps, features=features, root=root, use_videos=False
    )
    rng = np.random.default_rng(7)
    truth = {"cartesian": [], "width": [], "episode": []}
    for episode, length in enumerate(lengths):
        for t in range(length):
            cart = np.concatenate(
                [rng.uniform(-0.5, 0.5, 3), [np.pi - 0.2 + 0.05 * t, 0.1 * rng.normal(), 0.3]]
            ).astype(np.float32)
            width = np.float32(0.07 * t / length)  # up to beyond the max width (clipped)
            dataset.add_frame(
                {
                    "observation.state.cartesian": cart,
                    "observation.state.gripper": np.array([width], dtype=np.float32),
                    "observation.state": np.concatenate([cart, [width]]).astype(np.float32),
                    "action": np.zeros(7, dtype=np.float32),
                    f"observation.images.{CAMERA}": _camera_image(t),
                    "task": "pick up the teapot",
                }
            )
            truth["cartesian"].append(cart)
            truth["width"].append(width)
            truth["episode"].append(episode)
        dataset.save_episode()
    dataset.finalize()
    (root / "meta" / "crisp_meta.json").write_text(json.dumps(CRISP_META))
    return {k: np.asarray(v) for k, v in truth.items()}


@unittest.skipIf(_MISSING is not None, f"missing dependency: {_MISSING}")
class TestConvertCrispDataset(unittest.TestCase):
    """Conversion of a synthetic teleop-umi recording."""

    @classmethod
    def setUpClass(cls):
        """Record and convert once."""
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.truth = make_crisp_recording(root / "src")
        cls.source = LeRobotDataset("local/crisp_teleop_umi", root=root / "src", return_uint8=True)
        cls.config = conv.ConvertConfig(image_size=32, use_videos=False)
        cls.converted = conv.convert(
            cls.source, "local/teleop_umi_schema", root / "dst", cls.config
        )
        cls.dst_root = root / "dst"

    @classmethod
    def tearDownClass(cls):
        """Delete the temporary files."""
        cls.tmp.cleanup()

    def _column(self, key: str) -> np.ndarray:
        """A vector column of the converted dataset as (N, D)."""
        return np.stack(self.converted.hf_dataset.data.column(key).to_numpy(zero_copy_only=False))

    def test_schema(self):
        """Same features as FastUMI's converter, same fps, episodes and tasks."""
        self.assertEqual(
            self.converted.features["observation.state"]["names"],
            list(conv.SOURCE_STATE_NAMES),
        )
        self.assertEqual(self.converted.features["observation.images.front"]["shape"], (32, 32, 3))
        self.assertEqual(self.converted.fps, 20)
        self.assertEqual(self.converted.num_episodes, 2)
        self.assertEqual(len(self.converted), 21)
        self.assertEqual(self.converted[0]["task"], "pick up the teapot")
        notes = json.loads((self.dst_root / "meta" / "umi_conversion.json").read_text())
        self.assertEqual(notes["orientation_representation"], "euler")
        self.assertIs(notes["config"]["gripper_mask"], True)

    def test_tcp_pose(self):
        """State pose = end-effector pose (scipy Euler xyz) moved 0.09 m along its own z axis."""
        state = self._column("observation.state")
        cart = self.truth["cartesian"].astype(np.float64)
        rot = Rotation.from_euler("xyz", cart[:, 3:6])
        expected_pos = cart[:, :3] + rot.apply([0.0, 0.0, 0.09])
        np.testing.assert_allclose(state[:, :3], expected_pos, atol=1e-5)
        got = Rotation.from_rotvec(state[:, 3:6].astype(np.float64))
        self.assertLess(float(np.max((got.inv() * rot).magnitude())), 1e-5)

    def test_gripper_fraction(self):
        """Width [m] / max width, clipped to [0, 1] (1 = open)."""
        state = self._column("observation.state")
        expected = np.clip(self.truth["width"] / UMI_GRIPPER_MAX_WIDTH, 0, 1)
        np.testing.assert_allclose(state[:, 6], expected, atol=1e-6)

    def test_action_is_next_state(self):
        """action[t] = state[t+1] inside an episode; the last frame repeats itself."""
        state = self._column("observation.state")
        action = self._column("action")
        episode = self.truth["episode"]
        for t in range(len(state)):
            last = t + 1 == len(state) or episode[t + 1] != episode[t]
            np.testing.assert_array_equal(action[t], state[t] if last else state[t + 1])

    def test_image_center_crop_and_mask(self):
        """Center crop keeps the bright center; then UMI's gripper mask, as for FastUMI data."""
        item = self.converted[3]
        image = conv.to_hwc_uint8(item["observation.images.front"])
        self.assertEqual(image.shape, (32, 32, 3))
        center = np.full((32, 32, 3), (3 * 7) % 200 + 50, dtype=np.uint8)
        np.testing.assert_array_equal(image, apply_gripper_mask(center))

    def test_gripper_mask_off(self):
        """gripper_mask=False keeps the cropped frame as it is."""
        config = conv.ConvertConfig(image_size=32, use_videos=False, gripper_mask=False)
        root = Path(self.tmp.name) / "dst_unmasked"
        converted = conv.convert(self.source, "local/teleop_umi_unmasked", root, config)
        image = conv.to_hwc_uint8(converted[3]["observation.images.front"])
        np.testing.assert_array_equal(image, (3 * 7) % 200 + 50)

    def test_trains_with_umi_wrapper(self):
        """The converted dataset feeds UmiRelativeDataset like FastUMI data."""
        delta = {
            "observation.state": [-0.05, 0.0],
            "action": [i / 20 for i in range(-1, 15)],
        }
        dataset = LeRobotDataset(
            "local/teleop_umi_schema", root=self.dst_root, delta_timestamps=delta
        )
        umi = UmiRelativeDataset(dataset, start_pose_noise=0.0)
        sample = umi[5]
        self.assertEqual(tuple(sample["observation.state"].shape), (2, 16))
        self.assertEqual(tuple(sample["action"].shape), (16, 10))

    def test_rejects_binary_gripper(self):
        """A binary-gripper recording is refused (its gripper value is a status, not a width)."""
        meta = json.loads(json.dumps(CRISP_META))
        meta["env_config"]["gripper_mode"] = "GripperMode.ABSOLUTE_BINARY"
        with self.assertRaises(ValueError):
            conv.resolve_settings(meta, conv.ConvertConfig())

    def test_quaternion_and_axis_angle_inputs(self):
        """All crisp orientation representations give the same end-effector rotation."""
        rng = np.random.default_rng(1)
        rot = Rotation.random(5, random_state=1)
        pos = rng.normal(size=(5, 3))
        expected = rot.as_matrix()
        variants = {
            "euler": np.concatenate([pos, rot.as_euler("xyz")], axis=1),
            "angle_axis": np.concatenate([pos, rot.as_rotvec()], axis=1),
            "quaternion": np.concatenate([pos, rot.as_quat()], axis=1),
        }
        for name, cartesian in variants.items():
            mats = conv.cartesian_to_mats(cartesian, name)
            np.testing.assert_allclose(mats[:, :3, :3], expected, atol=1e-9, err_msg=name)
            np.testing.assert_allclose(mats[:, :3, 3], pos, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
