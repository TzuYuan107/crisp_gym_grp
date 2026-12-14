"""Tests for crisp_gym.umi.pose_repr and crisp_gym.umi.relative_features.

Checked against scipy and against UMI's own pose_util / pose_repr_util (loaded from the UMI repo;
those checks are skipped if the repo is not next to this one, see tests/umi_test_utils.py).

Run with:
    pixi run -e jazzy-lerobot python -m unittest tests.test_umi_pose_repr -v
"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from crisp_gym.umi import pose_repr
from crisp_gym.umi import relative_features as rf
from tests.umi_test_utils import (
    load_umi_module,
    random_poses,
    random_trajectory,
    umi_reference_sample,
)

POSE_UTIL = load_umi_module("umi/common/pose_util.py")
POSE_REPR_UTIL = load_umi_module("diffusion_policy/common/pose_repr_util.py")


class TestRotationConversions(unittest.TestCase):
    """Numpy rotation helpers agree with scipy."""

    def setUp(self) -> None:
        """Create random rotations, including near-zero and near-pi angles."""
        rng = np.random.default_rng(0)
        self.rotvecs = random_poses(rng, 500)[:, 3:]
        axis = np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81])
        edge = [0.0, 1e-9, 1e-7, 1e-5, np.pi - 1e-6, np.pi]
        self.rotvecs = np.concatenate([self.rotvecs, np.outer(edge, axis)], axis=0)

    def test_rotvec_to_mat_matches_scipy(self) -> None:
        """Rodrigues formula equals scipy's from_rotvec."""
        np.testing.assert_allclose(
            pose_repr.rotvec_to_mat(self.rotvecs),
            Rotation.from_rotvec(self.rotvecs).as_matrix(),
            atol=1e-12,
        )

    def test_mat_to_rotvec_round_trip(self) -> None:
        """Matrix -> axis-angle gives the same rotation as the input."""
        mats = Rotation.from_rotvec(self.rotvecs).as_matrix()
        back = pose_repr.rotvec_to_mat(pose_repr.mat_to_rotvec(mats))
        np.testing.assert_allclose(back, mats, atol=1e-9)

    def test_mat_to_rotvec_matches_scipy_away_from_pi(self) -> None:
        """Away from the pi ambiguity, the axis-angle vector itself equals scipy's."""
        mats = Rotation.from_rotvec(self.rotvecs[:-2]).as_matrix()
        np.testing.assert_allclose(
            pose_repr.mat_to_rotvec(mats), Rotation.from_matrix(mats).as_rotvec(), atol=1e-9
        )

    def test_euler_matches_scipy(self) -> None:
        """Extrinsic xyz Euler angles match scipy (crisp_py's EULER representation)."""
        euler = np.random.default_rng(1).uniform(-np.pi, np.pi, size=(200, 3))
        np.testing.assert_allclose(
            pose_repr.euler_xyz_to_mat(euler),
            Rotation.from_euler("xyz", euler).as_matrix(),
            atol=1e-12,
        )

    def test_rot6d_round_trip_and_gram_schmidt(self) -> None:
        """rot6d -> matrix recovers the rotation; a perturbed 6-vector still gives a rotation."""
        mats = Rotation.from_rotvec(self.rotvecs).as_matrix()
        np.testing.assert_allclose(
            pose_repr.rot6d_to_mat(pose_repr.mat_to_rot6d(mats)), mats, atol=1e-12
        )
        noisy = pose_repr.mat_to_rot6d(mats) + np.random.default_rng(2).normal(
            scale=0.1, size=(len(mats), 6)
        )
        out = pose_repr.rot6d_to_mat(noisy)
        np.testing.assert_allclose(
            out @ np.swapaxes(out, -1, -2), np.broadcast_to(np.eye(3), out.shape), atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.det(out), 1.0, atol=1e-12)

    def test_invert_transform(self) -> None:
        """The rigid inverse equals the general matrix inverse."""
        mats = pose_repr.pose_to_mat(random_poses(np.random.default_rng(3), 100))
        np.testing.assert_allclose(
            pose_repr.invert_transform(mats), np.linalg.inv(mats), atol=1e-12
        )


@unittest.skipIf(POSE_UTIL is None or POSE_REPR_UTIL is None, "UMI repository not found")
class TestAgainstUmiCode(unittest.TestCase):
    """The feature conversion reproduces UMI's UmiDataset.__getitem__ exactly."""

    def test_pose_helpers_match_umi(self) -> None:
        """pose_to_mat / rot6d / pose9d agree with UMI's pose_util."""
        poses = random_poses(np.random.default_rng(4), 300)
        mats = pose_repr.pose_to_mat(poses)
        np.testing.assert_allclose(mats, POSE_UTIL.pose_to_mat(poses), atol=1e-12)
        np.testing.assert_allclose(
            pose_repr.mat_to_pose9d(mats), POSE_UTIL.mat_to_pose10d(mats), atol=1e-12
        )
        d9 = pose_repr.mat_to_pose9d(mats) + np.random.default_rng(5).normal(
            scale=0.05, size=(300, 9)
        )
        np.testing.assert_allclose(
            pose_repr.pose9d_to_mat(d9), POSE_UTIL.pose10d_to_mat(d9), atol=1e-12
        )

    def test_sample_matches_umi_dataset(self) -> None:
        """observation.state and action equal UmiDataset's output for random windows."""
        rng = np.random.default_rng(6)
        for _ in range(50):
            traj = random_trajectory(rng, 40)
            t = int(rng.integers(1, 20))
            obs = traj[t - 1 : t + 1]
            action = traj[t : t + 16]
            noise = rng.normal(scale=0.05, size=6)
            state, act = rf.sample_to_relative(obs, action, traj[0], start_noise=noise)
            ref_state, ref_act = umi_reference_sample(
                POSE_UTIL, POSE_REPR_UTIL, obs, action, traj[0, :6] + noise
            )
            np.testing.assert_allclose(state, ref_state, atol=1e-5)
            np.testing.assert_allclose(act, ref_act, atol=1e-5)

    def test_deploy_inverse_matches_umi_get_real_umi_action(self) -> None:
        """Relative -> absolute equals UMI's eval-time transform (convert_pose_mat_rep backward)."""
        rng = np.random.default_rng(7)
        base = POSE_UTIL.pose_to_mat(random_poses(rng, 1)[0])
        rel9 = pose_repr.mat_to_pose9d(pose_repr.pose_to_mat(random_poses(rng, 16, max_angle=0.5)))
        action = np.concatenate([rel9, rng.uniform(size=(16, 1))], axis=-1)
        targets, closed = rf.action_to_absolute(base, action)
        ref = POSE_REPR_UTIL.convert_pose_mat_rep(
            POSE_UTIL.pose10d_to_mat(rel9), base_pose_mat=base, pose_rep="relative", backward=True
        )
        np.testing.assert_allclose(targets, ref, atol=1e-12)
        np.testing.assert_allclose(closed, action[:, 9])


class TestRelativeFeatures(unittest.TestCase):
    """Properties of the representation that training and deployment rely on."""

    def test_layout_and_identity(self) -> None:
        """Shapes match the declared names; the current frame is the identity pose."""
        traj = random_trajectory(np.random.default_rng(8), 30)
        state, action = rf.sample_to_relative(traj[4:6], traj[5:21], traj[0])
        self.assertEqual(state.shape, (2, rf.STATE_DIM))
        self.assertEqual(action.shape, (16, rf.ACTION_DIM))
        self.assertEqual(len(rf.STATE_NAMES), 16)
        self.assertEqual(len(rf.ACTION_NAMES), 10)
        identity9 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
        np.testing.assert_allclose(state[-1, :9], identity9, atol=1e-6)
        np.testing.assert_allclose(action[0, :9], identity9, atol=1e-6)  # action[t] = pose t

    def test_gripper_polarity(self) -> None:
        """Gripper is 1 - width: an open gripper (width 1) is 0, a closed one is 1."""
        traj = random_trajectory(np.random.default_rng(9), 20)
        traj[:, 6] = np.linspace(1.0, 0.0, 20)
        state, action = rf.sample_to_relative(traj[0:2], traj[1:17], traj[0])
        np.testing.assert_allclose(state[:, rf.GRIPPER_STATE_DIM], 1.0 - traj[0:2, 6], atol=1e-6)
        np.testing.assert_allclose(action[:, rf.GRIPPER_ACTION_DIM], 1.0 - traj[1:17, 6], atol=1e-6)
        np.testing.assert_allclose(rf.closed_to_width(rf.width_to_closed(0.3)), 0.3)

    def test_invariant_to_world_frame(self) -> None:
        """Moving the whole trajectory (e.g. T265 frame -> robot base) leaves the features unchanged."""
        rng = np.random.default_rng(10)
        traj = random_trajectory(rng, 30)
        world = pose_repr.pose_to_mat(random_poses(rng, 1)[0])
        moved = traj.copy()
        moved[:, :6] = pose_repr.mat_to_pose(world @ rf.source_to_mats(traj))
        a = rf.sample_to_relative(traj[9:11], traj[10:26], traj[0])
        b = rf.sample_to_relative(moved[9:11], moved[10:26], moved[0])
        np.testing.assert_allclose(a[0], b[0], atol=1e-5)
        np.testing.assert_allclose(a[1], b[1], atol=1e-5)

    def test_round_trip_train_to_deploy(self) -> None:
        """build_action followed by action_to_absolute recovers the absolute targets."""
        traj = random_trajectory(np.random.default_rng(11), 30)
        mats = rf.source_to_mats(traj)
        action = rf.build_action(mats[9], mats[10:26], traj[10:26, 6])
        targets, closed = rf.action_to_absolute(mats[9], action)
        np.testing.assert_allclose(targets, mats[10:26], atol=1e-5)
        np.testing.assert_allclose(rf.closed_to_width(closed), traj[10:26, 6], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
