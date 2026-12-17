"""Tests for crisp_gym.util.gripper_command (gripper open that stays in force, umi-lerobot F7)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from crisp_gym.util.gripper_command import open_gripper
from tests.umi_test_utils import REPO_ROOT


class FakeGripper:
    """Records the crisp_py Gripper calls."""

    def __init__(self, use_binary_status_control: bool):
        """Configure the control mode like crisp_py's GripperConfig."""
        self.config = SimpleNamespace(use_binary_status_control=use_binary_status_control)
        self.calls: list[tuple] = []

    def set_target_status(self, status: bool) -> None:
        """Record the stored, re-published status command (True = close)."""
        self.calls.append(("set_target_status", status))

    def open(self) -> None:
        """Record a one-shot open."""
        self.calls.append(("open",))


class TestOpenGripper(unittest.TestCase):
    """open_gripper uses the command crisp_py keeps re-publishing."""

    def test_status_control_sets_the_stored_status(self):
        """With open/close status control the stored target status becomes open."""
        gripper = FakeGripper(use_binary_status_control=True)
        open_gripper(gripper)
        self.assertEqual(gripper.calls, [("set_target_status", False)])

    def test_position_control_uses_open(self):
        """With position control (no status publisher) it falls back to Gripper.open()."""
        gripper = FakeGripper(use_binary_status_control=False)
        open_gripper(gripper)
        self.assertEqual(gripper.calls, [("open",)])

    def test_no_gripper(self):
        """An env without a gripper is a no-op."""
        open_gripper(None)

    def test_scripts_open_the_follower_with_the_helper(self):
        """deploy_vla.py and both recording scripts no longer use the one-shot env.gripper.open()."""
        for name in (
            "deploy_vla.py",
            "record_gopro.py",
            "record_lerobot_format_leader_follower.py",
        ):
            with self.subTest(script=name):
                script = (REPO_ROOT / "crisp_gym" / "scripts" / name).read_text()
                self.assertNotIn("env.gripper.open()", script)
                self.assertIn("open_gripper(env.gripper)", script)

    def test_recording_scripts_keep_the_leader_one_shot(self):
        """The button-operated leader gripper keeps Gripper.open(), not the stored open command."""
        for name in ("record_gopro.py", "record_lerobot_format_leader_follower.py"):
            with self.subTest(script=name):
                script = (REPO_ROOT / "crisp_gym" / "scripts" / name).read_text()
                self.assertIn("leader.gripper.open()", script)
                self.assertNotIn("open_gripper(leader", script)


if __name__ == "__main__":
    unittest.main()
