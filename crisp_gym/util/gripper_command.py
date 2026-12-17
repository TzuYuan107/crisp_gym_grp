"""Gripper commands that stay in force with crisp_py's open/close status control.

crisp_py's ``Gripper`` stores the last ``set_target_status`` value and re-publishes it on the
status command topic at its ``publish_frequency`` (30 Hz by default). ``Gripper.open()`` publishes
"open" once and leaves that stored value unchanged. After a close command (an env action >= 0.5
sets the stored value to "close"), the re-published close closes the gripper again as soon as the
platform adapter sees it open (docs/umi-lerobot.md, F7; docs/teleoperation_classes.md, section 4).
Use :func:`open_gripper` instead of ``gripper.open()`` for a gripper that env actions drive
(``env.gripper``), outside the env's own action handling.

Not for a teleop leader's gripper (``leader.gripper``): the operator toggles it with the robot's
button and nothing stores a close command for it, so its one-shot ``open()`` is correct. Storing
"open" there would make crisp_py re-send it, which undoes every later button close.
"""

from __future__ import annotations

from typing import Any


def open_gripper(gripper: Any) -> None:
    """Open the gripper so that the command stays in force.

    With open/close status control (``config.use_binary_status_control``, the crisp_py default and
    what the ``absolute_binary`` / ``absolute_continuous`` env modes use) this sets the stored
    target status to open, which crisp_py keeps re-publishing. With position control it calls
    ``gripper.open()`` (target 1.0, also re-published). ``None`` (env without a gripper) is a
    no-op.

    Args:
        gripper: A crisp_py ``Gripper``, or None.
    """
    if gripper is None:
        return
    config = getattr(gripper, "config", None)
    if getattr(config, "use_binary_status_control", False):
        gripper.set_target_status(False)
    else:
        gripper.open()
