"""Tests for crisp_gym.umi.gripper: the continuous -> open/close gripper logic used at deploy.

The state machines are compared with UMI's own ``umi/common/gripper_grasp_logic.py`` (loaded by
file path) on random prediction sequences, so a drift from the logic the user evaluates with
(``eval_real.py -gb -gtao``) fails here.
"""

from __future__ import annotations

import unittest

import numpy as np

from crisp_gym.umi.gripper import (
    CLOSE_COMMAND,
    OPEN_COMMAND,
    UMI_GRIPPER_MAX_WIDTH,
    GripperCommand,
    GripperCommander,
    GripperGraspStateMachine,
    GripperLogicConfig,
    TrendAwareGripperStateMachine,
)
from tests.umi_test_utils import load_umi_module

UMI_LOGIC = load_umi_module("umi/common/gripper_grasp_logic.py")


def _width_sequence(rng: np.random.Generator, n: int) -> np.ndarray:
    """Predicted widths [m] that open and close a few times with noise, like real rollouts."""
    phases = np.repeat(rng.choice([0.03, 0.045, 0.062, 0.064], size=n // 10 + 1), 10)[:n]
    return phases + rng.normal(scale=0.002, size=n)


@unittest.skipIf(UMI_LOGIC is None, "UMI repository not found (set UMI_REPO)")
class TestAgainstUmi(unittest.TestCase):
    """The ported state machines decide exactly as UMI's on the same inputs."""

    def _compare(self, ours: object, theirs: object, widths: np.ndarray) -> None:
        """Feed both machines the same widths and compare every decision and state."""
        for width in widths:
            a = ours.update(float(width))
            b = theirs.update(float(width))
            self.assertEqual(a.value, b.value)
            self.assertEqual(ours.is_closed, theirs.is_closed)

    def test_threshold_machine_matches(self):
        """GripperGraspStateMachine (``-gb``) matches for several persistences."""
        rng = np.random.default_rng(0)
        for persistence in (1, 2, 3):
            for initial in (False, True):
                kwargs = dict(
                    close_threshold=0.060,
                    open_threshold=0.065,
                    close_persistence=persistence,
                    open_persistence=persistence,
                    initial_is_closed=initial,
                )
                self._compare(
                    GripperGraspStateMachine(**kwargs),
                    UMI_LOGIC.GripperGraspStateMachine(**kwargs),
                    _width_sequence(rng, 300),
                )

    def test_trend_machine_matches(self):
        """TrendAwareGripperStateMachine (``-gb -gtao``) matches, including the moving average."""
        rng = np.random.default_rng(1)
        for window in (1, 5):
            for rise in (0.0011, 0.002):
                for initial in (False, True):
                    kwargs = dict(
                        open_rise_threshold=rise,
                        close_fall_threshold=0.005,
                        mavg_window=window,
                        close_persistence=1,
                        open_persistence=1,
                        initial_is_closed=initial,
                    )
                    ours = TrendAwareGripperStateMachine(**kwargs)
                    theirs = UMI_LOGIC.TrendAwareGripperStateMachine(**kwargs)
                    self._compare(ours, theirs, _width_sequence(rng, 300))
                    self.assertAlmostEqual(ours.last_moving_average, theirs.last_moving_average)


class TestStateMachines(unittest.TestCase):
    """Behaviour of the state machines on hand-made inputs."""

    def test_threshold_hysteresis(self):
        """Closes below 0.060, holds in the dead zone, opens above 0.065."""
        machine = GripperGraspStateMachine()
        self.assertIs(machine.update(0.064), GripperCommand.HOLD)
        self.assertIs(machine.update(0.059), GripperCommand.GRASP)
        self.assertIs(machine.update(0.064), GripperCommand.HOLD)
        self.assertTrue(machine.is_closed)
        self.assertIs(machine.update(0.066), GripperCommand.OPEN)
        self.assertFalse(machine.is_closed)

    def test_trend_close_then_open(self):
        """A 5 mm fall of the moving average closes; a 1.1 mm rise reopens."""
        machine = TrendAwareGripperStateMachine(mavg_window=1)
        self.assertIs(machine.update(0.064), GripperCommand.HOLD)
        self.assertIs(machine.update(0.061), GripperCommand.HOLD)
        self.assertIs(machine.update(0.059), GripperCommand.GRASP)
        self.assertIs(machine.update(0.030), GripperCommand.HOLD)  # sets the closed baseline
        self.assertIs(machine.update(0.0305), GripperCommand.HOLD)
        self.assertIs(machine.update(0.0312), GripperCommand.OPEN)

    def test_invalid_arguments(self):
        """Bad thresholds are rejected."""
        with self.assertRaises(ValueError):
            GripperGraspStateMachine(close_threshold=0.07, open_threshold=0.06)
        with self.assertRaises(ValueError):
            TrendAwareGripperStateMachine(open_rise_threshold=0.0)
        with self.assertRaises(ValueError):
            GripperLogicConfig(logic="bang_bang")


class TestGripperCommander(unittest.TestCase):
    """The commander converts ``gripper_closed`` chunks to crisp commands (1 = close)."""

    def test_polarity(self):
        """Policy 1 = closed maps to command 1.0, which crisp turns into close (>= 0.5)."""
        commander = GripperCommander(GripperLogicConfig(logic="threshold"))
        commander.reset(measured_width=UMI_GRIPPER_MAX_WIDTH)
        self.assertEqual(commander.command, OPEN_COMMAND)
        self.assertIs(commander.update(np.ones(15), executed_steps=8), GripperCommand.GRASP)
        self.assertEqual(commander.command, CLOSE_COMMAND)
        self.assertGreaterEqual(commander.command, 0.5)
        self.assertIs(commander.update(np.zeros(15), executed_steps=8), GripperCommand.OPEN)
        self.assertEqual(commander.command, OPEN_COMMAND)
        self.assertLess(commander.command, 0.5)

    def test_closed_to_width(self):
        """0 = open is the full width and 1 = closed is zero width."""
        commander = GripperCommander(GripperLogicConfig())
        np.testing.assert_allclose(
            commander.closed_to_width(np.array([0.0, 0.5, 1.0])),
            [UMI_GRIPPER_MAX_WIDTH, UMI_GRIPPER_MAX_WIDTH / 2, 0.0],
        )

    def test_reset_seeds_state_from_measured_width(self):
        """A gripper measured closed starts closed (UMI's midpoint rule)."""
        commander = GripperCommander(GripperLogicConfig())
        commander.reset(measured_width=0.02)
        self.assertEqual(commander.command, CLOSE_COMMAND)
        commander.reset(measured_width=0.064)
        self.assertEqual(commander.command, OPEN_COMMAND)

    def test_threshold_uses_executed_steps_only(self):
        """``threshold`` averages only the executed steps, as UMI does for ``-gb``."""
        commander = GripperCommander(GripperLogicConfig(logic="threshold"))
        commander.reset(measured_width=UMI_GRIPPER_MAX_WIDTH)
        chunk = np.concatenate([np.full(8, 0.99), np.zeros(7)])  # closed now, open later
        self.assertIs(commander.update(chunk, executed_steps=8), GripperCommand.GRASP)

    def test_trend_uses_full_horizon(self):
        """``trend_aware`` aggregates the whole chunk (mean or max), as UMI does for ``-gtao``."""
        for aggregation, expected in (("mean", 0.5), ("max", 0.0)):
            commander = GripperCommander(
                GripperLogicConfig(trend_aggregation=aggregation, mavg_window=1)
            )
            commander.reset(measured_width=UMI_GRIPPER_MAX_WIDTH)
            commander.update(np.zeros(16), executed_steps=8)  # sets the open baseline
            commander.update(np.concatenate([np.ones(8), np.zeros(8)]), executed_steps=8)
            width = commander._machine.last_moving_average
            self.assertAlmostEqual(width, (1 - expected) * UMI_GRIPPER_MAX_WIDTH)

    def test_trend_closes_on_falling_prediction(self):
        """A prediction that moves towards closed triggers a grasp after the fall threshold."""
        commander = GripperCommander(GripperLogicConfig())
        commander.reset(measured_width=UMI_GRIPPER_MAX_WIDTH)
        decisions = [
            commander.update(np.full(15, closed), executed_steps=8)
            for closed in np.linspace(0.0, 0.5, 20)
        ]
        self.assertIn(GripperCommand.GRASP, decisions)
        self.assertEqual(commander.command, CLOSE_COMMAND)

    def test_passthrough(self):
        """``passthrough`` thresholds the first step at 0.5."""
        commander = GripperCommander(GripperLogicConfig(logic="passthrough"))
        commander.reset(measured_width=UMI_GRIPPER_MAX_WIDTH)
        commander.update(np.array([0.7, 0.0]), executed_steps=1)
        self.assertEqual(commander.command, CLOSE_COMMAND)
        commander.update(np.array([0.2, 1.0]), executed_steps=1)
        self.assertEqual(commander.command, OPEN_COMMAND)


if __name__ == "__main__":
    unittest.main()
