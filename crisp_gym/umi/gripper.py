"""Turn a UMI policy's continuous gripper prediction into open / close commands.

The Franka Hand is driven open/closed (crisp_py ``set_target_status``), but a UMI policy predicts a
continuous gripper value. This module ports the two hysteresis state machines of the UMI repo
(``umi/common/gripper_grasp_logic.py``, used by ``eval_real.py --gripper_binary``) unchanged, so
thresholds tuned on UMI rollouts keep their meaning:

- :class:`GripperGraspStateMachine` (``-gb``): close below ``close_threshold``, open above
  ``open_threshold`` (absolute widths in metres).
- :class:`TrendAwareGripperStateMachine` (``-gb -gtao``, the default here, decision D6): close when
  the moving average of the predicted width *falls* by ``close_fall_threshold`` below the highest
  value since the last release, open when it *rises* by ``open_rise_threshold`` above the lowest
  value since the grasp.

Both take widths in metres. The deploy code converts the policy output
(``gripper_closed``, 0 = open, 1 = closed) with ``width = (1 - closed) * gripper_max_width``.
The resulting command uses crisp_gym's polarity: 1.0 = close, 0.0 = open
(see ``ManipulatorBaseEnv._set_gripper_action``: action >= 0.5 closes the gripper).
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass

import numpy as np

# Defaults copied from UMI (eval_real.py / gripper_grasp_logic.py / eval_robots_config.yaml).
UMI_GRIPPER_MAX_WIDTH = 0.0651879534125328
DEFAULT_CLOSE_THRESHOLD = 0.060
DEFAULT_OPEN_THRESHOLD = 0.065
DEFAULT_OPEN_RISE_THRESHOLD = 0.0011  # the user's eval default (--gripper_open_rise_threshold)
DEFAULT_CLOSE_FALL_THRESHOLD = 0.005
DEFAULT_MAVG_WINDOW = 5
DEFAULT_PERSISTENCE = 1  # eval_real.py: GRASP_CLOSE_PERSISTENCE = GRASP_OPEN_PERSISTENCE = 1
_EPS = 1e-9

CLOSE_COMMAND = 1.0
OPEN_COMMAND = 0.0


class GripperCommand(enum.Enum):
    """Output of a gripper state machine."""

    HOLD = "hold"
    GRASP = "grasp"
    OPEN = "open"


class GripperGraspStateMachine:
    """Absolute-threshold hysteresis with persistence (UMI ``GripperGraspStateMachine``)."""

    def __init__(
        self,
        close_threshold: float = DEFAULT_CLOSE_THRESHOLD,
        open_threshold: float = DEFAULT_OPEN_THRESHOLD,
        close_persistence: int = DEFAULT_PERSISTENCE,
        open_persistence: int = DEFAULT_PERSISTENCE,
        initial_is_closed: bool = False,
    ):
        """Create the state machine.

        Args:
            close_threshold: Close when the predicted width drops below this [m].
            open_threshold: Open when the predicted width rises above this [m]; must be larger.
            close_persistence: Consecutive cycles below ``close_threshold`` needed to close.
            open_persistence: Consecutive cycles above ``open_threshold`` needed to open.
            initial_is_closed: Starting state.
        """
        if not close_threshold < open_threshold:
            raise ValueError("close_threshold must be strictly below open_threshold")
        if close_persistence < 1 or open_persistence < 1:
            raise ValueError("persistence counts must be at least 1")
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.close_persistence = close_persistence
        self.open_persistence = open_persistence
        self._is_closed = initial_is_closed
        self._below_close_run = 0
        self._above_open_run = 0

    @property
    def is_closed(self) -> bool:
        """Whether the gripper is (commanded) closed."""
        return self._is_closed

    def update(self, predicted_width: float) -> GripperCommand:
        """Feed one inference cycle's predicted width [m]; returns the command to dispatch."""
        if not self._is_closed:
            self._above_open_run = 0
            if predicted_width < self.close_threshold:
                self._below_close_run += 1
                if self._below_close_run >= self.close_persistence:
                    self._is_closed = True
                    self._below_close_run = 0
                    return GripperCommand.GRASP
            else:
                self._below_close_run = 0
            return GripperCommand.HOLD
        self._below_close_run = 0
        if predicted_width > self.open_threshold:
            self._above_open_run += 1
            if self._above_open_run >= self.open_persistence:
                self._is_closed = False
                self._above_open_run = 0
                return GripperCommand.OPEN
        else:
            self._above_open_run = 0
        return GripperCommand.HOLD


class TrendAwareGripperStateMachine:
    """Relative-trend hysteresis on a moving average (UMI ``TrendAwareGripperStateMachine``)."""

    def __init__(
        self,
        open_rise_threshold: float = DEFAULT_OPEN_RISE_THRESHOLD,
        close_fall_threshold: float = DEFAULT_CLOSE_FALL_THRESHOLD,
        mavg_window: int = DEFAULT_MAVG_WINDOW,
        close_persistence: int = DEFAULT_PERSISTENCE,
        open_persistence: int = DEFAULT_PERSISTENCE,
        initial_is_closed: bool = False,
    ):
        """Create the state machine.

        Args:
            open_rise_threshold: Rise [m] of the moving average above its lowest value since the
                grasp that opens the gripper.
            close_fall_threshold: Fall [m] of the moving average below its highest value since the
                last release that closes the gripper.
            mavg_window: Number of cycles in the moving average.
            close_persistence: Consecutive qualifying cycles needed to close.
            open_persistence: Consecutive qualifying cycles needed to open.
            initial_is_closed: Starting state.
        """
        if open_rise_threshold <= 0 or close_fall_threshold <= 0:
            raise ValueError("open_rise_threshold and close_fall_threshold must be positive")
        if mavg_window < 1:
            raise ValueError("mavg_window must be at least 1")
        if close_persistence < 1 or open_persistence < 1:
            raise ValueError("persistence counts must be at least 1")
        self.open_rise_threshold = open_rise_threshold
        self.close_fall_threshold = close_fall_threshold
        self.mavg_window = mavg_window
        self.close_persistence = close_persistence
        self.open_persistence = open_persistence
        self._is_closed = initial_is_closed
        self._below_close_run = 0
        self._above_open_run = 0
        self._history: deque[float] = deque(maxlen=mavg_window)
        self._closed_baseline_min: float | None = None
        self._open_baseline_max: float | None = None
        self._last_mavg = float("nan")

    @property
    def is_closed(self) -> bool:
        """Whether the gripper is (commanded) closed."""
        return self._is_closed

    @property
    def last_moving_average(self) -> float:
        """Moving average of the most recent :meth:`update` (NaN before the first)."""
        return self._last_mavg

    def update(self, full_horizon_width: float) -> GripperCommand:
        """Feed one cycle's aggregated predicted width [m] over the whole predicted horizon."""
        self._history.append(full_horizon_width)
        mavg = float(np.mean(self._history))
        self._last_mavg = mavg
        if not self._is_closed:
            self._above_open_run = 0
            self._open_baseline_max = (
                mavg if self._open_baseline_max is None else max(self._open_baseline_max, mavg)
            )
            if self._open_baseline_max - mavg >= self.close_fall_threshold - _EPS:
                self._below_close_run += 1
                if self._below_close_run >= self.close_persistence:
                    self._is_closed = True
                    self._below_close_run = 0
                    self._history.clear()
                    self._open_baseline_max = None
                    return GripperCommand.GRASP
            else:
                self._below_close_run = 0
            return GripperCommand.HOLD
        self._below_close_run = 0
        self._closed_baseline_min = (
            mavg if self._closed_baseline_min is None else min(self._closed_baseline_min, mavg)
        )
        if mavg - self._closed_baseline_min >= self.open_rise_threshold - _EPS:
            self._above_open_run += 1
            if self._above_open_run >= self.open_persistence:
                self._is_closed = False
                self._above_open_run = 0
                self._history.clear()
                self._closed_baseline_min = None
                return GripperCommand.OPEN
        else:
            self._above_open_run = 0
        return GripperCommand.HOLD


@dataclass
class GripperLogicConfig:
    """How predicted gripper values become open/close commands (see docs/umi-lerobot.md, D6)."""

    logic: str = "trend_aware"
    """``trend_aware`` (UMI ``-gb -gtao``), ``threshold`` (UMI ``-gb``) or ``passthrough``."""

    gripper_max_width: float = UMI_GRIPPER_MAX_WIDTH
    """Width [m] that corresponds to a fully open gripper (normalized width 1.0)."""

    trend_aggregation: str = "mean"
    """``mean`` or ``max`` over the whole predicted horizon (UMI ``--gripper_trend_aggregation``)."""

    open_rise_threshold: float = DEFAULT_OPEN_RISE_THRESHOLD
    close_fall_threshold: float = DEFAULT_CLOSE_FALL_THRESHOLD
    mavg_window: int = DEFAULT_MAVG_WINDOW
    close_threshold: float = DEFAULT_CLOSE_THRESHOLD
    open_threshold: float = DEFAULT_OPEN_THRESHOLD
    close_persistence: int = DEFAULT_PERSISTENCE
    open_persistence: int = DEFAULT_PERSISTENCE

    def __post_init__(self) -> None:
        """Validate the choice of logic and aggregation."""
        if self.logic not in ("trend_aware", "threshold", "passthrough"):
            raise ValueError(f"unknown gripper logic '{self.logic}'")
        if self.trend_aggregation not in ("mean", "max"):
            raise ValueError(f"unknown trend aggregation '{self.trend_aggregation}'")


class GripperCommander:
    """Stateful conversion from predicted ``gripper_closed`` chunks to crisp gripper commands."""

    def __init__(self, config: GripperLogicConfig):
        """Create the commander; call :meth:`reset` at the start of every episode."""
        self.config = config
        self._machine: GripperGraspStateMachine | TrendAwareGripperStateMachine | None = None
        self._command = OPEN_COMMAND
        self.last_decision = GripperCommand.HOLD
        self.last_value = float("nan")

    def closed_to_width(self, closed: np.ndarray) -> np.ndarray:
        """Policy gripper value (0 = open, 1 = closed) -> width [m]."""
        return (1.0 - np.asarray(closed, dtype=np.float64)) * self.config.gripper_max_width

    def reset(self, measured_width: float) -> None:
        """Start an episode from the measured width [m] (UMI seeds the state the same way)."""
        cfg = self.config
        initially_closed = measured_width < (cfg.close_threshold + cfg.open_threshold) / 2
        if cfg.logic == "trend_aware":
            self._machine = TrendAwareGripperStateMachine(
                open_rise_threshold=cfg.open_rise_threshold,
                close_fall_threshold=cfg.close_fall_threshold,
                mavg_window=cfg.mavg_window,
                close_persistence=cfg.close_persistence,
                open_persistence=cfg.open_persistence,
                initial_is_closed=initially_closed,
            )
        elif cfg.logic == "threshold":
            self._machine = GripperGraspStateMachine(
                close_threshold=cfg.close_threshold,
                open_threshold=cfg.open_threshold,
                close_persistence=cfg.close_persistence,
                open_persistence=cfg.open_persistence,
                initial_is_closed=initially_closed,
            )
        else:
            self._machine = None
        self._command = CLOSE_COMMAND if initially_closed else OPEN_COMMAND
        self.last_decision = GripperCommand.HOLD
        self.last_value = float("nan")

    @property
    def command(self) -> float:
        """Current command: 1.0 = close, 0.0 = open."""
        return self._command

    def update(self, predicted_closed: np.ndarray, executed_steps: int) -> GripperCommand:
        """Feed one predicted chunk of ``gripper_closed`` values (all returned horizon steps).

        Args:
            predicted_closed: Policy gripper values for the predicted horizon (K,).
            executed_steps: How many of them will be executed before the next prediction
                (used by the ``threshold`` logic, which averages only those, as UMI does).

        Returns:
            The state-machine decision of this cycle.
        """
        widths = self.closed_to_width(predicted_closed)
        if self._machine is None:  # passthrough: plain 0.5 threshold on the first executed step
            first = float(np.asarray(predicted_closed)[0])
            command = CLOSE_COMMAND if first >= 0.5 else OPEN_COMMAND
            decision = GripperCommand.HOLD
            if command != self._command:
                decision = GripperCommand.GRASP if command == CLOSE_COMMAND else GripperCommand.OPEN
            self._command = command
            self.last_value = float(widths[0])
            self.last_decision = decision
            return decision
        if isinstance(self._machine, TrendAwareGripperStateMachine):
            value = widths.mean() if self.config.trend_aggregation == "mean" else widths.max()
        else:
            value = widths[: max(1, executed_steps)].mean()
        decision = self._machine.update(float(value))
        if decision is GripperCommand.GRASP:
            self._command = CLOSE_COMMAND
        elif decision is GripperCommand.OPEN:
            self._command = OPEN_COMMAND
        self.last_value = float(value)
        self.last_decision = decision
        return decision
