"""Thread-safe actuator control helpers for interactive pose annotation."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Callable, ContextManager

import mujoco
import numpy as np


LockFactory = Callable[[], ContextManager[None]]


@dataclass(frozen=True)
class ActuatorInfo:
    """UI metadata for one actuator, in MuJoCo actuator-index order."""

    index: int
    name: str
    limited: bool
    minimum: float | None
    maximum: float | None


@dataclass(frozen=True)
class ControlUpdate:
    """The result of applying a value to ``data.ctrl``."""

    requested: float
    applied: float
    clamped: bool


def _null_lock() -> ContextManager[None]:
    return contextlib.nullcontext()


class ActuatorController:
    """Owns synchronized reads and writes of actuator controls.

    ``lock_factory`` should be ``viewer.lock`` when a passive MuJoCo viewer is
    attached. ``sync_callback`` should be ``viewer.sync`` so changes made here
    are reflected in the native Control panel as well.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        lock_factory: LockFactory | None = None,
        sync_callback: Callable[[], None] | None = None,
    ) -> None:
        if model.nu != len(data.ctrl):
            raise ValueError(
                f"model.nu ({model.nu}) does not match data.ctrl ({len(data.ctrl)})"
            )

        self.model = model
        self.data = data
        self._lock_factory = lock_factory or _null_lock
        self._sync_callback = sync_callback
        self.actuators = tuple(self._read_actuator_info())

    def _read_actuator_info(self) -> list[ActuatorInfo]:
        actuators = []
        for index in range(self.model.nu):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, index
            )
            limited = bool(self.model.actuator_ctrllimited[index])
            minimum = maximum = None
            if limited:
                minimum, maximum = map(
                    float, self.model.actuator_ctrlrange[index]
                )
                if not (
                    math.isfinite(minimum)
                    and math.isfinite(maximum)
                    and minimum < maximum
                ):
                    raise ValueError(
                        f"Actuator {name or index} has invalid ctrlrange "
                        f"[{minimum}, {maximum}]"
                    )
            actuators.append(
                ActuatorInfo(
                    index=index,
                    name=name or f"actuator_{index}",
                    limited=limited,
                    minimum=minimum,
                    maximum=maximum,
                )
            )
        return actuators

    def set_control(self, index: int, value: float) -> ControlUpdate:
        """Set one control, clamping limited actuators to their ctrlrange."""

        if index < 0 or index >= len(self.actuators):
            raise IndexError(f"Actuator index {index} is out of range")

        requested = float(value)
        if not math.isfinite(requested):
            raise ValueError("Control value must be a finite floating-point number")

        actuator = self.actuators[index]
        applied = requested
        if actuator.limited:
            assert actuator.minimum is not None and actuator.maximum is not None
            applied = min(max(requested, actuator.minimum), actuator.maximum)

        with self._lock_factory():
            self.data.ctrl[index] = applied

        if self._sync_callback is not None:
            self._sync_callback()

        return ControlUpdate(
            requested=requested,
            applied=applied,
            clamped=applied != requested,
        )

    def set_control_from_text(self, index: int, text: str) -> ControlUpdate:
        """Parse a normal Python floating-point literal and apply it."""

        try:
            value = float(text.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid floating-point value: {text!r}") from exc
        return self.set_control(index, value)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return consistent copies of ``ctrl`` and ``qpos``."""

        with self._lock_factory():
            return self.data.ctrl.copy(), self.data.qpos.copy()

    def advance(self, steps: int) -> None:
        """Advance physics, or run forward kinematics when ``steps`` is zero."""

        if steps < 0:
            raise ValueError("steps must be non-negative")
        with self._lock_factory():
            if steps:
                for _ in range(steps):
                    mujoco.mj_step(self.model, self.data)
            else:
                mujoco.mj_forward(self.model, self.data)

    def sync_viewer(self) -> None:
        """Synchronize the attached viewer, if any."""

        if self._sync_callback is not None:
            self._sync_callback()


def format_vector(values: np.ndarray) -> str:
    """Format a numeric vector compactly without losing annotation precision."""

    return "[" + ", ".join(f"{float(value):.10g}" for value in values) + "]"


def format_pose(ctrl: np.ndarray, qpos: np.ndarray) -> str:
    """Format both control targets and actual generalized positions."""

    return (
        f"Current ctrl:\n{format_vector(ctrl)}\n\n"
        f"Current qpos:\n{format_vector(qpos)}"
    )


def format_qpos_yaml(qpos: np.ndarray) -> str:
    """Format the actual qpos for direct use in a raw annotation YAML file."""

    return f"qpos: {format_vector(qpos)}"
