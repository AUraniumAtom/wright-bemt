"""Rubber-motor torque model with remaining-turns semantics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (
    MOTOR_BURST_EXPONENT,
    MOTOR_LOW_EXPONENT,
    MOTOR_N_MAX,
    MOTOR_PLATEAU_RISE,
    MOTOR_Q_PEAK_NM,
    MOTOR_Q_PLATEAU_NM,
    MOTOR_TAU_HIGH,
    MOTOR_TAU_LOW,
)


@dataclass(frozen=True)
class RubberMotorModel:
    """Piecewise, strictly increasing torque curve versus remaining turns.

    ``theta`` is the number of remaining turns.  Normalizing with
    ``tau = theta / n_max`` gives:

    * ``0 <= tau < 0.15``: ``Q = Q_plateau*(tau/0.15)**0.65`` (zero at zero
      turns and a rapid let-down while unwinding).
    * ``0.15 <= tau <= 0.85``: gentle linear rise to ``1.10*Q_plateau``.
    * ``0.85 < tau <= 1``: launch-burst interpolation from that value to
      ``Q_peak`` with exponent 1.8.

    Args:
        n_max: Maximum remaining turns (fully wound).
        q_peak: Torque at fully wound state in newton-metres.
        q_plateau: Torque plateau scale in newton-metres.

    Raises:
        ValueError: If any parameter is nonfinite or the required ordering
            ``q_peak > 1.10*q_plateau > 0`` and ``n_max > 0`` is violated.
    """

    n_max: float = MOTOR_N_MAX
    q_peak: float = MOTOR_Q_PEAK_NM
    q_plateau: float = MOTOR_Q_PLATEAU_NM

    def __post_init__(self) -> None:
        for name, value in (
            ("n_max", self.n_max),
            ("q_peak", self.q_peak),
            ("q_plateau", self.q_plateau),
        ):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.n_max <= 0.0:
            raise ValueError("n_max must be positive")
        if self.q_plateau <= 0.0:
            raise ValueError("q_plateau must be positive")
        if self.q_peak <= MOTOR_PLATEAU_RISE * self.q_plateau:
            raise ValueError("q_peak must exceed 1.10*q_plateau")

    @property
    def plateau_top(self) -> float:
        """Torque at the top of the linear plateau in newton-metres."""
        return MOTOR_PLATEAU_RISE * self.q_plateau

    def torque(self, turns: float | np.ndarray) -> float | np.ndarray:
        """Evaluate motor torque at a remaining-turns value.

        Args:
            turns: Remaining turns (scalar or array) within ``[0, n_max]``.

        Returns:
            Torque in newton-metres with the same shape as ``turns``.

        Raises:
            ValueError: If turns are nonfinite or outside ``[0, n_max]``.
        """
        theta = np.asarray(turns, dtype=float)
        if not np.all(np.isfinite(theta)):
            raise ValueError("remaining turns must be finite")
        if np.any(theta < 0.0) or np.any(theta > self.n_max):
            raise ValueError("remaining turns must lie within [0, n_max]")
        tau = theta / self.n_max
        low_limit = MOTOR_TAU_LOW
        high_limit = MOTOR_TAU_HIGH
        low = self.q_plateau * (tau / low_limit) ** MOTOR_LOW_EXPONENT
        slope = (self.plateau_top - self.q_plateau) / (high_limit - low_limit)
        plateau = self.q_plateau + slope * (tau - low_limit)
        burst_fraction = np.clip((tau - high_limit) / (1.0 - high_limit), 0.0, 1.0)
        burst = self.plateau_top + (self.q_peak - self.plateau_top) * (
            burst_fraction**MOTOR_BURST_EXPONENT
        )
        result = np.where(
            tau < low_limit,
            low,
            np.where(tau <= high_limit, plateau, burst),
        )
        result = np.where(tau <= 0.0, 0.0, result)
        result = np.where(np.isclose(tau, 1.0, atol=0.0, rtol=0.0), self.q_peak, result)
        if theta.ndim == 0:
            return float(result)
        return result
