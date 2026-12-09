"""Rubber-motor torque-curve tests."""

from __future__ import annotations

import numpy as np
import pytest

from wright_bemt import RubberMotorModel
from wright_bemt.constants import MOTOR_TAU_HIGH, MOTOR_TAU_LOW


def test_zero_turns_is_exactly_zero(motor: RubberMotorModel) -> None:
    assert motor.torque(0.0) == 0.0
    assert motor.torque(np.array([0.0, 0.0])).tolist() == [0.0, 0.0]


def test_torque_is_strictly_increasing(motor: RubberMotorModel) -> None:
    turns = np.linspace(0.0, motor.n_max, 2001)
    torque = motor.torque(turns)
    assert np.all(np.diff(torque) > 0.0)
    assert torque[-1] == pytest.approx(motor.q_peak)


def test_piecewise_boundaries_are_continuous(motor: RubberMotorModel) -> None:
    low = MOTOR_TAU_LOW * motor.n_max
    high = MOTOR_TAU_HIGH * motor.n_max
    epsilon = 1.0e-9 * motor.n_max
    assert motor.torque(low - epsilon) == pytest.approx(motor.torque(low), rel=1e-6)
    assert motor.torque(low + epsilon) == pytest.approx(motor.torque(low), rel=1e-6)
    assert motor.torque(high - epsilon) == pytest.approx(motor.torque(high), rel=1e-6)
    assert motor.torque(high + epsilon) == pytest.approx(motor.torque(high), rel=1e-6)
    assert motor.torque(low) == pytest.approx(motor.q_plateau)
    assert motor.torque(high) == pytest.approx(motor.plateau_top)


def test_each_regime_is_sampled(motor: RubberMotorModel) -> None:
    low = np.linspace(0.0, MOTOR_TAU_LOW * motor.n_max, 10)
    plateau = np.linspace(MOTOR_TAU_LOW * motor.n_max, MOTOR_TAU_HIGH * motor.n_max, 10)
    burst = np.linspace(MOTOR_TAU_HIGH * motor.n_max, motor.n_max, 10)
    for sample in (low, plateau, burst):
        values = motor.torque(sample)
        assert values.shape == sample.shape
        assert np.all(np.isfinite(values))


def test_invalid_turns_rejected(motor: RubberMotorModel) -> None:
    with pytest.raises(ValueError):
        motor.torque(-1.0)
    with pytest.raises(ValueError):
        motor.torque(motor.n_max + 1.0)
    with pytest.raises(ValueError):
        motor.torque(np.nan)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_max": 0.0},
        {"q_plateau": 0.0},
        {"q_peak": 0.001},
        {"n_max": float("nan")},
    ],
)
def test_invalid_parameters_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RubberMotorModel(**kwargs)
