"""Optimizer success, constraint, and result-shape tests."""

from __future__ import annotations

import numpy as np
import pytest

from wright_bemt import IkaraGeometry, LowRePolarModel, PitchFlareOptimizer
from wright_bemt.constants import (
    OPT_MAX_STATIC_TORQUE_MNM,
    OPT_MIN_STATIC_THRUST_G,
    OPT_PITCH_MAX,
    OPT_PITCH_MIN,
)
from wright_bemt.optimizer import OptimizationResult


def test_optimizer_succeeds_and_improves_reference_efficiency(
    optimization_result: OptimizationResult,
) -> None:
    assert optimization_result.success
    assert optimization_result.optimized_eta > optimization_result.baseline_eta + 1.0e-4
    assert np.isfinite(optimization_result.baseline_eta)
    assert np.isfinite(optimization_result.optimized_eta)


def test_optimized_static_constraints_are_satisfied(
    optimization_result: OptimizationResult,
) -> None:
    assert optimization_result.optimized_static_thrust_g >= OPT_MIN_STATIC_THRUST_G - 1.0e-6
    assert optimization_result.optimized_static_torque_mNm <= OPT_MAX_STATIC_TORQUE_MNM + 1.0e-6
    assert np.isfinite(optimization_result.optimized_static_thrust_g)
    assert np.isfinite(optimization_result.optimized_static_torque_mNm)


def test_optimized_knots_are_bounded_and_distinct(
    optimization_result: OptimizationResult,
) -> None:
    knots = optimization_result.optimized_pitch_knots
    assert len(knots) == 4
    assert all(OPT_PITCH_MIN <= value <= OPT_PITCH_MAX for value in knots)
    assert optimization_result.baseline_pitch_knots == (1.4, 1.4, 1.4, 1.4)
    assert optimization_result.optimized_geometry is not optimization_result.baseline_geometry
    assert optimization_result.optimized_pitch_knots != optimization_result.baseline_pitch_knots


def test_optimizer_cache_returns_same_candidate(geometry: IkaraGeometry) -> None:
    optimizer = PitchFlareOptimizer(
        geometry, polar_model=LowRePolarModel.analytical(geometry.aspect_ratio)
    )
    values = np.array([1.4, 1.4, 1.4, 1.4])
    first = optimizer._candidate(values)
    second = optimizer._candidate(values)
    assert first is second
    assert first.valid
    assert first.cruise_eta > 0.0


def test_invalid_objective_rejected() -> None:
    with pytest.raises(ValueError):
        PitchFlareOptimizer(objective="endurance")  # type: ignore[arg-type]


def test_invalid_constraint_settings_rejected() -> None:
    with pytest.raises(ValueError):
        PitchFlareOptimizer(min_static_thrust_g=0.0)
    with pytest.raises(ValueError):
        PitchFlareOptimizer(max_static_torque_mNm=-1.0)
    with pytest.raises(ValueError):
        PitchFlareOptimizer(maxiter=0)


def test_metrics_dataclass_is_finite(optimization_result: OptimizationResult) -> None:
    metrics = [
        optimization_result.baseline_eta,
        optimization_result.optimized_eta,
        optimization_result.baseline_static_thrust_g,
        optimization_result.optimized_static_thrust_g,
        optimization_result.baseline_static_torque_mNm,
        optimization_result.optimized_static_torque_mNm,
    ]
    assert np.all(np.isfinite(metrics))
