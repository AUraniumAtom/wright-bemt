"""Constrained pitch-flare optimization for the rubber propeller."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .bemt import BEMTPropellerSolver
from .constants import (
    CRUISE_AIRSPEED_M_S,
    CRUISE_RPM,
    MILLINEWTON_METERS_PER_NEWTON_METER,
    NEWTONS_TO_GRAMS_FORCE,
    OPT_CACHE_DECIMALS,
    OPT_CONSTRAINT_TOL,
    OPT_FTOL,
    OPT_INVALID_PENALTY,
    OPT_MAX_STATIC_TORQUE_MNM,
    OPT_MAXITER,
    OPT_MIN_STATIC_THRUST_G,
    OPT_PITCH_MAX,
    OPT_PITCH_MIN,
    OPT_REFERENCE_OBJECTIVE,
    OPT_STATIC_RPM,
    STATIC_AIRSPEED_M_S,
)
from .flight import FlightSimulator
from .geometry import IkaraGeometry
from .motor import RubberMotorModel
from .polars import LowRePolarModel

ObjectiveName = Literal["cruise_eta", "flight_time"]


@dataclass(frozen=True)
class OptimizationMetrics:
    """Scalar metrics for one pitch-knot candidate."""

    cruise_eta: float
    static_thrust_g: float
    static_torque_mNm: float
    flight_time_s: float
    valid: bool


@dataclass(frozen=True)
class OptimizationResult:
    """Outcome of a pitch-flare optimization run."""

    success: bool
    message: str
    objective: ObjectiveName
    baseline_pitch_knots: tuple[float, ...]
    optimized_pitch_knots: tuple[float, ...]
    baseline_eta: float
    optimized_eta: float
    baseline_static_thrust_g: float
    optimized_static_thrust_g: float
    baseline_static_torque_mNm: float
    optimized_static_torque_mNm: float
    iterations: int
    baseline_geometry: IkaraGeometry
    optimized_geometry: IkaraGeometry


class PitchFlareOptimizer:
    """Optimize four independent pitch-ratio knots with SLSQP.

    Static constraints at 420 RPM are scaled as
    ``T_static_g/T_min_g - 1 >= 0`` and ``1 - Q_static_mNm/Q_max_mNm >= 0``.
    Candidate evaluations are cached by immutable, rounded knot tuples.

    Args:
        baseline_geometry: Stock geometry providing chord, knots, and span.
        polar_model: Optional shared polar model.  Defaults to the analytical
            model for the baseline aspect ratio.
        motor: Motor used by the ``flight_time`` objective.
        objective: ``"cruise_eta"`` or ``"flight_time"``.
        min_static_thrust_g: Minimum static thrust constraint in grams-force.
        max_static_torque_mNm: Maximum static torque constraint in
            millinewton-metres.
        maxiter: Maximum SLSQP iterations.

    Raises:
        ValueError: If settings are nonfinite or inconsistent.
    """

    def __init__(
        self,
        baseline_geometry: IkaraGeometry | None = None,
        *,
        polar_model: LowRePolarModel | None = None,
        motor: RubberMotorModel | None = None,
        objective: ObjectiveName = OPT_REFERENCE_OBJECTIVE,
        min_static_thrust_g: float = OPT_MIN_STATIC_THRUST_G,
        max_static_torque_mNm: float = OPT_MAX_STATIC_TORQUE_MNM,
        maxiter: int = OPT_MAXITER,
    ) -> None:
        self.baseline_geometry = baseline_geometry or IkaraGeometry.stock()
        if objective not in ("cruise_eta", "flight_time"):
            raise ValueError("objective must be 'cruise_eta' or 'flight_time'")
        if not np.isfinite(min_static_thrust_g) or min_static_thrust_g <= 0.0:
            raise ValueError("min_static_thrust_g must be finite and positive")
        if not np.isfinite(max_static_torque_mNm) or max_static_torque_mNm <= 0.0:
            raise ValueError("max_static_torque_mNm must be finite and positive")
        if maxiter < 1:
            raise ValueError("maxiter must be at least 1")
        self.objective = objective
        self.min_static_thrust_g = float(min_static_thrust_g)
        self.max_static_torque_mNm = float(max_static_torque_mNm)
        self.maxiter = int(maxiter)
        self.motor = motor or RubberMotorModel()
        self.polar_model = polar_model or LowRePolarModel.analytical(
            self.baseline_geometry.aspect_ratio
        )
        self._cache: dict[tuple[float, ...], OptimizationMetrics] = {}
        self._baseline_values = tuple(
            float(value) for value in self.baseline_geometry.pitch_knots_pd
        )

    def _geometry(self, values: tuple[float, ...] | np.ndarray) -> IkaraGeometry:
        knots = tuple(float(value) for value in values)
        return replace(self.baseline_geometry, pitch_knots_pd=knots)

    def _candidate(self, values: np.ndarray) -> OptimizationMetrics:
        knots = tuple(float(value) for value in values)
        key = tuple(round(value, OPT_CACHE_DECIMALS) for value in knots)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            geometry = self._geometry(knots)
            solver = BEMTPropellerSolver(geometry, self.polar_model)
            static = solver.solve(OPT_STATIC_RPM, STATIC_AIRSPEED_M_S)
            cruise = solver.solve(CRUISE_RPM, CRUISE_AIRSPEED_M_S)
            flight_time = math.nan
            if self.objective == "flight_time":
                simulator = FlightSimulator(solver, self.motor)
                flight_time = simulator.simulate().summary.total_time_s
            metrics = OptimizationMetrics(
                cruise_eta=float(cruise.efficiency),
                static_thrust_g=float(static.thrust_n * NEWTONS_TO_GRAMS_FORCE),
                static_torque_mNm=float(static.torque_nm * MILLINEWTON_METERS_PER_NEWTON_METER),
                flight_time_s=float(flight_time),
                valid=True,
            )
            checked = [
                metrics.cruise_eta,
                metrics.static_thrust_g,
                metrics.static_torque_mNm,
            ]
            if self.objective == "flight_time":
                checked.append(metrics.flight_time_s)
            if not np.all(np.isfinite(checked)):
                metrics = replace(metrics, valid=False)
        except (ValueError, RuntimeError, FloatingPointError):
            metrics = OptimizationMetrics(
                cruise_eta=math.nan,
                static_thrust_g=math.nan,
                static_torque_mNm=math.nan,
                flight_time_s=math.nan,
                valid=False,
            )
        self._cache[key] = metrics
        return metrics

    def _objective_value(self, values: np.ndarray) -> float:
        metrics = self._candidate(values)
        if not metrics.valid:
            return OPT_INVALID_PENALTY
        value = metrics.cruise_eta if self.objective == "cruise_eta" else metrics.flight_time_s
        if not np.isfinite(value):
            return OPT_INVALID_PENALTY
        return -float(value)

    def _constraints(self, values: np.ndarray) -> tuple[float, float]:
        metrics = self._candidate(values)
        if not metrics.valid:
            return (-OPT_INVALID_PENALTY, -OPT_INVALID_PENALTY)
        return (
            metrics.static_thrust_g / self.min_static_thrust_g - 1.0,
            1.0 - metrics.static_torque_mNm / self.max_static_torque_mNm,
        )

    def optimize(self) -> OptimizationResult:
        """Run the bounded SLSQP optimization.

        Returns:
            An :class:`OptimizationResult`; ``success`` is true only when
            SciPy converged and the final candidate is finite and satisfies
            both static constraints within numerical tolerance.
        """
        baseline_metrics = self._candidate(np.asarray(self._baseline_values))
        initial = np.asarray(self._baseline_values, dtype=float)
        bounds = [(OPT_PITCH_MIN, OPT_PITCH_MAX)] * initial.size
        constraints = (
            {"type": "ineq", "fun": lambda values: self._constraints(values)[0]},
            {"type": "ineq", "fun": lambda values: self._constraints(values)[1]},
        )
        solution = minimize(
            self._objective_value,
            initial,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": self.maxiter, "ftol": OPT_FTOL},
        )
        final_values = np.asarray(solution.x, dtype=float)
        if not np.all(np.isfinite(final_values)):
            final_values = initial
        final_values = np.clip(final_values, OPT_PITCH_MIN, OPT_PITCH_MAX)
        final_metrics = self._candidate(final_values)
        final_constraints = self._constraints(final_values)
        success = bool(
            solution.success
            and final_metrics.valid
            and np.all(np.asarray(final_constraints) >= -OPT_CONSTRAINT_TOL)
            and np.isfinite(self._objective_value(final_values))
        )
        optimized_geometry = self._geometry(tuple(float(v) for v in final_values))
        baseline_geometry = self._geometry(self._baseline_values)
        return OptimizationResult(
            success=success,
            message=str(solution.message),
            objective=self.objective,
            baseline_pitch_knots=self._baseline_values,
            optimized_pitch_knots=tuple(float(v) for v in final_values),
            baseline_eta=float(baseline_metrics.cruise_eta),
            optimized_eta=float(final_metrics.cruise_eta),
            baseline_static_thrust_g=float(baseline_metrics.static_thrust_g),
            optimized_static_thrust_g=float(final_metrics.static_thrust_g),
            baseline_static_torque_mNm=float(baseline_metrics.static_torque_mNm),
            optimized_static_torque_mNm=float(final_metrics.static_torque_mNm),
            iterations=int(getattr(solution, "nit", 0)),
            baseline_geometry=baseline_geometry,
            optimized_geometry=optimized_geometry,
        )
