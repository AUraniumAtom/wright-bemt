"""Public API for the ``wright-bemt`` package."""

from __future__ import annotations

from .bemt import (
    BEMTPropellerSolver,
    OperatingPointResult,
    integrate_radial_load,
    prandtl_loss_factors,
)
from .constants import (
    DIAMETER_M,
    RADIUS_M,
    REYNOLDS_GRID,
    STATIC_RPM,
)
from .flight import (
    FlightResult,
    FlightSimulator,
    FlightState,
    FlightSummary,
)
from .geometry import IkaraGeometry, interpolate_knot_values
from .motor import RubberMotorModel
from .optimizer import OptimizationResult, PitchFlareOptimizer
from .polars import (
    LowRePolarModel,
    PolarSet,
    XfoilPolarGenerator,
    validate_airfoil_coordinates,
)
from .viz import plot_optimization_dashboard

__version__ = "0.1.0"

__all__ = [
    "DIAMETER_M",
    "RADIUS_M",
    "REYNOLDS_GRID",
    "STATIC_RPM",
    "BEMTPropellerSolver",
    "FlightResult",
    "FlightSimulator",
    "FlightState",
    "FlightSummary",
    "IkaraGeometry",
    "LowRePolarModel",
    "OperatingPointResult",
    "OptimizationResult",
    "PitchFlareOptimizer",
    "PolarSet",
    "RubberMotorModel",
    "XfoilPolarGenerator",
    "__version__",
    "integrate_radial_load",
    "interpolate_knot_values",
    "plot_optimization_dashboard",
    "prandtl_loss_factors",
    "validate_airfoil_coordinates",
]
