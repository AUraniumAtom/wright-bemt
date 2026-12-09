"""Shared deterministic fixtures for the wright-bemt test suite."""

from __future__ import annotations

import pytest

from wright_bemt import (
    BEMTPropellerSolver,
    FlightResult,
    FlightSimulator,
    IkaraGeometry,
    LowRePolarModel,
    PitchFlareOptimizer,
    RubberMotorModel,
)
from wright_bemt.optimizer import OptimizationResult


@pytest.fixture(scope="session")
def geometry() -> IkaraGeometry:
    return IkaraGeometry.stock()


@pytest.fixture(scope="session")
def polar_model(geometry: IkaraGeometry) -> LowRePolarModel:
    return LowRePolarModel.analytical(geometry.aspect_ratio)


@pytest.fixture(scope="session")
def solver(geometry: IkaraGeometry, polar_model: LowRePolarModel) -> BEMTPropellerSolver:
    return BEMTPropellerSolver(geometry, polar_model)


@pytest.fixture(scope="session")
def motor() -> RubberMotorModel:
    return RubberMotorModel()


@pytest.fixture(scope="session")
def baseline_flight(solver: BEMTPropellerSolver, motor: RubberMotorModel) -> FlightResult:
    simulator = FlightSimulator(solver, motor, dt_s=1.0)
    return simulator.simulate()


@pytest.fixture(scope="session")
def optimization_result(polar_model: LowRePolarModel) -> OptimizationResult:
    optimizer = PitchFlareOptimizer(polar_model=polar_model)
    return optimizer.optimize()
