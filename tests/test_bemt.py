"""BEMT solver, loss-factor, and load-integration tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wright_bemt import BEMTPropellerSolver
from wright_bemt.bemt import (
    OperatingPointResult,
    integrate_radial_load,
    prandtl_loss_factors,
)
from wright_bemt.constants import PRANDTL_F_MIN


def test_static_hover_is_finite_with_positive_thrust(solver: BEMTPropellerSolver) -> None:
    result = solver.solve(420.0, 0.0)
    assert isinstance(result, OperatingPointResult)
    assert result.advance_ratio == 0.0
    assert result.efficiency == 0.0
    assert result.thrust_n > 0.0
    assert np.isfinite(result.torque_nm)
    assert np.isfinite(result.power_w)
    assert len(result.radial) == 35
    assert np.all(np.isfinite(result.radial.to_numpy()))


def test_radial_reynolds_matches_definition(solver: BEMTPropellerSolver) -> None:
    result = solver.solve(420.0, 1.9)
    radial: pd.DataFrame = result.radial
    expected = radial["w_m_s"] * radial["chord_m"] / solver.nu
    assert np.allclose(radial["re"], expected)


def test_prandtl_factor_bounds_and_endpoints(geometry) -> None:
    factors = prandtl_loss_factors(
        np.linspace(0.05, 1.2, 20),
        np.linspace(geometry.hub_radius_m, geometry.radius_m, 20),
        geometry.radius_m,
        geometry.hub_radius_m,
        geometry.blade_count,
    )
    assert np.all(factors >= PRANDTL_F_MIN)
    assert np.all(factors <= 1.0)
    hub = prandtl_loss_factors(
        0.2, geometry.hub_radius_m, geometry.radius_m, geometry.hub_radius_m, 2
    )
    tip = prandtl_loss_factors(0.2, geometry.radius_m, geometry.radius_m, geometry.hub_radius_m, 2)
    assert hub == pytest.approx(PRANDTL_F_MIN)
    assert tip == pytest.approx(PRANDTL_F_MIN)


def test_hub_and_tip_load_densities_vanish(solver: BEMTPropellerSolver) -> None:
    radial = solver.solve(420.0, 1.9).radial
    for index in (0, -1):
        assert radial["thrust_density_n_per_m"].iloc[index] == 0.0
        assert radial["torque_density_nm_per_m"].iloc[index] == 0.0
        assert radial["chord_m"].iloc[index] == 0.0


def test_integrate_linear_load_density() -> None:
    radius = np.linspace(0.0, 1.0, 9)
    density = 2.0 * radius
    assert integrate_radial_load(density, radius) == pytest.approx(1.0, rel=1e-12)


def test_integrate_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        integrate_radial_load([1.0, 2.0], [0.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        integrate_radial_load([np.nan, 1.0], [0.0, 0.1])


def test_operating_point_sweep_is_finite_and_physical(solver: BEMTPropellerSolver) -> None:
    results = [solver.solve(420.0, speed) for speed in (0.5, 1.0, 1.9, 2.5)]
    assert all(np.isfinite(result.thrust_n) for result in results)
    assert all(np.isfinite(result.efficiency) for result in results)
    assert all(np.isfinite(result.thrust_coefficient) for result in results)
    assert results[-1].advance_ratio > results[0].advance_ratio
    assert results[-1].thrust_coefficient < results[0].thrust_coefficient


def test_operating_point_rejects_invalid_inputs(solver: BEMTPropellerSolver) -> None:
    with pytest.raises(ValueError):
        solver.solve(0.0, 1.0)
    with pytest.raises(ValueError):
        solver.solve(420.0, -0.1)
    with pytest.raises(ValueError):
        solver.solve(np.nan, 1.0)


def test_radial_columns_are_present(solver: BEMTPropellerSolver) -> None:
    radial = solver.solve(420.0, 1.9).radial
    expected = {
        "r_m",
        "xi",
        "chord_m",
        "pitch_ratio",
        "pitch_m",
        "solidity",
        "beta_deg",
        "phi_deg",
        "alpha_deg",
        "w_m_s",
        "re",
        "cl",
        "cd",
        "prandtl_f",
        "thrust_density_n_per_m",
        "torque_density_nm_per_m",
    }
    assert expected.issubset(set(radial.columns))
    assert radial["xi"].iloc[0] == 0.0
    assert radial["xi"].iloc[-1] == 1.0
