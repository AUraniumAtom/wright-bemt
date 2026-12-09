"""Polar model, fallback, and airfoil-shape tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import wright_bemt.polars as polars
from wright_bemt import IkaraGeometry, LowRePolarModel
from wright_bemt.constants import (
    POLAR_ALPHA_MAX_DEG,
    POLAR_ALPHA_MIN_DEG,
    REYNOLDS_GRID,
    VITERNA_LIFT_SCALE,
)
from wright_bemt.polars import (
    XfoilPolarGenerator,
    _analytical_coefficients,
    validate_airfoil_coordinates,
)


def test_exact_recovery_at_every_knot(polar_model: LowRePolarModel) -> None:
    for j, re_value in enumerate(REYNOLDS_GRID):
        for i, alpha in enumerate(polar_model.alpha_deg):
            cl, cd = polar_model.evaluate(float(alpha), float(re_value))
            assert cl == pytest.approx(polar_model.cl_grid[i, j], rel=0, abs=1e-12)
            assert cd == pytest.approx(polar_model.cd_grid[i, j], rel=0, abs=1e-12)


def test_vectorised_matches_scalar(polar_model: LowRePolarModel) -> None:
    alphas = np.linspace(-11.5, 11.5, 17)
    reynolds = np.geomspace(3200.0, 33000.0, 17)
    cl, cd = polar_model.evaluate(alphas, reynolds)
    assert cl.shape == alphas.shape
    for alpha, re_value, cl_value, cd_value in zip(alphas, reynolds, cl, cd, strict=True):
        scalar_cl, scalar_cd = polar_model.evaluate(float(alpha), float(re_value))
        assert cl_value == pytest.approx(scalar_cl, rel=0, abs=1e-12)
        assert cd_value == pytest.approx(scalar_cd, rel=0, abs=1e-12)


def test_bilinear_midpoint(polar_model: LowRePolarModel) -> None:
    alpha = 0.5
    reynolds = float(np.sqrt(REYNOLDS_GRID[0] * REYNOLDS_GRID[1]))
    cl, _ = polar_model.evaluate(alpha, reynolds)
    corner = np.mean(polar_model.cl_grid[12:14, 0:2])
    assert cl == pytest.approx(corner, rel=0, abs=1e-12)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_stall_boundary_continuity(polar_model: LowRePolarModel, side: float) -> None:
    anchor = side * POLAR_ALPHA_MAX_DEG
    just_outside = anchor + side * 1.0e-6
    cl_anchor, cd_anchor = polar_model.evaluate(anchor, 10000.0)
    cl_out, cd_out = polar_model.evaluate(just_outside, 10000.0)
    assert cl_out == pytest.approx(cl_anchor, rel=0, abs=1e-6)
    assert cd_out == pytest.approx(cd_anchor, rel=0, abs=1e-6)


@pytest.mark.parametrize("alpha", [-88.0, -60.0, -20.0, 20.0, 60.0, 88.0])
def test_deep_stall_output_is_finite(polar_model: LowRePolarModel, alpha: float) -> None:
    for re_value in (1000.0, 3000.0, 20000.0, 100000.0):
        cl, cd = polar_model.evaluate(alpha, re_value)
        assert np.isfinite(cl)
        assert np.isfinite(cd)
        assert cd >= 0.0


def test_negative_stall_reflects_lift(polar_model: LowRePolarModel) -> None:
    positive_cl, positive_cd = polar_model.evaluate(25.0, 10000.0)
    negative_cl, negative_cd = polar_model.evaluate(-25.0, 10000.0)
    assert positive_cl > 0.0
    assert negative_cl < 0.0
    assert positive_cd > 0.0
    assert negative_cd > 0.0
    assert abs(negative_cl) < positive_cl


def test_deep_stall_lift_calibration(polar_model: LowRePolarModel) -> None:
    assert VITERNA_LIFT_SCALE > 1.0
    cl, _ = polar_model.evaluate(30.0, 10000.0)
    assert 0.0 < cl < 2.0


def test_csv_round_trip(polar_model: LowRePolarModel, tmp_path: Path) -> None:
    path = tmp_path / "polars.csv"
    polar_model.write_csv(path)
    loaded = LowRePolarModel.from_csv(path, polar_model.aspect_ratio)
    assert np.allclose(loaded.cl_grid, polar_model.cl_grid)
    assert np.allclose(loaded.cd_grid, polar_model.cd_grid)
    cl, cd = loaded.evaluate(4.0, 12000.0)
    expected = polar_model.evaluate(4.0, 12000.0)
    assert cl == pytest.approx(expected[0])
    assert cd == pytest.approx(expected[1])


def test_csv_validation_rejects_bad_tables(tmp_path: Path) -> None:
    good = pd.DataFrame(
        {
            "re": [3000.0] * 25,
            "alpha_deg": np.arange(-12.0, 13.0),
            "cl": np.linspace(0.1, 1.0, 25),
            "cd": np.linspace(0.1, 0.2, 25),
        }
    )
    missing = tmp_path / "missing.csv"
    good.drop(columns=["cd"]).to_csv(missing, index=False)
    with pytest.raises(ValueError):
        LowRePolarModel.from_csv(missing, 4.0)
    duplicate = tmp_path / "duplicate.csv"
    pd.concat([good, good]).to_csv(duplicate, index=False)
    with pytest.raises(ValueError):
        LowRePolarModel.from_csv(duplicate, 4.0)
    incomplete = tmp_path / "incomplete.csv"
    good.iloc[:-1].to_csv(incomplete, index=False)
    with pytest.raises(ValueError):
        LowRePolarModel.from_csv(incomplete, 4.0)
    nonfinite = good.copy()
    nonfinite.loc[0, "cl"] = np.nan
    path = tmp_path / "nonfinite.csv"
    nonfinite.to_csv(path, index=False)
    with pytest.raises(ValueError):
        LowRePolarModel.from_csv(path, 4.0)


def test_analytical_coefficients_match_grid(polar_model: LowRePolarModel) -> None:
    alpha_grid, re_grid = np.meshgrid(polar_model.alpha_deg, polar_model.reynolds, indexing="ij")
    cl, cd = _analytical_coefficients(alpha_grid, re_grid)
    assert np.allclose(cl, polar_model.cl_grid)
    assert np.allclose(cd, polar_model.cd_grid)


def test_fallback_when_xfoil_missing(
    geometry: IkaraGeometry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(polars.shutil, "which", lambda name: None)
    generator = XfoilPolarGenerator(geometry)
    with pytest.warns(RuntimeWarning, match="not found"):
        result = generator.generate()
    assert result.source == "analytical"
    assert len(result.data) == 125
    assert list(result.data.columns) == ["re", "alpha_deg", "cl", "cd"]


def test_fallback_when_xfoil_fails(
    geometry: IkaraGeometry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(polars.shutil, "which", lambda name: "xfoil")

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("synthetic xfoil failure")

    monkeypatch.setattr(polars.subprocess, "run", boom)
    generator = XfoilPolarGenerator(geometry)
    with pytest.warns(RuntimeWarning, match="failed"):
        result = generator.generate()
    assert result.source == "analytical"


def test_successful_xfoil_path(
    geometry: IkaraGeometry,
    polar_model: LowRePolarModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(polars.shutil, "which", lambda name: "xfoil")
    table = polar_model.to_frame()

    def fake_run(self: XfoilPolarGenerator, executable: str, reynolds: float) -> pd.DataFrame:
        return table[table["re"] == reynolds].reset_index(drop=True)

    monkeypatch.setattr(XfoilPolarGenerator, "_run_xfoil", fake_run)
    result = XfoilPolarGenerator(geometry).generate()
    assert result.source == "xfoil"
    assert len(result.data) == 125


def test_parse_polar_rejects_incomplete(geometry: IkaraGeometry, tmp_path: Path) -> None:
    generator = XfoilPolarGenerator(geometry)
    path = tmp_path / "polar.txt"
    path.write_text("alpha CL CD\n0.0 0.5 0.02\n", encoding="utf-8")
    with pytest.raises(ValueError):
        generator._parse_polar(path, 3000.0)


def test_airfoil_coordinates_are_valid(geometry: IkaraGeometry) -> None:
    generator = XfoilPolarGenerator(geometry)
    coordinates = generator.airfoil_coordinates()
    assert coordinates.ndim == 2
    assert coordinates.shape[1] == 2
    assert np.all(np.isfinite(coordinates))
    assert coordinates[:, 0].min() >= -0.01
    assert coordinates[:, 0].max() <= 1.01
    assert coordinates[0, 0] > 0.99
    assert coordinates[-1, 0] > 0.99
    assert coordinates[:, 0].min() < 0.01


def test_airfoil_validation_rejects_self_intersection() -> None:
    bowtie = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.5, -0.5],
            [0.5, 0.5],
            [0.25, 0.0],
            [0.75, 0.0],
        ]
    )
    with pytest.raises(ValueError):
        validate_airfoil_coordinates(bowtie)


def test_write_dat(geometry: IkaraGeometry, tmp_path: Path) -> None:
    path = tmp_path / "nested" / "section.dat"
    path.parent.mkdir(parents=True)
    XfoilPolarGenerator(geometry).write_dat(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("wright-bemt")
    assert len(lines) > 20


def test_evaluate_rejects_bad_inputs(polar_model: LowRePolarModel) -> None:
    with pytest.raises(ValueError):
        polar_model.evaluate(np.nan, 10000.0)
    with pytest.raises(ValueError):
        polar_model.evaluate(4.0, 0.0)


def test_alpha_grid_spans_required_range(polar_model: LowRePolarModel) -> None:
    assert polar_model.alpha_deg[0] == POLAR_ALPHA_MIN_DEG
    assert polar_model.alpha_deg[-1] == POLAR_ALPHA_MAX_DEG
