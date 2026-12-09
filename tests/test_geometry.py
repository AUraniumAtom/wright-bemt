"""Geometry validation and planform tests."""

from __future__ import annotations

import numpy as np
import pytest

from wright_bemt.constants import (
    CHORD_MAX_M,
    DEFAULT_PITCH_KNOT_XI,
    HUB_RADIUS_M,
    RADIUS_M,
)
from wright_bemt.geometry import IkaraGeometry, interpolate_knot_values


def test_cosine_grid_endpoints_and_monotonicity(geometry: IkaraGeometry) -> None:
    radii = geometry.radii_m
    assert radii.size == 35
    assert np.all(np.diff(radii) > 0.0)
    assert radii[0] == pytest.approx(HUB_RADIUS_M, abs=1e-12)
    assert radii[-1] == pytest.approx(RADIUS_M, abs=1e-12)
    assert geometry.xi[0] == 0.0
    assert geometry.xi[-1] == 1.0
    first_spacing = radii[1] - radii[0]
    middle_spacing = radii[18] - radii[17]
    assert first_spacing < middle_spacing


def test_elliptical_chord_endpoints_and_maximum(geometry: IkaraGeometry) -> None:
    assert geometry.chords_m[0] == 0.0
    assert geometry.chords_m[-1] == 0.0
    assert np.argmax(geometry.chords_m) == 17
    assert geometry.chords_m.max() == pytest.approx(CHORD_MAX_M, rel=1e-12)
    assert geometry.chord_at(0.5) == pytest.approx(CHORD_MAX_M, rel=1e-12)


def test_pitch_spline_recovers_knots(geometry: IkaraGeometry) -> None:
    recovered = geometry.pitch_ratio_at(np.asarray(DEFAULT_PITCH_KNOT_XI))
    assert np.allclose(recovered, 1.4, atol=1e-12)
    below_hub = float(geometry.pitch_ratio_at(0.0))
    assert np.isfinite(below_hub)
    assert below_hub > 0.0


def test_pitch_flare_produces_varying_geometry() -> None:
    flared = IkaraGeometry.from_root_tip(1.0, 1.8)
    assert flared.pitch_ratios[0] < flared.pitch_ratios[-1]
    assert flared.pitch_knots_pd[0] == pytest.approx(1.0)
    assert flared.pitch_knots_pd[-1] == pytest.approx(1.8)
    knots = np.asarray(DEFAULT_PITCH_KNOT_XI)
    values = np.interp(knots, [knots[0], knots[-1]], [1.0, 1.8])
    assert np.allclose(flared.pitch_knots_pd, values)
    assert not np.allclose(flared.beta_deg, IkaraGeometry.stock().beta_deg)


def test_aspect_ratio_matches_elliptical_analytic_value(geometry: IkaraGeometry) -> None:
    analytic = 4.0 * geometry.span_m / (np.pi * CHORD_MAX_M)
    assert geometry.aspect_ratio == pytest.approx(analytic, rel=0.01)
    assert geometry.blade_area_m2 > 0.0


def test_interpolate_knot_values_is_linear() -> None:
    values = interpolate_knot_values(1.0, 2.0)
    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(2.0)
    steps = np.diff(values)
    assert np.allclose(steps, steps[0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radius_m": 0.0},
        {"hub_radius_m": 0.2},
        {"chord_max_m": 0.0},
        {"n_stations": 2},
        {"pitch_knots_xi": (0.5, 0.4, 0.7, 1.0)},
        {"pitch_knots_xi": (0.1, 0.4, 0.7)},
        {"pitch_knots_pd": (1.4, 1.4, 1.4)},
        {"pitch_knots_pd": (1.4, -0.1, 1.4, 1.4)},
        {"blade_count": 1},
    ],
)
def test_invalid_geometry_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        IkaraGeometry(**kwargs)  # type: ignore[arg-type]


def test_invalid_interpolation_span_rejected() -> None:
    with pytest.raises(ValueError):
        interpolate_knot_values(1.0, 1.4, knots_xi=(0.5, 0.5))
