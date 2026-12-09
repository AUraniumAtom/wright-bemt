"""Propeller geometry for the Wright Stuff / Ikara-style rubber propeller."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

from .constants import (
    BLADE_COUNT,
    CHORD_MAX_M,
    DEFAULT_PITCH_KNOT_PD,
    DEFAULT_PITCH_KNOT_XI,
    HUB_RADIUS_M,
    N_STATIONS,
    PITCH_KNOT_SPAN_MIN,
    PITCH_RATIO_MIN,
    RADIUS_M,
)


def interpolate_knot_values(
    root_value: float,
    tip_value: float,
    knots_xi: tuple[float, ...] = DEFAULT_PITCH_KNOT_XI,
) -> tuple[float, ...]:
    """Linearly interpolate four knot values between a root and tip value.

    Args:
        root_value: Pitch ratio assigned to the first (root-most) knot.
        tip_value: Pitch ratio assigned to the last (tip-most) knot.
        knots_xi: Normalized radial knot positions, strictly increasing.

    Returns:
        One pitch ratio per knot, linearly spaced across the knot span.

    Raises:
        ValueError: If the values are nonfinite or the knot span is degenerate.
    """
    values = np.asarray([root_value, tip_value], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("root and tip pitch ratios must be finite")
    knots = np.asarray(knots_xi, dtype=float)
    span = float(knots[-1] - knots[0])
    if span <= PITCH_KNOT_SPAN_MIN:
        raise ValueError("pitch knot positions must span a nonzero interval")
    if len(knots) == 1:
        return (float(root_value),)
    fractions = (knots - knots[0]) / span
    result = root_value + (tip_value - root_value) * fractions
    return tuple(float(value) for value in result)


@dataclass(frozen=True)
class IkaraGeometry:
    """Validated geometry of a two-blade flexible rubber-powered propeller.

    The default planform is elliptical, with chord
    ``c(xi) = c_max * sqrt(max(0, 1 - (2*xi - 1)**2))`` where
    ``xi = (r - r_hub) / (R - r_hub)``.  Pitch ratio follows a natural cubic
    spline through four radial knots.

    Args:
        radius_m: Tip radius in metres.
        hub_radius_m: Hub (root) radius in metres.
        blade_count: Number of blades (two for the stock propeller).
        chord_max_m: Maximum chord in metres, attained at mid-span.
        pitch_knots_xi: Normalized radial positions of the pitch knots.
        pitch_knots_pd: Pitch-to-diameter ratios at those knots.
        n_stations: Number of cosine-spaced radial stations.

    Raises:
        ValueError: If any geometric input is invalid or the pitch spline is
            nonpositive anywhere on ``[0, 1]``.
    """

    radius_m: float = RADIUS_M
    hub_radius_m: float = HUB_RADIUS_M
    blade_count: int = BLADE_COUNT
    chord_max_m: float = CHORD_MAX_M
    pitch_knots_xi: tuple[float, ...] = DEFAULT_PITCH_KNOT_XI
    pitch_knots_pd: tuple[float, ...] = DEFAULT_PITCH_KNOT_PD
    n_stations: int = N_STATIONS

    def __post_init__(self) -> None:
        if not np.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError("radius_m must be finite and positive")
        if not np.isfinite(self.hub_radius_m) or self.hub_radius_m <= 0.0:
            raise ValueError("hub_radius_m must be finite and positive")
        if self.hub_radius_m >= self.radius_m:
            raise ValueError("hub_radius_m must be smaller than radius_m")
        if self.blade_count < 2:
            raise ValueError("blade_count must be at least 2")
        if not np.isfinite(self.chord_max_m) or self.chord_max_m <= 0.0:
            raise ValueError("chord_max_m must be finite and positive")
        if self.n_stations < 3:
            raise ValueError("n_stations must be at least 3")
        if len(self.pitch_knots_xi) != len(self.pitch_knots_pd):
            raise ValueError("pitch knot positions and values must have equal length")
        if len(self.pitch_knots_xi) < 2:
            raise ValueError("at least two pitch knots are required")
        knots = np.asarray(self.pitch_knots_xi, dtype=float)
        values = np.asarray(self.pitch_knots_pd, dtype=float)
        if not np.all(np.isfinite(knots)) or not np.all(np.isfinite(values)):
            raise ValueError("pitch knots must be finite")
        if np.any(np.diff(knots) <= 0.0):
            raise ValueError("pitch knot positions must be strictly increasing")
        if knots[0] < 0.0 or knots[-1] > 1.0:
            raise ValueError("pitch knot positions must lie within [0, 1]")
        if np.any(values <= PITCH_RATIO_MIN):
            raise ValueError("pitch ratios must be positive")
        if float(np.min(self._pitch_spline(np.linspace(0.0, 1.0, 101)))) <= PITCH_RATIO_MIN:
            raise ValueError(
                "natural pitch spline becomes nonpositive inside the blade; "
                "choose more consistent knot values"
            )

    @classmethod
    def stock(cls) -> IkaraGeometry:
        """Return the stock, constant-pitch ``P/D = 1.4`` geometry."""
        return cls()

    @classmethod
    def from_root_tip(
        cls,
        root_pd: float,
        tip_pd: float,
        *,
        radius_m: float = RADIUS_M,
        hub_radius_m: float = HUB_RADIUS_M,
        blade_count: int = BLADE_COUNT,
        chord_max_m: float = CHORD_MAX_M,
        pitch_knots_xi: tuple[float, ...] = DEFAULT_PITCH_KNOT_XI,
        n_stations: int = N_STATIONS,
    ) -> IkaraGeometry:
        """Build a geometry whose four pitch knots interpolate root to tip.

        Args:
            root_pd: Pitch ratio at the root-most knot.
            tip_pd: Pitch ratio at the tip-most knot.
            radius_m: Tip radius in metres.
            hub_radius_m: Hub radius in metres.
            blade_count: Number of blades.
            chord_max_m: Maximum chord in metres.
            pitch_knots_xi: Normalized radial knot positions.
            n_stations: Number of radial stations.

        Returns:
            A validated geometry with linearly varying knot pitch ratios.
        """
        values = interpolate_knot_values(root_pd, tip_pd, pitch_knots_xi)
        return cls(
            radius_m=radius_m,
            hub_radius_m=hub_radius_m,
            blade_count=blade_count,
            chord_max_m=chord_max_m,
            pitch_knots_xi=pitch_knots_xi,
            pitch_knots_pd=values,
            n_stations=n_stations,
        )

    @cached_property
    def span_m(self) -> float:
        """Blade span from hub to tip in metres."""
        return self.radius_m - self.hub_radius_m

    @cached_property
    def xi(self) -> np.ndarray:
        """Cosine-spaced normalized stations from exactly zero to one."""
        indices = np.arange(self.n_stations, dtype=float)
        return 0.5 * (1.0 - np.cos(np.pi * indices / (self.n_stations - 1)))

    @cached_property
    def radii_m(self) -> np.ndarray:
        """Cosine-spaced dimensional radii from ``r_hub`` through ``R``."""
        return self.hub_radius_m + self.span_m * self.xi

    @cached_property
    def chords_m(self) -> np.ndarray:
        """Elliptical chord distribution with zero chord at hub and tip."""
        radicand = np.maximum(0.0, 1.0 - (2.0 * self.xi - 1.0) ** 2)
        return self.chord_max_m * np.sqrt(radicand)

    @cached_property
    def pitch_ratios(self) -> np.ndarray:
        """Natural-spline pitch ratios evaluated at every station."""
        return self._pitch_spline(self.xi)

    @cached_property
    def pitch_m(self) -> np.ndarray:
        """Dimensional pitch ``P = (P/D) * D`` at every station."""
        return self.pitch_ratios * (2.0 * self.radius_m)

    @cached_property
    def beta_rad(self) -> np.ndarray:
        """Geometric blade pitch angle ``atan(P / (2*pi*r))`` in radians."""
        return np.arctan(self.pitch_m / (2.0 * np.pi * self.radii_m))

    @cached_property
    def beta_deg(self) -> np.ndarray:
        """Geometric blade pitch angle in degrees."""
        return np.rad2deg(self.beta_rad)

    @cached_property
    def solidity(self) -> np.ndarray:
        """Local blade solidity ``B*c / (2*pi*r)`` at every station."""
        return self.blade_count * self.chords_m / (2.0 * np.pi * self.radii_m)

    @cached_property
    def blade_area_m2(self) -> float:
        """Single-blade planform area from the radial chord integral."""
        return float(simpson(self.chords_m, x=self.radii_m))

    @cached_property
    def aspect_ratio(self) -> float:
        """Blade aspect ratio ``span**2 / planform area`` (always positive)."""
        area = self.blade_area_m2
        if area <= 0.0:
            raise ValueError("blade planform area must be positive")
        return float(self.span_m**2 / area)

    def _pitch_spline(self, xi: np.ndarray | float) -> np.ndarray:
        spline = CubicSpline(
            np.asarray(self.pitch_knots_xi, dtype=float),
            np.asarray(self.pitch_knots_pd, dtype=float),
            bc_type="natural",
            extrapolate=True,
        )
        return np.asarray(spline(xi), dtype=float)

    def pitch_ratio_at(self, xi: np.ndarray | float) -> np.ndarray:
        """Evaluate the natural pitch-ratio spline at normalized radius ``xi``.

        Args:
            xi: Scalar or array-like normalized radius.

        Returns:
            Pitch-to-diameter ratio.  Natural-spline extrapolation below the
            first knot is permitted, but nonpositive results raise.

        Raises:
            ValueError: If the evaluated pitch ratio is nonfinite or
                nonpositive.
        """
        values = self._pitch_spline(xi)
        if not np.all(np.isfinite(values)):
            raise ValueError("pitch ratio evaluation produced nonfinite values")
        if np.any(values <= PITCH_RATIO_MIN):
            raise ValueError("pitch ratio must be positive at every requested station")
        return values

    def chord_at(self, xi: np.ndarray | float) -> np.ndarray:
        """Evaluate the elliptical chord at normalized radius ``xi``.

        Args:
            xi: Scalar or array-like normalized radius.

        Returns:
            Chord in metres, zero at ``xi <= 0`` and ``xi >= 1``.
        """
        positions = np.asarray(xi, dtype=float)
        radicand = np.maximum(0.0, 1.0 - (2.0 * positions - 1.0) ** 2)
        return self.chord_max_m * np.sqrt(radicand)
