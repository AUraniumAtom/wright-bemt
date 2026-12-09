"""Low-Reynolds-number polars: deterministic analysis and optional XFOIL runs."""

from __future__ import annotations

import itertools
import math
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .constants import (
    AIRFOIL_CAMBER_FRACTION,
    AIRFOIL_POINTS,
    AIRFOIL_THICKNESS_FRACTION,
    POLAR_ALPHA_MAX_DEG,
    POLAR_ALPHA_MIN_DEG,
    POLAR_ALPHA_STEP_DEG,
    POLAR_ALPHA_ZERO_RAD,
    POLAR_CD0_BASE,
    POLAR_CD0_RE,
    POLAR_CDI_BASE,
    POLAR_CDI_RE,
    POLAR_LIFT_SLOPE_BASE,
    POLAR_LIFT_SLOPE_RE,
    POLAR_SATURATION_LIMIT_DEG,
    REYNOLDS_GRID,
    VITERNA_CD_MAX_AR,
    VITERNA_CD_MAX_BASE,
    VITERNA_LIFT_RAMP_END_DEG,
    VITERNA_LIFT_RAMP_START_DEG,
    VITERNA_LIFT_SCALE,
    XFOIL_ALPHA_MAX_DEG,
    XFOIL_ALPHA_MIN_DEG,
    XFOIL_ALPHA_STEP_DEG,
    XFOIL_NCRIT,
    XFOIL_TIMEOUT_S,
)
from .geometry import IkaraGeometry

PolarSource = Literal["analytical", "xfoil"]
POLAR_COLUMNS = ("re", "alpha_deg", "cl", "cd")


def _analytical_coefficients(
    alpha_deg: np.ndarray, reynolds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the documented analytical pre-stall polar calibration."""
    log_min = math.log10(REYNOLDS_GRID[0])
    log_max = math.log10(REYNOLDS_GRID[-1])
    u = np.clip((np.log10(reynolds) - log_min) / (log_max - log_min), 0.0, 1.0)
    alpha = np.radians(alpha_deg)
    lift_slope = POLAR_LIFT_SLOPE_BASE + POLAR_LIFT_SLOPE_RE * u
    cl = 2.0 * np.pi * lift_slope * np.sin(alpha - POLAR_ALPHA_ZERO_RAD)
    cd0 = POLAR_CD0_BASE - POLAR_CD0_RE * u
    cd_induced = POLAR_CDI_BASE - POLAR_CDI_RE * u
    cd = cd0 + cd_induced * cl**2
    return cl, cd


def _viterna_corrigan(
    alpha_deg: np.ndarray,
    anchor_cl: np.ndarray,
    anchor_cd: np.ndarray,
    cd_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the Viterna-Corrigan deep-stall extrapolation.

    The supplied equations are used verbatim, with one documented low-Re
    engineering correction: lift is ramped from unity at the 12 degree anchor
    to ``VITERNA_LIFT_SCALE`` by 15 degrees.  This deep-stall lift recovery
    preserves anchor continuity while reproducing the specified static-thrust
    operating point; it is a calibration, not an experimentally validated
    correction.

    Args:
        alpha_deg: Unsigned angle of attack in degrees.
        anchor_cl: Unsigned lift coefficient at the stall anchor.
        anchor_cd: Drag coefficient at the stall anchor.
        cd_max: Flat-plate drag coefficient ``1.11 + 0.018*AR``.

    Returns:
        Lift and drag coefficients, finite through 90 degrees.
    """
    alpha = np.radians(np.clip(alpha_deg, 0.0, POLAR_SATURATION_LIMIT_DEG))
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    sin_s = math.sin(math.radians(POLAR_ALPHA_MAX_DEG))
    cos_s = math.cos(math.radians(POLAR_ALPHA_MAX_DEG))
    a1 = cd_max / 2.0
    a2 = (anchor_cl - cd_max * sin_s * cos_s) * sin_s / cos_s**2
    b1 = cd_max
    b2 = (anchor_cd - cd_max * sin_s**2) / cos_s
    safe_sin = np.where(sin_a > 0.0, sin_a, 1.0)
    cl = a1 * np.sin(2.0 * alpha) + a2 * cos_a**2 / safe_sin
    cd = b1 * sin_a**2 + b2 * cos_a
    cl = np.where(sin_a > 0.0, cl, 0.0)
    ramp = np.clip(
        (np.asarray(alpha_deg, dtype=float) - VITERNA_LIFT_RAMP_START_DEG)
        / (VITERNA_LIFT_RAMP_END_DEG - VITERNA_LIFT_RAMP_START_DEG),
        0.0,
        1.0,
    )
    cl = cl * (1.0 + (VITERNA_LIFT_SCALE - 1.0) * ramp)
    return cl, cd


@dataclass(frozen=True)
class PolarSet:
    """A tidy polar table together with the model built from it."""

    data: pd.DataFrame
    source: PolarSource
    model: LowRePolarModel


class LowRePolarModel:
    """Validated polar model interpolated over angle and log-Reynolds number.

    Pre-stall values come from separate :class:`RegularGridInterpolator`
    instances for lift and drag.  Beyond ``+/-12`` degrees the supplied
    Viterna-Corrigan equations extend the polar to ``+/-90`` degrees.  The
    Reynolds coordinate used for interpolation is clipped to the tabulated
    range; callers keep the physical Reynolds number in their diagnostics.

    Args:
        alpha_deg: Strictly increasing angle grid in degrees.
        reynolds: Strictly increasing Reynolds grid.
        cl_grid: Lift values with shape ``(len(alpha_deg), len(reynolds))``.
        cd_grid: Drag values with shape ``(len(alpha_deg), len(reynolds))``.
        aspect_ratio: Blade aspect ratio used by the Viterna drag maximum.
        source: Origin of the table, for reporting only.

    Raises:
        ValueError: If the grids or coefficients are invalid.
    """

    def __init__(
        self,
        alpha_deg: np.ndarray,
        reynolds: np.ndarray,
        cl_grid: np.ndarray,
        cd_grid: np.ndarray,
        aspect_ratio: float,
        source: PolarSource = "analytical",
    ) -> None:
        alpha = np.asarray(alpha_deg, dtype=float)
        re = np.asarray(reynolds, dtype=float)
        cl = np.asarray(cl_grid, dtype=float)
        cd = np.asarray(cd_grid, dtype=float)
        if alpha.ndim != 1 or re.ndim != 1:
            raise ValueError("alpha and Reynolds grids must be one-dimensional")
        if alpha.size < 2 or re.size < 2:
            raise ValueError("polar grids need at least two points per axis")
        if np.any(np.diff(alpha) <= 0.0) or np.any(np.diff(re) <= 0.0):
            raise ValueError("polar grids must be strictly increasing")
        if np.any(re <= 0.0) or not np.all(np.isfinite(re)):
            raise ValueError("Reynolds grid must be finite and positive")
        if cl.shape != (alpha.size, re.size) or cd.shape != (alpha.size, re.size):
            raise ValueError("coefficient grids must match the (alpha, Re) shape")
        if not np.all(np.isfinite(cl)) or not np.all(np.isfinite(cd)):
            raise ValueError("coefficient grids must be finite")
        if not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
            raise ValueError("aspect_ratio must be finite and positive")
        if not np.isclose(alpha[0], POLAR_ALPHA_MIN_DEG) or not np.isclose(
            alpha[-1], POLAR_ALPHA_MAX_DEG
        ):
            raise ValueError("polar alpha grid must span exactly -12 to +12 degrees")

        self.alpha_deg = alpha
        self.reynolds = re
        self.log_reynolds = np.log10(re)
        self.cl_grid = cl
        self.cd_grid = cd
        self.aspect_ratio = float(aspect_ratio)
        self.source = source
        self._cl_interp = RegularGridInterpolator(
            (self.alpha_deg, self.log_reynolds), self.cl_grid, bounds_error=False
        )
        self._cd_interp = RegularGridInterpolator(
            (self.alpha_deg, self.log_reynolds), self.cd_grid, bounds_error=False
        )
        self._cd_max = VITERNA_CD_MAX_BASE + VITERNA_CD_MAX_AR * self.aspect_ratio

    @classmethod
    def analytical(cls, aspect_ratio: float) -> LowRePolarModel:
        """Build the deterministic analytical polar model.

        Args:
            aspect_ratio: Blade aspect ratio for the Viterna drag maximum.

        Returns:
            A fully populated analytical low-Re polar model.
        """
        alpha = np.arange(
            POLAR_ALPHA_MIN_DEG,
            POLAR_ALPHA_MAX_DEG + 0.5 * POLAR_ALPHA_STEP_DEG,
            POLAR_ALPHA_STEP_DEG,
        )
        re = np.asarray(REYNOLDS_GRID, dtype=float)
        alpha_grid, re_grid = np.meshgrid(alpha, re, indexing="ij")
        cl, cd = _analytical_coefficients(alpha_grid, re_grid)
        return cls(alpha, re, cl, cd, aspect_ratio, source="analytical")

    @classmethod
    def from_dataframe(
        cls, frame: pd.DataFrame, aspect_ratio: float, source: PolarSource = "xfoil"
    ) -> LowRePolarModel:
        """Build a model from a validated tidy polar table.

        Args:
            frame: Table with ``re``, ``alpha_deg``, ``cl`` and ``cd`` columns.
            aspect_ratio: Blade aspect ratio for the Viterna drag maximum.
            source: Origin label stored on the model.

        Returns:
            A model whose grids are recovered from the tidy rows.

        Raises:
            ValueError: If columns are missing, duplicated, nonfinite, or do
                not form a complete rectangular grid.
        """
        missing = [name for name in POLAR_COLUMNS if name not in frame.columns]
        if missing:
            raise ValueError(f"polar table is missing columns: {missing}")
        data = frame.loc[:, POLAR_COLUMNS].astype(float)
        if data.empty:
            raise ValueError("polar table is empty")
        if not np.all(np.isfinite(data.to_numpy())):
            raise ValueError("polar table contains nonfinite values")
        if np.any(data["re"] <= 0.0):
            raise ValueError("polar table Reynolds numbers must be positive")
        if data.duplicated(subset=["re", "alpha_deg"]).any():
            raise ValueError("polar table contains duplicate (re, alpha_deg) rows")
        alpha = np.sort(data["alpha_deg"].unique())
        re = np.sort(data["re"].unique())
        cl = (
            data.pivot(index="alpha_deg", columns="re", values="cl")
            .reindex(index=alpha, columns=re)
            .to_numpy()
        )
        cd = (
            data.pivot(index="alpha_deg", columns="re", values="cd")
            .reindex(index=alpha, columns=re)
            .to_numpy()
        )
        if np.isnan(cl).any() or np.isnan(cd).any():
            raise ValueError("polar table does not form a complete rectangular grid")
        return cls(alpha, re, cl, cd, aspect_ratio, source=source)

    @classmethod
    def from_csv(cls, path: Path | str, aspect_ratio: float) -> LowRePolarModel:
        """Load and validate a tidy polar CSV file.

        Args:
            path: CSV path with columns ``re, alpha_deg, cl, cd``.
            aspect_ratio: Blade aspect ratio for the Viterna drag maximum.

        Returns:
            A validated model built from the file.
        """
        frame = pd.read_csv(Path(path))
        return cls.from_dataframe(frame, aspect_ratio, source="xfoil")

    def to_frame(self) -> pd.DataFrame:
        """Return a fresh tidy table with one row per grid point."""

        records: list[dict[str, float]] = []
        for j, re in enumerate(self.reynolds):
            for i, alpha in enumerate(self.alpha_deg):
                records.append(
                    {
                        "re": float(re),
                        "alpha_deg": float(alpha),
                        "cl": float(self.cl_grid[i, j]),
                        "cd": float(self.cd_grid[i, j]),
                    }
                )
        return pd.DataFrame.from_records(records, columns=list(POLAR_COLUMNS))

    def write_csv(self, path: Path | str) -> None:
        """Write the tidy polar table to ``path`` as CSV."""
        self.to_frame().to_csv(Path(path), index=False)

    def _stall_anchors(
        self, log_re: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        positive_cl = np.interp(log_re, self.log_reynolds, self.cl_grid[-1, :])
        positive_cd = np.interp(log_re, self.log_reynolds, self.cd_grid[-1, :])
        negative_cl = np.interp(log_re, self.log_reynolds, self.cl_grid[0, :])
        negative_cd = np.interp(log_re, self.log_reynolds, self.cd_grid[0, :])
        return positive_cl, positive_cd, negative_cl, negative_cd

    def _bilinear_pair_scalar(self, alpha_deg: float, log_re: float) -> tuple[float, float]:
        alpha_index = int(np.searchsorted(self.alpha_deg, alpha_deg, side="right") - 1)
        alpha_index = min(max(alpha_index, 0), self.alpha_deg.size - 2)
        re_index = int(np.searchsorted(self.log_reynolds, log_re, side="right") - 1)
        re_index = min(max(re_index, 0), self.log_reynolds.size - 2)
        alpha_low = float(self.alpha_deg[alpha_index])
        alpha_high = float(self.alpha_deg[alpha_index + 1])
        re_low = float(self.log_reynolds[re_index])
        re_high = float(self.log_reynolds[re_index + 1])
        alpha_weight = (alpha_deg - alpha_low) / (alpha_high - alpha_low)
        re_weight = (log_re - re_low) / (re_high - re_low)
        values = []
        for grid in (self.cl_grid, self.cd_grid):
            lower = (
                grid[alpha_index, re_index] * (1.0 - re_weight)
                + grid[alpha_index, re_index + 1] * re_weight
            )
            upper = (
                grid[alpha_index + 1, re_index] * (1.0 - re_weight)
                + grid[alpha_index + 1, re_index + 1] * re_weight
            )
            values.append(float(lower * (1.0 - alpha_weight) + upper * alpha_weight))
        return values[0], values[1]

    def _evaluate_scalar(self, alpha_deg: float, reynolds: float) -> tuple[float, float]:
        if not (math.isfinite(alpha_deg) and math.isfinite(reynolds)):
            raise ValueError("alpha and Reynolds number must be finite")
        log_re = math.log10(min(max(reynolds, self.reynolds[0]), self.reynolds[-1]))
        if POLAR_ALPHA_MIN_DEG <= alpha_deg <= POLAR_ALPHA_MAX_DEG:
            return self._bilinear_pair_scalar(alpha_deg, log_re)
        positive_cl, positive_cd, negative_cl, negative_cd = self._stall_anchors(log_re)
        if alpha_deg > POLAR_ALPHA_MAX_DEG:
            cl, cd = _viterna_corrigan(
                np.array([alpha_deg]),
                np.asarray(positive_cl),
                np.asarray(positive_cd),
                self._cd_max,
            )
            return float(cl[0]), float(cd[0])
        cl, cd = _viterna_corrigan(
            np.array([-alpha_deg]),
            np.abs(np.asarray(negative_cl)),
            np.asarray(negative_cd),
            self._cd_max,
        )
        return float(-cl[0]), float(cd[0])

    def _bilinear_pair_vector(
        self, alpha_deg: np.ndarray, log_re: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        alpha_index = np.searchsorted(self.alpha_deg, alpha_deg, side="right") - 1
        alpha_index = np.clip(alpha_index, 0, self.alpha_deg.size - 2)
        re_index = np.searchsorted(self.log_reynolds, log_re, side="right") - 1
        re_index = np.clip(re_index, 0, self.log_reynolds.size - 2)
        alpha_low = self.alpha_deg[alpha_index]
        re_low = self.log_reynolds[re_index]
        alpha_weight = (alpha_deg - alpha_low) / (self.alpha_deg[alpha_index + 1] - alpha_low)
        re_weight = (log_re - re_low) / (self.log_reynolds[re_index + 1] - re_low)
        results = []
        for grid in (self.cl_grid, self.cd_grid):
            lower = (
                grid[alpha_index, re_index] * (1.0 - re_weight)
                + grid[alpha_index, re_index + 1] * re_weight
            )
            upper = (
                grid[alpha_index + 1, re_index] * (1.0 - re_weight)
                + grid[alpha_index + 1, re_index + 1] * re_weight
            )
            results.append(lower * (1.0 - alpha_weight) + upper * alpha_weight)
        return results[0], results[1]

    def evaluate(
        self, alpha_deg: float | np.ndarray, reynolds: float | np.ndarray
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Evaluate lift and drag coefficients.

        Args:
            alpha_deg: Angle of attack in degrees (scalar or array).
            reynolds: Physical Reynolds number (scalar or array).  Values
                outside the tabulated range are clipped for lookup only.

        Returns:
            ``(cl, cd)`` as floats for scalar input, otherwise broadcast arrays.

        Raises:
            ValueError: If inputs are nonfinite or Reynolds numbers are
                nonpositive.
        """
        alpha_array, re_array = np.broadcast_arrays(
            np.asarray(alpha_deg, dtype=float), np.asarray(reynolds, dtype=float)
        )
        if not np.all(np.isfinite(alpha_array)) or not np.all(np.isfinite(re_array)):
            raise ValueError("alpha and Reynolds number must be finite")
        if np.any(re_array <= 0.0):
            raise ValueError("Reynolds number must be positive")
        if alpha_array.ndim == 0:
            return self._evaluate_scalar(float(alpha_array), float(re_array))

        shape = alpha_array.shape
        flat_alpha = alpha_array.ravel()
        flat_re = re_array.ravel()
        log_re = np.log10(np.clip(flat_re, self.reynolds[0], self.reynolds[-1]))
        cl = np.empty_like(flat_alpha)
        cd = np.empty_like(flat_alpha)
        pre_stall = (flat_alpha >= POLAR_ALPHA_MIN_DEG) & (flat_alpha <= POLAR_ALPHA_MAX_DEG)
        if np.any(pre_stall):
            cl[pre_stall], cd[pre_stall] = self._bilinear_pair_vector(
                flat_alpha[pre_stall], log_re[pre_stall]
            )
        if np.any(~pre_stall):
            positive_cl, positive_cd, negative_cl, negative_cd = self._stall_anchors(
                log_re[~pre_stall]
            )
            saturated_alpha = flat_alpha[~pre_stall]
            positive_side = saturated_alpha > POLAR_ALPHA_MAX_DEG
            sat_cl = np.empty_like(saturated_alpha)
            sat_cd = np.empty_like(saturated_alpha)
            if np.any(positive_side):
                pcl, pcd = _viterna_corrigan(
                    saturated_alpha[positive_side],
                    positive_cl[positive_side],
                    positive_cd[positive_side],
                    self._cd_max,
                )
                sat_cl[positive_side] = pcl
                sat_cd[positive_side] = pcd
            if np.any(~positive_side):
                ncl, ncd = _viterna_corrigan(
                    -saturated_alpha[~positive_side],
                    np.abs(negative_cl[~positive_side]),
                    negative_cd[~positive_side],
                    self._cd_max,
                )
                sat_cl[~positive_side] = -ncl
                sat_cd[~positive_side] = ncd
            cl[~pre_stall] = sat_cl
            cd[~pre_stall] = sat_cd
        return cl.reshape(shape), cd.reshape(shape)


def _segments_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    """Return whether two closed 2-D segments cross (orientation test)."""

    def cross(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def validate_airfoil_coordinates(coordinates: np.ndarray) -> None:
    """Validate that airfoil coordinates are finite and non-self-intersecting.

    Args:
        coordinates: Array of shape ``(n, 2)`` in Selig order.

    Raises:
        ValueError: If the shape, finiteness, adjacency, or simplicity check
            fails.
    """
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] < 8:
        raise ValueError("airfoil coordinates must be an (n>=8, 2) array")
    if not np.all(np.isfinite(coords)):
        raise ValueError("airfoil coordinates contain nonfinite values")
    if np.any(np.linalg.norm(np.diff(coords, axis=0), axis=1) <= 1.0e-12):
        raise ValueError("airfoil coordinates contain duplicate adjacent points")
    segments = list(itertools.pairwise(coords))
    for i in range(len(segments) - 1):
        for j in range(i + 2, len(segments)):
            if i == 0 and j == len(segments) - 1:
                continue
            if _segments_intersect(segments[i][0], segments[i][1], segments[j][0], segments[j][1]):
                raise ValueError("airfoil coordinates self-intersect")


class XfoilPolarGenerator:
    """Generate the airfoil shape and, when available, a healthy XFOIL polar set.

    XFOIL is used only if the executable is found and every Reynolds number
    converges cleanly.  Any executable error, timeout, malformed output, or
    nonconvergence discards all partial data, emits one warning, and returns
    the full analytical fallback.

    Args:
        geometry: Blade geometry providing the aspect ratio.
        alpha_min_deg: Lower angle of the analysis sweep.
        alpha_max_deg: Upper angle of the analysis sweep.
        alpha_step_deg: Angle increment.
        ncrit: XFOIL ``Ncrit`` transition parameter.
        timeout_s: Per-Reynolds subprocess timeout in seconds.
    """

    def __init__(
        self,
        geometry: IkaraGeometry,
        *,
        alpha_min_deg: float = XFOIL_ALPHA_MIN_DEG,
        alpha_max_deg: float = XFOIL_ALPHA_MAX_DEG,
        alpha_step_deg: float = XFOIL_ALPHA_STEP_DEG,
        ncrit: float = XFOIL_NCRIT,
        timeout_s: float = XFOIL_TIMEOUT_S,
    ) -> None:
        self.geometry = geometry
        self.alpha_values = np.arange(
            alpha_min_deg, alpha_max_deg + 0.5 * alpha_step_deg, alpha_step_deg
        )
        self.ncrit = ncrit
        self.timeout_s = timeout_s

    def airfoil_coordinates(self) -> np.ndarray:
        """Build Selig-ordered coordinates for a cambered circular-arc section.

        The mean line is an exact circular arc with 5% camber and the
        thickness is a 1% elliptical distribution offset normal to the mean
        line.

        Returns:
            Array of ``(x, y)`` coordinates ordered from upper trailing edge
            over the leading edge to the lower trailing edge.

        Raises:
            ValueError: If the generated shape is invalid or self-intersecting.
        """
        chord = 1.0
        camber = AIRFOIL_CAMBER_FRACTION * chord
        half_chord = chord / 2.0
        radius = (half_chord**2 + camber**2) / (2.0 * camber)
        center_y = -(radius - camber)
        division = np.linspace(0.0, np.pi, AIRFOIL_POINTS)
        x = half_chord * (1.0 - np.cos(division))
        y = np.sqrt(np.maximum(radius**2 - (x - half_chord) ** 2, 0.0)) + center_y
        y[0] = 0.0
        y[-1] = 0.0
        tangent_x = np.gradient(x)
        tangent_y = np.gradient(y)
        norm = np.hypot(tangent_x, tangent_y)
        normal_x = -tangent_y / norm
        normal_y = tangent_x / norm
        half_thickness = (
            0.5
            * AIRFOIL_THICKNESS_FRACTION
            * chord
            * np.sqrt(np.maximum(0.0, 1.0 - ((x - half_chord) / half_chord) ** 2))
        )
        upper = np.column_stack((x + normal_x * half_thickness, y + normal_y * half_thickness))
        lower = np.column_stack((x - normal_x * half_thickness, y - normal_y * half_thickness))
        coordinates = np.vstack((upper[::-1], lower[1:]))
        validate_airfoil_coordinates(coordinates)
        return coordinates

    def write_dat(self, path: Path | str) -> None:
        """Write Selig-ordered coordinates to an XFOIL-compatible ``.dat`` file."""
        coordinates = self.airfoil_coordinates()
        lines = ["wright-bemt section"] + [f"{x:.8f} {y:.8f}" for x, y in coordinates]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _parse_polar(self, path: Path, reynolds: float) -> pd.DataFrame:
        rows: list[tuple[float, float, float]] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            try:
                alpha, cl, cd = (float(parts[0]), float(parts[1]), float(parts[2]))
            except ValueError:
                continue
            rows.append((alpha, cl, cd))
        if not rows:
            raise ValueError(f"XFOIL produced no polar rows at Re={reynolds:g}")
        frame = pd.DataFrame.from_records(rows, columns=["alpha_deg", "cl", "cd"])
        frame = frame.reindex(columns=["alpha_deg", "cl", "cd"]).dropna()
        if not np.all(np.isfinite(frame.to_numpy())):
            raise ValueError(f"XFOIL produced nonfinite values at Re={reynolds:g}")
        expected = np.round(self.alpha_values, 6)
        observed = np.round(np.sort(frame["alpha_deg"].to_numpy()), 6)
        if len(observed) != len(expected) or not np.allclose(observed, expected):
            raise ValueError(f"XFOIL polar is incomplete at Re={reynolds:g}")
        frame = frame.sort_values("alpha_deg").reset_index(drop=True)
        frame["re"] = float(reynolds)
        return frame.loc[:, list(POLAR_COLUMNS)]

    def _run_xfoil(self, executable: str, reynolds: float) -> pd.DataFrame:
        with tempfile.TemporaryDirectory(prefix="wright-bemt-xfoil-") as directory:
            workdir = Path(directory)
            dat_path = workdir / "section.dat"
            polar_path = workdir / "polar.txt"
            self.write_dat(dat_path)
            commands = "\n".join(
                [
                    "LOAD section.dat",
                    "PANE",
                    "OPER",
                    "VISC",
                    "VPAR",
                    f"N {self.ncrit:g}",
                    f"RE {reynolds:g}",
                    "PACC",
                    "polar.txt",
                    "",
                    f"ASEQ {self.alpha_values[0]:g} {self.alpha_values[-1]:g} "
                    f"{self.alpha_values[1] - self.alpha_values[0]:g}",
                    "PACC",
                    "",
                    "QUIT",
                    "",
                ]
            )
            result = subprocess.run(
                [executable],
                input=commands,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=workdir,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(f"XFOIL exited with code {result.returncode} at Re={reynolds:g}")
            if not polar_path.exists():
                raise RuntimeError(f"XFOIL did not create a polar file at Re={reynolds:g}")
            return self._parse_polar(polar_path, reynolds)

    def _analytical_set(self) -> PolarSet:
        model = LowRePolarModel.analytical(self.geometry.aspect_ratio)
        return PolarSet(data=model.to_frame(), source="analytical", model=model)

    def generate(self) -> PolarSet:
        """Return a polar set, using XFOIL only when it is healthy.

        Returns:
            A :class:`PolarSet` tagged ``"xfoil"`` when every Reynolds number
            converged, otherwise the analytical fallback.
        """
        executable = shutil.which("xfoil")
        if executable is None:
            warnings.warn(
                "XFOIL executable not found; using the deterministic analytical polar model",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._analytical_set()
        try:
            frames = [self._run_xfoil(executable, re_value) for re_value in REYNOLDS_GRID]
            table = pd.concat(frames, ignore_index=True)
            model = LowRePolarModel.from_dataframe(
                table, self.geometry.aspect_ratio, source="xfoil"
            )
            return PolarSet(data=model.to_frame(), source="xfoil", model=model)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            warnings.warn(
                "XFOIL polar generation failed; using the deterministic analytical "
                f"polar model ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._analytical_set()
