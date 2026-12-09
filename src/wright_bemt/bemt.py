"""Singularity-free blade-element momentum theory for the rubber propeller."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import simpson
from scipy.optimize import brentq

from .constants import (
    DEGREES_PER_RADIAN,
    NU_M2_S,
    PHI_BRACKET_MAX_RAD,
    PHI_BRACKET_MIN_RAD,
    PHI_BRACKET_POINTS,
    PHI_BRENTQ_XTOL,
    PRANDTL_F_MAX,
    PRANDTL_F_MIN,
    RHO_KG_M3,
    STATIC_INFLOW_FLOOR_M_S,
)
from .geometry import IkaraGeometry
from .polars import LowRePolarModel

RADIAL_COLUMNS = (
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
)


@dataclass(frozen=True)
class OperatingPointResult:
    """Scalar performance plus radial diagnostics for one operating point.

    Attributes:
        rpm: Rotational speed in revolutions per minute.
        v_inf: Axial freestream airspeed in metres per second.
        omega_rad_s: Rotational speed in radians per second.
        advance_ratio: ``J = V_inf / (n*D)``, zero when static.
        thrust_coefficient: ``CT = T / (rho*n**2*D**4)``.
        power_coefficient: ``CP = P / (rho*n**3*D**5)``.
        efficiency: Propulsive efficiency ``J*CT/CP``, zero when static.
        thrust_n: Integrated thrust in newtons.
        torque_nm: Integrated shaft torque in newton-metres.
        power_w: Shaft power ``Q*Omega`` in watts.
        radial: Per-station diagnostics as a DataFrame.
    """

    rpm: float
    v_inf: float
    omega_rad_s: float
    advance_ratio: float
    thrust_coefficient: float
    power_coefficient: float
    efficiency: float
    thrust_n: float
    torque_nm: float
    power_w: float
    radial: pd.DataFrame


def integrate_radial_load(
    density: np.ndarray | list[float], radius_m: np.ndarray | list[float]
) -> float:
    """Integrate a radial load density with composite Simpson's rule.

    Args:
        density: Load density per unit radius.
        radius_m: Strictly increasing radial stations in metres.

    Returns:
        The integrated load.

    Raises:
        ValueError: If arrays differ in length or contain nonfinite values.
    """
    values = np.asarray(density, dtype=float)
    radius = np.asarray(radius_m, dtype=float)
    if values.shape != radius.shape or values.ndim != 1:
        raise ValueError("density and radius must be one-dimensional and equal length")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(radius)):
        raise ValueError("density and radius must be finite")
    return float(simpson(values, x=radius))


def prandtl_loss_factors(
    phi_rad: np.ndarray | float,
    radius_m: np.ndarray | float,
    tip_radius_m: float,
    hub_radius_m: float,
    blade_count: int,
) -> np.ndarray:
    """Compute clipped Prandtl tip and hub loss factors ``F``.

    Args:
        phi_rad: Inflow angle in radians.
        radius_m: Local radius in metres.
        tip_radius_m: Propeller tip radius in metres.
        hub_radius_m: Hub radius in metres.
        blade_count: Number of blades.

    Returns:
        Total loss factor clipped to ``[1e-3, 1]``; both hub and tip
        endpoints therefore return ``1e-3``.
    """
    if np.ndim(phi_rad) == 0 and np.ndim(radius_m) == 0:
        phi = float(phi_rad)
        radius = float(radius_m)
        sin_phi = math.sin(min(max(phi, 1.0e-9), math.pi / 2.0))
        f_tip = max(
            0.5 * blade_count * (tip_radius_m - radius) / (max(radius, 1e-12) * sin_phi), 0.0
        )
        f_hub = max(0.5 * blade_count * (radius - hub_radius_m) / (hub_radius_m * sin_phi), 0.0)
        factor = (2.0 / math.pi) * math.acos(math.exp(-f_tip))
        hub_factor = (2.0 / math.pi) * math.acos(math.exp(-f_hub))
        return float(min(max(factor * hub_factor, PRANDTL_F_MIN), PRANDTL_F_MAX))
    phi = np.asarray(phi_rad, dtype=float)
    radius = np.asarray(radius_m, dtype=float)
    sin_phi = np.sin(np.clip(phi, 1.0e-9, math.pi / 2.0))
    safe_radius = np.maximum(radius, 1.0e-12)
    f_tip = 0.5 * blade_count * (tip_radius_m - radius) / (safe_radius * sin_phi)
    f_hub = 0.5 * blade_count * (radius - hub_radius_m) / (hub_radius_m * sin_phi)
    f_tip = np.maximum(f_tip, 0.0)
    f_hub = np.maximum(f_hub, 0.0)
    factor = (2.0 / math.pi) * np.arccos(np.exp(-f_tip))
    hub_factor = (2.0 / math.pi) * np.arccos(np.exp(-f_hub))
    return np.clip(factor * hub_factor, PRANDTL_F_MIN, PRANDTL_F_MAX)


class BEMTPropellerSolver:
    """Residual-based BEMT solver with implicit Reynolds coupling.

    Each interior station solves the axial momentum thrust balance for the
    inflow angle ``phi`` using an 80-point bracket grid, the sign-change
    bracket nearest the geometric inflow angle, and Brent polishing.  Blade
    element torque is integrated directly with Simpson's rule.

    Args:
        geometry: Propeller geometry.
        polar_model: Validated low-Re polar model.
        rho: Air density in kg/m^3.
        nu: Kinematic viscosity in m^2/s.
    """

    def __init__(
        self,
        geometry: IkaraGeometry,
        polar_model: LowRePolarModel,
        *,
        rho: float = RHO_KG_M3,
        nu: float = NU_M2_S,
    ) -> None:
        self.geometry = geometry
        self.polar_model = polar_model
        if not np.isfinite(rho) or rho <= 0.0:
            raise ValueError("rho must be finite and positive")
        if not np.isfinite(nu) or nu <= 0.0:
            raise ValueError("nu must be finite and positive")
        self.rho = float(rho)
        self.nu = float(nu)

    def _loss_at(self, phi: float, radius: float) -> float:
        return float(
            prandtl_loss_factors(
                phi,
                radius,
                self.geometry.radius_m,
                self.geometry.hub_radius_m,
                self.geometry.blade_count,
            )
        )

    def _residual(
        self,
        phi: np.ndarray | float,
        radius: float,
        beta: float,
        chord: float,
        v_inf: float,
        omega: float,
    ) -> np.ndarray:
        phi_array = np.asarray(phi, dtype=float)
        cos_phi = np.maximum(np.cos(phi_array), 1.0e-9)
        relative_speed = omega * radius / cos_phi
        alpha_deg = (beta - phi_array) * DEGREES_PER_RADIAN
        reynolds = relative_speed * chord / self.nu
        cl, cd = self.polar_model.evaluate(alpha_deg, reynolds)
        loss = prandtl_loss_factors(
            phi_array,
            radius,
            self.geometry.radius_m,
            self.geometry.hub_radius_m,
            self.geometry.blade_count,
        )
        solidity = self.geometry.blade_count * chord / (2.0 * math.pi * radius)
        return 4.0 * loss * np.sin(phi_array) * (
            np.sin(phi_array) - v_inf / relative_speed
        ) - solidity * (cl * np.cos(phi_array) - cd * np.sin(phi_array))

    def _solve_phi(
        self,
        radius: float,
        beta: float,
        chord: float,
        v_inf: float,
        omega: float,
    ) -> float:
        grid = np.linspace(PHI_BRACKET_MIN_RAD, PHI_BRACKET_MAX_RAD, PHI_BRACKET_POINTS)
        residuals = np.asarray(
            self._residual(grid, radius, beta, chord, v_inf, omega),
            dtype=float,
        )
        if not np.all(np.isfinite(residuals)):
            raise RuntimeError(f"nonfinite BEMT residual at r={radius:.6g} m")
        phi_geom = math.atan2(max(v_inf, STATIC_INFLOW_FLOOR_M_S), omega * radius)
        exact = np.flatnonzero(residuals == 0.0)
        if exact.size:
            return float(grid[exact[np.argmin(np.abs(grid[exact] - phi_geom))]])
        crossings = np.flatnonzero(residuals[:-1] * residuals[1:] < 0.0)
        if crossings.size == 0:
            raise RuntimeError(
                "no physical BEMT inflow bracket at "
                f"r={radius:.6g} m, V_inf={v_inf:.6g} m/s, Omega={omega:.6g} rad/s"
            )
        centers = 0.5 * (grid[crossings] + grid[crossings + 1])
        selected = int(crossings[np.argmin(np.abs(centers - phi_geom))])

        def objective(value: float) -> float:
            return float(self._residual(value, radius, beta, chord, v_inf, omega))

        return float(
            brentq(
                objective,
                float(grid[selected]),
                float(grid[selected + 1]),
                xtol=PHI_BRENTQ_XTOL,
            )
        )

    def solve(self, rpm: float, v_inf: float) -> OperatingPointResult:
        """Solve one operating point.

        Args:
            rpm: Rotational speed in revolutions per minute (must be positive).
            v_inf: Axial airspeed in metres per second (must be nonnegative).

        Returns:
            An :class:`OperatingPointResult` with a radial diagnostics frame.

        Raises:
            ValueError: If ``rpm`` is nonpositive or ``v_inf`` is negative.
            RuntimeError: If any interior station has no physical root or the
                solution is nonfinite.
        """
        if not np.isfinite(rpm) or rpm <= 0.0:
            raise ValueError("rpm must be finite and positive")
        if not np.isfinite(v_inf) or v_inf < 0.0:
            raise ValueError("v_inf must be finite and nonnegative")
        geometry = self.geometry
        omega = rpm * 2.0 * math.pi / 60.0
        radii = geometry.radii_m
        rows: list[dict[str, float]] = []
        for index in range(geometry.n_stations):
            radius = float(radii[index])
            chord = float(geometry.chords_m[index])
            beta = float(geometry.beta_rad[index])
            if chord <= 0.0:
                phi = math.atan2(max(v_inf, STATIC_INFLOW_FLOOR_M_S), omega * radius)
                relative_speed = omega * radius / math.cos(phi)
                alpha_deg = (beta - phi) * DEGREES_PER_RADIAN
                loss = self._loss_at(phi, radius)
                rows.append(
                    self._row(
                        index,
                        radius,
                        chord,
                        beta,
                        phi,
                        alpha_deg,
                        relative_speed,
                        0.0,
                        0.0,
                        0.0,
                        loss,
                        0.0,
                        0.0,
                    )
                )
                continue
            phi = self._solve_phi(radius, beta, chord, v_inf, omega)
            if not np.isfinite(phi):
                raise RuntimeError(f"BEMT produced a nonfinite inflow angle at r={radius:.6g}")
            alpha_deg = (beta - phi) * DEGREES_PER_RADIAN
            relative_speed = omega * radius / math.cos(phi)
            reynolds = relative_speed * chord / self.nu
            cl, cd = self.polar_model.evaluate(alpha_deg, reynolds)
            loss = self._loss_at(phi, radius)
            thrust_density = (
                0.5
                * self.rho
                * relative_speed**2
                * geometry.blade_count
                * chord
                * (float(cl) * math.cos(phi) - float(cd) * math.sin(phi))
            )
            torque_density = (
                0.5
                * self.rho
                * relative_speed**2
                * geometry.blade_count
                * chord
                * radius
                * (float(cl) * math.sin(phi) + float(cd) * math.cos(phi))
            )
            rows.append(
                self._row(
                    index,
                    radius,
                    chord,
                    beta,
                    phi,
                    alpha_deg,
                    relative_speed,
                    float(reynolds),
                    float(cl),
                    float(cd),
                    loss,
                    thrust_density,
                    torque_density,
                )
            )
        radial = pd.DataFrame.from_records(rows, columns=list(RADIAL_COLUMNS))
        if not np.all(np.isfinite(radial.to_numpy())):
            raise RuntimeError("BEMT radial solution contains nonfinite values")
        thrust = integrate_radial_load(
            radial["thrust_density_n_per_m"].to_numpy(), radial["r_m"].to_numpy()
        )
        torque = integrate_radial_load(
            radial["torque_density_nm_per_m"].to_numpy(), radial["r_m"].to_numpy()
        )
        power = torque * omega
        diameter = 2.0 * geometry.radius_m
        revolutions_per_second = rpm / 60.0
        advance_ratio = v_inf / (revolutions_per_second * diameter) if v_inf > 0.0 else 0.0
        thrust_coefficient = thrust / (self.rho * revolutions_per_second**2 * diameter**4)
        power_coefficient = power / (self.rho * revolutions_per_second**3 * diameter**5)
        if advance_ratio > 0.0 and power_coefficient > 0.0:
            efficiency = advance_ratio * thrust_coefficient / power_coefficient
        else:
            efficiency = 0.0
        result = OperatingPointResult(
            rpm=float(rpm),
            v_inf=float(v_inf),
            omega_rad_s=omega,
            advance_ratio=float(advance_ratio),
            thrust_coefficient=float(thrust_coefficient),
            power_coefficient=float(power_coefficient),
            efficiency=float(efficiency),
            thrust_n=float(thrust),
            torque_nm=float(torque),
            power_w=float(power),
            radial=radial,
        )
        scalars = (
            result.omega_rad_s,
            result.advance_ratio,
            result.thrust_coefficient,
            result.power_coefficient,
            result.efficiency,
            result.thrust_n,
            result.torque_nm,
            result.power_w,
        )
        if not np.all(np.isfinite(scalars)):
            raise RuntimeError("BEMT produced nonfinite scalar performance values")
        return result

    def _row(
        self,
        index: int,
        radius: float,
        chord: float,
        beta: float,
        phi: float,
        alpha_deg: float,
        relative_speed: float,
        reynolds: float,
        cl: float,
        cd: float,
        loss: float,
        thrust_density: float,
        torque_density: float,
    ) -> dict[str, float]:
        geometry = self.geometry
        return {
            "r_m": radius,
            "xi": float(geometry.xi[index]),
            "chord_m": chord,
            "pitch_ratio": float(geometry.pitch_ratios[index]),
            "pitch_m": float(geometry.pitch_m[index]),
            "solidity": float(geometry.solidity[index]),
            "beta_deg": beta * DEGREES_PER_RADIAN,
            "phi_deg": phi * DEGREES_PER_RADIAN,
            "alpha_deg": alpha_deg,
            "w_m_s": relative_speed,
            "re": reynolds,
            "cl": cl,
            "cd": cd,
            "prandtl_f": loss,
            "thrust_density_n_per_m": thrust_density,
            "torque_density_nm_per_m": torque_density,
        }
