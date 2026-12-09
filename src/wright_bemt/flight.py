"""Deterministic one-dimensional energy/phase flight simulation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from .bemt import BEMTPropellerSolver, OperatingPointResult
from .constants import (
    EQUILIBRIUM_BRACKET_FACTOR,
    EQUILIBRIUM_BRACKET_MAX_EXPANSIONS,
    EQUILIBRIUM_SCAN_POINTS,
    FLIGHT_AIRSPEED_M_S,
    FLIGHT_CEILING_M,
    FLIGHT_DT_S,
    FLIGHT_MASS_KG,
    FLIGHT_MAX_TIME_S,
    FLIGHT_RPM_MAX,
    FLIGHT_RPM_MIN,
    FLIGHT_STOP_RPM,
    FLIGHT_STOP_TURNS,
    FLIGHT_WARM_START_RPM,
    GLIDE_SINK_M_S,
    GRAVITY_M_S2,
)
from .motor import RubberMotorModel

FlightPhase = Literal["climb", "cruise", "letdown", "glide"]
PHASE_ORDER: tuple[FlightPhase, ...] = ("climb", "cruise", "letdown", "glide")


@dataclass(frozen=True)
class FlightState:
    """One telemetry sample at a simulated time."""

    time_s: float
    turns: float
    rpm: float
    thrust_n: float
    torque_nm: float
    power_w: float
    efficiency: float
    altitude_m: float
    climb_rate_m_s: float
    phase: FlightPhase


@dataclass(frozen=True)
class FlightSummary:
    """Typed summary of a completed flight."""

    total_time_s: float
    max_altitude_m: float
    phase_durations_s: dict[str, float]
    final_turns: float
    mean_cruise_efficiency: float
    landing_altitude_m: float


@dataclass(frozen=True)
class FlightResult:
    """Ordered telemetry and its summary."""

    telemetry: tuple[FlightState, ...]
    summary: FlightSummary


class FlightSimulator:
    """Unwind a rubber motor through climb, cruise, let-down, and glide.

    Powered steps solve ``Q_prop(Omega, V_inf) - Q_motor(theta) = 0`` with a
    bounded, bracketed Brent search warm-started near the previous RPM.  Turns
    unwind as ``dtheta/dt = -Omega/(2*pi)``.  Altitude follows
    ``dh/dt = (T*V_inf - m*g*V_sink)/(m*g)`` while powered; after the motor
    stops the model glides down at the fixed sink rate.

    Args:
        solver: BEMT solver for the current geometry.
        motor: Rubber-motor torque model.
        mass_kg: Aircraft mass in kilograms.
        airspeed_m_s: Fixed powered axial airspeed in metres per second.
        glide_sink_m_s: Fixed unpowered sink rate in metres per second.
        dt_s: Fixed integration step in seconds.
        ceiling_m: Altitude ceiling in metres.
        max_time_s: Abort threshold in seconds.

    Raises:
        ValueError: If any parameter is nonfinite or nonpositive where
            required.
    """

    def __init__(
        self,
        solver: BEMTPropellerSolver,
        motor: RubberMotorModel,
        *,
        mass_kg: float = FLIGHT_MASS_KG,
        airspeed_m_s: float = FLIGHT_AIRSPEED_M_S,
        glide_sink_m_s: float = GLIDE_SINK_M_S,
        dt_s: float = FLIGHT_DT_S,
        ceiling_m: float = FLIGHT_CEILING_M,
        max_time_s: float = FLIGHT_MAX_TIME_S,
    ) -> None:
        self.solver = solver
        self.motor = motor
        for name, value in (
            ("mass_kg", mass_kg),
            ("airspeed_m_s", airspeed_m_s),
            ("glide_sink_m_s", glide_sink_m_s),
            ("dt_s", dt_s),
            ("ceiling_m", ceiling_m),
            ("max_time_s", max_time_s),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        self.mass_kg = float(mass_kg)
        self.airspeed_m_s = float(airspeed_m_s)
        self.glide_sink_m_s = float(glide_sink_m_s)
        self.dt_s = float(dt_s)
        self.ceiling_m = float(ceiling_m)
        self.max_time_s = float(max_time_s)

    def _equilibrium(self, turns: float, rpm_guess: float) -> OperatingPointResult:
        target_torque = float(self.motor.torque(turns))
        points: dict[float, OperatingPointResult] = {}

        def torque_residual(rpm: float) -> float:
            if rpm not in points:
                points[rpm] = self.solver.solve(rpm, self.airspeed_m_s)
            return points[rpm].torque_nm - target_torque

        guess = min(max(rpm_guess, FLIGHT_RPM_MIN), FLIGHT_RPM_MAX)
        residual_guess = torque_residual(guess)
        if abs(residual_guess) <= 1.0e-12:
            return points[guess]

        low = max(FLIGHT_RPM_MIN, guess / EQUILIBRIUM_BRACKET_FACTOR)
        high = min(FLIGHT_RPM_MAX, guess * EQUILIBRIUM_BRACKET_FACTOR)
        low_value = torque_residual(low)
        high_value = torque_residual(high)
        for _ in range(EQUILIBRIUM_BRACKET_MAX_EXPANSIONS):
            if low_value * high_value <= 0.0:
                break
            low = max(FLIGHT_RPM_MIN, low / EQUILIBRIUM_BRACKET_FACTOR)
            high = min(FLIGHT_RPM_MAX, high * EQUILIBRIUM_BRACKET_FACTOR)
            low_value = torque_residual(low)
            high_value = torque_residual(high)
        if low_value * high_value > 0.0:
            scan = np.geomspace(FLIGHT_RPM_MIN, FLIGHT_RPM_MAX, EQUILIBRIUM_SCAN_POINTS)
            values = [torque_residual(float(rpm)) for rpm in scan]
            brackets = [
                index for index in range(len(scan) - 1) if values[index] * values[index + 1] <= 0.0
            ]
            if not brackets:
                raise RuntimeError(
                    "failed to bracket a powered equilibrium at "
                    f"turns={turns:.6g}; motor torque={target_torque:.6g} N*m"
                )
            centers = [0.5 * (scan[i] + scan[i + 1]) for i in brackets]
            selected = brackets[int(np.argmin(np.abs(np.asarray(centers) - guess)))]
            low = float(scan[selected])
            high = float(scan[selected + 1])
        rpm = brentq(
            torque_residual,
            low,
            high,
            xtol=1.0e-6,
            rtol=1.0e-10,
            maxiter=100,
        )
        if not np.isfinite(rpm) or rpm <= 0.0:
            raise RuntimeError(f"nonfinite equilibrium RPM at turns={turns:.6g}")
        closest = min(points, key=lambda value: abs(value - rpm))
        if abs(closest - rpm) <= 1.0e-4:
            result = points[closest]
        else:
            result = self.solver.solve(float(rpm), self.airspeed_m_s)
        if not np.all(
            np.isfinite(
                [
                    result.rpm,
                    result.thrust_n,
                    result.torque_nm,
                    result.power_w,
                    result.efficiency,
                ]
            )
        ):
            raise RuntimeError(f"nonfinite equilibrium state at turns={turns:.6g}")
        return result

    def _state(
        self,
        time_s: float,
        turns: float,
        phase: FlightPhase,
        altitude_m: float,
        climb_rate_m_s: float,
        operating_point: OperatingPointResult | None,
    ) -> FlightState:
        if operating_point is None:
            return FlightState(
                time_s=float(time_s),
                turns=float(turns),
                rpm=0.0,
                thrust_n=0.0,
                torque_nm=0.0,
                power_w=0.0,
                efficiency=0.0,
                altitude_m=float(altitude_m),
                climb_rate_m_s=float(climb_rate_m_s),
                phase=phase,
            )
        return FlightState(
            time_s=float(time_s),
            turns=float(turns),
            rpm=float(operating_point.rpm),
            thrust_n=float(operating_point.thrust_n),
            torque_nm=float(operating_point.torque_nm),
            power_w=float(operating_point.power_w),
            efficiency=float(operating_point.efficiency),
            altitude_m=float(altitude_m),
            climb_rate_m_s=float(climb_rate_m_s),
            phase=phase,
        )

    def simulate(
        self,
        *,
        max_turns: float | None = None,
        ceiling_m: float | None = None,
    ) -> FlightResult:
        """Run the deterministic flight from a fully wound motor.

        Args:
            max_turns: Initial remaining turns; defaults to ``motor.n_max``.
            ceiling_m: Optional ceiling override in metres.

        Returns:
            A :class:`FlightResult` containing ordered telemetry and summary.

        Raises:
            ValueError: If the requested turns or ceiling are invalid.
            RuntimeError: If a state is nonfinite, an equilibrium fails, or
                the configured maximum time is exceeded.
        """
        total_turns = self.motor.n_max if max_turns is None else float(max_turns)
        if not np.isfinite(total_turns) or total_turns < 0.0 or total_turns > self.motor.n_max:
            raise ValueError("max_turns must lie within [0, motor.n_max]")
        ceiling = self.ceiling_m if ceiling_m is None else float(ceiling_m)
        if not np.isfinite(ceiling) or ceiling <= 0.0:
            raise ValueError("ceiling_m must be finite and positive")

        time_s = 0.0
        altitude = 0.0
        turns = total_turns
        rpm_guess = FLIGHT_WARM_START_RPM
        previous_target_torque = float(self.motor.torque(turns)) if turns > 0.0 else 0.0
        phase: FlightPhase = "climb"
        powered = turns > FLIGHT_STOP_TURNS
        telemetry: list[FlightState] = []

        initial_point = self._equilibrium(turns, rpm_guess) if powered else None
        if initial_point is not None:
            climb_rate = (
                initial_point.thrust_n * self.airspeed_m_s
                - self.mass_kg * GRAVITY_M_S2 * self.glide_sink_m_s
            ) / (self.mass_kg * GRAVITY_M_S2)
            rpm_guess = initial_point.rpm
        else:
            climb_rate = 0.0
        telemetry.append(self._state(time_s, turns, phase, altitude, climb_rate, initial_point))

        while True:
            if time_s > self.max_time_s:
                raise RuntimeError(
                    f"flight exceeded the configured {self.max_time_s:g} s maximum time"
                )
            if powered and turns <= FLIGHT_STOP_TURNS:
                powered = False
            if powered:
                target_torque = float(self.motor.torque(turns))
                if previous_target_torque > 0.0 and rpm_guess > 0.0:
                    rpm_guess = rpm_guess * math.sqrt(target_torque / previous_target_torque)
                try:
                    point = self._equilibrium(turns, rpm_guess)
                except RuntimeError:
                    raise
                if point.rpm <= FLIGHT_STOP_RPM:
                    powered = False
                    point = None
            else:
                point = None

            if not powered:
                if altitude <= 0.0:
                    if telemetry[-1].phase != "glide" or telemetry[-1].altitude_m > 0.0:
                        telemetry.append(
                            self._state(time_s, turns, "glide", 0.0, -self.glide_sink_m_s, None)
                        )
                    break
                step = min(self.dt_s, altitude / self.glide_sink_m_s)
                altitude = max(0.0, altitude - self.glide_sink_m_s * step)
                time_s += step
                telemetry.append(
                    self._state(time_s, turns, "glide", altitude, -self.glide_sink_m_s, None)
                )
                if altitude <= 0.0:
                    break
                continue

            rpm_guess = point.rpm
            previous_target_torque = float(self.motor.torque(turns))
            climb_rate = (
                point.thrust_n * self.airspeed_m_s
                - self.mass_kg * GRAVITY_M_S2 * self.glide_sink_m_s
            ) / (self.mass_kg * GRAVITY_M_S2)
            if altitude >= ceiling - 1.0e-12:
                if climb_rate >= 0.0:
                    phase = "cruise"
                    step = self.dt_s
                    altitude = ceiling
                    step_rate = 0.0
                else:
                    phase = "letdown"
                    step = self.dt_s
                    step_rate = climb_rate
            elif climb_rate > 0.0:
                phase = "climb"
                step = self.dt_s
                step_rate = climb_rate
            else:
                phase = "letdown"
                step = self.dt_s
                step_rate = climb_rate

            if step_rate < 0.0:
                if altitude + step_rate * step <= 0.0:
                    step = altitude / -step_rate
                    altitude = 0.0
                else:
                    altitude = max(0.0, altitude + step_rate * step)
            else:
                altitude = min(ceiling, altitude + step_rate * step)
                if altitude >= ceiling:
                    altitude = ceiling
                    if climb_rate > 0.0:
                        phase = "cruise"
                        step_rate = 0.0

            turns = max(0.0, turns - point.omega_rad_s / (2.0 * math.pi) * step)
            time_s += step
            state = self._state(time_s, turns, phase, altitude, step_rate, point)
            scalar_values = (
                state.time_s,
                state.turns,
                state.rpm,
                state.thrust_n,
                state.torque_nm,
                state.power_w,
                state.efficiency,
                state.altitude_m,
                state.climb_rate_m_s,
            )
            if not np.all(np.isfinite(scalar_values)):
                raise RuntimeError("flight produced a nonfinite state")
            telemetry.append(state)
            if altitude <= 0.0:
                break
            if turns <= FLIGHT_STOP_TURNS:
                powered = False

        return self._summarise(tuple(telemetry))

    def _summarise(self, telemetry: tuple[FlightState, ...]) -> FlightResult:
        durations = dict.fromkeys(PHASE_ORDER, 0.0)
        for previous, current in itertools.pairwise(telemetry):
            durations[current.phase] += current.time_s - previous.time_s
        cruise_efficiencies = [state.efficiency for state in telemetry if state.phase == "cruise"]
        summary = FlightSummary(
            total_time_s=telemetry[-1].time_s,
            max_altitude_m=max(state.altitude_m for state in telemetry),
            phase_durations_s=durations,
            final_turns=telemetry[-1].turns,
            mean_cruise_efficiency=(
                float(np.mean(cruise_efficiencies)) if cruise_efficiencies else 0.0
            ),
            landing_altitude_m=telemetry[-1].altitude_m,
        )
        if not np.all(
            np.isfinite(
                [
                    summary.total_time_s,
                    summary.max_altitude_m,
                    summary.final_turns,
                    summary.mean_cruise_efficiency,
                    summary.landing_altitude_m,
                    *summary.phase_durations_s.values(),
                ]
            )
        ):
            raise RuntimeError("flight summary contains nonfinite values")
        return FlightResult(telemetry=telemetry, summary=summary)
