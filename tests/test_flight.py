"""Flight phase-machine and telemetry tests."""

from __future__ import annotations

import numpy as np
import pytest

from wright_bemt import FlightResult, FlightSimulator
from wright_bemt.constants import (
    FLIGHT_CEILING_M,
    FLIGHT_DT_S,
    FLIGHT_MASS_KG,
)


def test_baseline_visits_all_phases_in_order(baseline_flight: FlightResult) -> None:
    phases = []
    for state in baseline_flight.telemetry:
        if not phases or phases[-1] != state.phase:
            phases.append(state.phase)
    assert phases == ["climb", "cruise", "letdown", "glide"]
    for phase in phases:
        assert baseline_flight.summary.phase_durations_s[phase] > 0.0


def test_baseline_lands_and_respects_ceiling(baseline_flight: FlightResult) -> None:
    summary = baseline_flight.summary
    assert summary.landing_altitude_m == 0.0
    assert baseline_flight.telemetry[-1].altitude_m == 0.0
    assert summary.max_altitude_m <= FLIGHT_CEILING_M + 1.0e-12
    assert summary.max_altitude_m == pytest.approx(FLIGHT_CEILING_M)


def test_time_and_turns_are_monotonic(baseline_flight: FlightResult) -> None:
    times = np.array([state.time_s for state in baseline_flight.telemetry])
    turns = np.array([state.turns for state in baseline_flight.telemetry])
    assert np.all(np.diff(times) > 0.0)
    assert np.all(np.diff(turns) <= 1.0e-12)
    assert turns[0] == pytest.approx(baseline_flight.telemetry[0].turns)
    assert turns[-1] == 0.0


def test_summary_durations_match_telemetry(baseline_flight: FlightResult) -> None:
    summary = baseline_flight.summary
    total_from_phases = sum(summary.phase_durations_s.values())
    assert total_from_phases == pytest.approx(summary.total_time_s, abs=1e-9)
    assert summary.total_time_s == pytest.approx(baseline_flight.telemetry[-1].time_s)


def test_cruise_means_use_only_cruise_rows(baseline_flight: FlightResult) -> None:
    values = [state.efficiency for state in baseline_flight.telemetry if state.phase == "cruise"]
    assert values
    assert baseline_flight.summary.mean_cruise_efficiency == pytest.approx(float(np.mean(values)))
    assert 0.0 < baseline_flight.summary.mean_cruise_efficiency <= 1.0


def test_final_glide_state_is_unpowered(baseline_flight: FlightResult) -> None:
    final = baseline_flight.telemetry[-1]
    assert final.phase == "glide"
    assert final.rpm == 0.0
    assert final.thrust_n == 0.0
    assert final.torque_nm == 0.0
    assert final.power_w == 0.0
    assert final.climb_rate_m_s == pytest.approx(-0.25)


def test_zero_turn_flight_is_immediate_glide(solver, motor) -> None:
    simulator = FlightSimulator(solver, motor)
    result = simulator.simulate(max_turns=0.0, ceiling_m=1.0)
    assert result.summary.total_time_s == 0.0
    assert result.summary.landing_altitude_m == 0.0
    assert result.telemetry[-1].phase == "glide"


def test_simulator_rejects_invalid_settings(solver, motor) -> None:
    with pytest.raises(ValueError):
        FlightSimulator(solver, motor, mass_kg=0.0)
    with pytest.raises(ValueError):
        FlightSimulator(solver, motor, dt_s=-1.0)
    with pytest.raises(ValueError):
        FlightSimulator(solver, motor).simulate(max_turns=-1.0)
    with pytest.raises(ValueError):
        FlightSimulator(solver, motor).simulate(max_turns=motor.n_max + 1.0)
    with pytest.raises(ValueError):
        FlightSimulator(solver, motor).simulate(ceiling_m=0.0)


def test_defaults_are_documented_values(solver, motor) -> None:
    simulator = FlightSimulator(solver, motor)
    assert simulator.mass_kg == FLIGHT_MASS_KG
    assert simulator.dt_s == FLIGHT_DT_S
    assert simulator.ceiling_m == FLIGHT_CEILING_M
