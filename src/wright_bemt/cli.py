"""Command-line interface for ``wright-bemt``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .bemt import BEMTPropellerSolver, OperatingPointResult
from .constants import (
    CRUISE_AIRSPEED_M_S,
    DEFAULT_PITCH_KNOT_PD,
    NEWTONS_TO_GRAMS_FORCE,
    OPT_MAX_STATIC_TORQUE_MNM,
    OPT_MIN_STATIC_THRUST_G,
    STATIC_RPM,
)
from .flight import FlightSimulator, FlightSummary
from .geometry import IkaraGeometry
from .motor import RubberMotorModel
from .optimizer import PitchFlareOptimizer
from .polars import LowRePolarModel, XfoilPolarGenerator
from .viz import plot_optimization_dashboard


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _operating_point_payload(result: OperatingPointResult) -> dict[str, object]:
    return {
        "rpm": result.rpm,
        "v_inf_m_s": result.v_inf,
        "omega_rad_s": result.omega_rad_s,
        "advance_ratio": result.advance_ratio,
        "thrust_coefficient": result.thrust_coefficient,
        "power_coefficient": result.power_coefficient,
        "efficiency": result.efficiency,
        "thrust_n": result.thrust_n,
        "thrust_g": result.thrust_n * NEWTONS_TO_GRAMS_FORCE,
        "torque_nm": result.torque_nm,
        "torque_mNm": result.torque_nm * 1000.0,
        "power_w": result.power_w,
        "radial": result.radial.to_dict(orient="records"),
    }


def _geometry_from_args(args: argparse.Namespace) -> IkaraGeometry:
    return IkaraGeometry.from_root_tip(args.pd_root, args.pd_tip)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wright-bemt",
        description=(
            "Blade-element momentum analysis, flight simulation, and pitch "
            "optimization for the Wright Stuff rubber propeller."
        ),
    )
    parser.add_argument("--version", action="version", version=f"wright-bemt {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    solve = subparsers.add_parser("solve", help="Solve one operating point")
    solve.add_argument("--rpm", type=float, default=STATIC_RPM)
    solve.add_argument("--v-inf", type=float, default=CRUISE_AIRSPEED_M_S)
    solve.add_argument("--pd-root", type=float, default=DEFAULT_PITCH_KNOT_PD[0])
    solve.add_argument("--pd-tip", type=float, default=DEFAULT_PITCH_KNOT_PD[-1])
    solve.add_argument("--json-out", type=Path, default=None)

    sweep = subparsers.add_parser("sweep", help="Sweep RPM operating points")
    sweep.add_argument("--rpms", type=float, nargs="+", default=[250.0, 400.0, 600.0])
    sweep.add_argument("--v-inf", type=float, default=CRUISE_AIRSPEED_M_S)
    sweep.add_argument("--pd-root", type=float, default=DEFAULT_PITCH_KNOT_PD[0])
    sweep.add_argument("--pd-tip", type=float, default=DEFAULT_PITCH_KNOT_PD[-1])
    sweep.add_argument("--csv-out", type=Path, default=None)

    flight = subparsers.add_parser("flight", help="Simulate the rubber-motor flight")
    flight.add_argument("--max-turns", type=float, default=1400.0)
    flight.add_argument("--ceiling", type=float, default=8.0)
    flight.add_argument("--pd-root", type=float, default=DEFAULT_PITCH_KNOT_PD[0])
    flight.add_argument("--pd-tip", type=float, default=DEFAULT_PITCH_KNOT_PD[-1])
    flight.add_argument("--csv-out", type=Path, default=None)

    optimize = subparsers.add_parser("optimize", help="Optimize the four pitch knots")
    optimize.add_argument(
        "--objective", choices=("cruise_eta", "flight_time"), default="cruise_eta"
    )
    optimize.add_argument("--min-static-thrust-g", type=float, default=OPT_MIN_STATIC_THRUST_G)
    optimize.add_argument("--max-static-torque-mNm", type=float, default=OPT_MAX_STATIC_TORQUE_MNM)
    optimize.add_argument("--plot-out", type=Path, default=None)
    optimize.add_argument("--maxiter", type=int, default=40)

    polars = subparsers.add_parser("polars", help="Generate the tidy polar table")
    polars.add_argument("--pd-root", type=float, default=DEFAULT_PITCH_KNOT_PD[0])
    polars.add_argument("--pd-tip", type=float, default=DEFAULT_PITCH_KNOT_PD[-1])
    polars.add_argument("--csv-out", type=Path, default=None)

    return parser


def _run_solve(args: argparse.Namespace) -> int:
    geometry = _geometry_from_args(args)
    solver = BEMTPropellerSolver(geometry, LowRePolarModel.analytical(geometry.aspect_ratio))
    result = solver.solve(args.rpm, args.v_inf)
    print(f"rpm: {result.rpm:.3f}")
    print(f"v_inf: {result.v_inf:.3f} m/s")
    print(f"J: {result.advance_ratio:.6f}")
    print(f"CT: {result.thrust_coefficient:.6f}")
    print(f"CP: {result.power_coefficient:.6f}")
    print(f"eta: {result.efficiency:.6f}")
    print(f"thrust: {result.thrust_n:.6f} N ({result.thrust_n * NEWTONS_TO_GRAMS_FORCE:.3f} g)")
    print(f"torque: {result.torque_nm * 1000.0:.6f} mN m")
    print(f"power: {result.power_w:.6f} W")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = _operating_point_payload(result)
        args.json_out.write_text(
            json.dumps(payload, indent=2, allow_nan=False, default=_json_default),
            encoding="utf-8",
        )
        print(f"wrote JSON: {args.json_out}")
    return 0


def _run_sweep(args: argparse.Namespace) -> int:
    geometry = _geometry_from_args(args)
    solver = BEMTPropellerSolver(geometry, LowRePolarModel.analytical(geometry.aspect_ratio))
    records = []
    for rpm in args.rpms:
        result = solver.solve(rpm, args.v_inf)
        records.append(
            {
                "rpm": result.rpm,
                "v_inf_m_s": result.v_inf,
                "advance_ratio": result.advance_ratio,
                "thrust_coefficient": result.thrust_coefficient,
                "power_coefficient": result.power_coefficient,
                "efficiency": result.efficiency,
                "thrust_n": result.thrust_n,
                "thrust_g": result.thrust_n * NEWTONS_TO_GRAMS_FORCE,
                "torque_nm": result.torque_nm,
                "torque_mNm": result.torque_nm * 1000.0,
                "power_w": result.power_w,
            }
        )
    frame = pd.DataFrame.from_records(records)
    print(frame.to_string(index=False))
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv_out, index=False)
        print(f"wrote CSV: {args.csv_out}")
    return 0


def _summary_lines(summary: FlightSummary) -> list[str]:
    lines = [
        f"total_time_s: {summary.total_time_s:.3f}",
        f"max_altitude_m: {summary.max_altitude_m:.3f}",
        f"final_turns: {summary.final_turns:.3f}",
        f"mean_cruise_efficiency: {summary.mean_cruise_efficiency:.6f}",
        f"landing_altitude_m: {summary.landing_altitude_m:.6f}",
    ]
    for phase, duration in summary.phase_durations_s.items():
        lines.append(f"phase_{phase}_s: {duration:.3f}")
    return lines


def _run_flight(args: argparse.Namespace) -> int:
    geometry = _geometry_from_args(args)
    solver = BEMTPropellerSolver(geometry, LowRePolarModel.analytical(geometry.aspect_ratio))
    simulator = FlightSimulator(solver, RubberMotorModel())
    result = simulator.simulate(max_turns=args.max_turns, ceiling_m=args.ceiling)
    for line in _summary_lines(result.summary):
        print(line)
    if args.csv_out is not None:
        frame = pd.DataFrame.from_records([state.__dict__ for state in result.telemetry])
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv_out, index=False)
        print(f"wrote CSV: {args.csv_out}")
    return 0


def _run_optimize(args: argparse.Namespace) -> int:
    optimizer = PitchFlareOptimizer(
        objective=args.objective,
        min_static_thrust_g=args.min_static_thrust_g,
        max_static_torque_mNm=args.max_static_torque_mNm,
        maxiter=args.maxiter,
    )
    result = optimizer.optimize()
    print(f"success: {result.success}")
    print(f"message: {result.message}")
    print(f"objective: {result.objective}")
    print(f"baseline knots: {tuple(round(v, 6) for v in result.baseline_pitch_knots)}")
    print(f"optimized knots: {tuple(round(v, 6) for v in result.optimized_pitch_knots)}")
    print(f"baseline_eta: {result.baseline_eta:.6f}")
    print(f"optimized_eta: {result.optimized_eta:.6f}")
    print(f"baseline_static_thrust_g: {result.baseline_static_thrust_g:.6f}")
    print(f"optimized_static_thrust_g: {result.optimized_static_thrust_g:.6f}")
    print(f"baseline_static_torque_mNm: {result.baseline_static_torque_mNm:.6f}")
    print(f"optimized_static_torque_mNm: {result.optimized_static_torque_mNm:.6f}")
    if args.plot_out is not None:
        destination = plot_optimization_dashboard(result, args.plot_out)
        print(f"wrote PNG: {destination}")
    return 0 if result.success else 1


def _run_polars(args: argparse.Namespace) -> int:
    geometry = _geometry_from_args(args)
    polar_set = XfoilPolarGenerator(geometry).generate()
    print(f"source: {polar_set.source}")
    print(f"rows: {len(polar_set.data)}")
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        polar_set.data.to_csv(args.csv_out, index=False)
        print(f"wrote CSV: {args.csv_out}")
    else:
        print(polar_set.data.head(10).to_string(index=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``wright-bemt`` command-line interface.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: zero on success, one on a handled runtime error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "solve": _run_solve,
        "sweep": _run_sweep,
        "flight": _run_flight,
        "optimize": _run_optimize,
        "polars": _run_polars,
    }
    try:
        return handlers[args.command](args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
