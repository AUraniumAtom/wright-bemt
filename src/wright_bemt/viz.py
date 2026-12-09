"""Headless optimization dashboard for the Wright Stuff propeller."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .bemt import BEMTPropellerSolver
from .constants import (
    CRUISE_RPM,
    NEWTONS_TO_GRAMS_FORCE,
    OPT_MAX_STATIC_TORQUE_MNM,
    OPT_MIN_STATIC_THRUST_G,
    STATIC_AIRSPEED_M_S,
    STATIC_RPM,
)
from .optimizer import OptimizationResult
from .polars import LowRePolarModel

ADVANCE_RATIO_MIN = 0.05
ADVANCE_RATIO_MAX = 0.90
ADVANCE_RATIO_POINTS = 14


def plot_optimization_dashboard(
    result: OptimizationResult,
    output_path: Path | str,
) -> Path:
    """Render and save a 2x2 optimization dashboard as a PNG.

    Panels show baseline/optimized radial pitch, chord and twist diagnostics,
    efficiency versus advance ratio, and static thrust/torque against the
    optimizer constraints.

    Args:
        result: Completed optimization result carrying both geometries.
        output_path: Destination PNG path.  Parent directories are created.

    Returns:
        The resolved output path.

    Raises:
        RuntimeError: If the saved file is missing or empty.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    polar_model = LowRePolarModel.analytical(result.baseline_geometry.aspect_ratio)
    baseline_solver = BEMTPropellerSolver(result.baseline_geometry, polar_model)
    optimized_solver = BEMTPropellerSolver(result.optimized_geometry, polar_model)

    figure, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), constrained_layout=True)

    baseline_radial = baseline_solver.solve(CRUISE_RPM, 1.9).radial
    optimized_radial = optimized_solver.solve(CRUISE_RPM, 1.9).radial
    axes[0, 0].plot(
        baseline_radial["r_m"], baseline_radial["pitch_m"], marker="o", label="Baseline"
    )
    axes[0, 0].plot(
        optimized_radial["r_m"], optimized_radial["pitch_m"], marker="s", label="Optimized"
    )
    axes[0, 0].set_title("Radial pitch distribution")
    axes[0, 0].set_xlabel("Radius [m]")
    axes[0, 0].set_ylabel("Pitch [m]")
    axes[0, 0].legend()

    axes[0, 1].plot(baseline_radial["r_m"], baseline_radial["chord_m"], label="Baseline chord")
    axes[0, 1].plot(optimized_radial["r_m"], optimized_radial["chord_m"], label="Optimized chord")
    axes[0, 1].set_xlabel("Radius [m]")
    axes[0, 1].set_ylabel("Chord [m]")
    axes[0, 1].set_title("Chord and twist diagnostics")
    twin = axes[0, 1].twinx()
    twin.plot(
        baseline_radial["r_m"],
        baseline_radial["beta_deg"],
        linestyle="--",
        color="tab:red",
        label="Baseline twist",
    )
    twin.plot(
        optimized_radial["r_m"],
        optimized_radial["beta_deg"],
        linestyle=":",
        color="tab:purple",
        label="Optimized twist",
    )
    twin.set_ylabel("Blade angle [deg]")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    axes[0, 1].legend(handles + twin_handles, labels + twin_labels, fontsize="small")

    revolutions_per_second = CRUISE_RPM / 60.0
    diameter = 2.0 * result.baseline_geometry.radius_m
    advance_ratios = np.linspace(ADVANCE_RATIO_MIN, ADVANCE_RATIO_MAX, ADVANCE_RATIO_POINTS)
    for solver, label, marker in (
        (baseline_solver, "Baseline", "o"),
        (optimized_solver, "Optimized", "s"),
    ):
        efficiencies = [
            solver.solve(CRUISE_RPM, float(j * revolutions_per_second * diameter)).efficiency
            for j in advance_ratios
        ]
        axes[1, 0].plot(advance_ratios, efficiencies, marker=marker, label=label)
    axes[1, 0].set_title("Efficiency versus advance ratio")
    axes[1, 0].set_xlabel("Advance ratio J [-]")
    axes[1, 0].set_ylabel("Efficiency [-]")
    axes[1, 0].legend()

    baseline_static = baseline_solver.solve(STATIC_RPM, STATIC_AIRSPEED_M_S)
    optimized_static = optimized_solver.solve(STATIC_RPM, STATIC_AIRSPEED_M_S)
    labels = ["Baseline", "Optimized"]
    thrust_g = (
        np.array([baseline_static.thrust_n, optimized_static.thrust_n]) * NEWTONS_TO_GRAMS_FORCE
    )
    torque_mNm = np.array([baseline_static.torque_nm, optimized_static.torque_nm]) * 1000.0
    positions = np.arange(len(labels))
    axes[1, 1].bar(positions - 0.18, thrust_g, width=0.36, label="Static thrust [g]")
    axes[1, 1].axhline(
        OPT_MIN_STATIC_THRUST_G,
        color="tab:blue",
        linestyle="--",
        label=f"Thrust limit {OPT_MIN_STATIC_THRUST_G:g} g",
    )
    axes[1, 1].set_xticks(positions, labels)
    axes[1, 1].set_ylabel("Thrust [g]")
    torque_axis = axes[1, 1].twinx()
    torque_axis.bar(
        positions + 0.18, torque_mNm, width=0.36, color="tab:orange", label="Torque [mN m]"
    )
    torque_axis.axhline(
        OPT_MAX_STATIC_TORQUE_MNM,
        color="tab:orange",
        linestyle=":",
        label=f"Torque limit {OPT_MAX_STATIC_TORQUE_MNM:g} mN m",
    )
    torque_axis.set_ylabel("Torque [mN m]")
    axes[1, 1].set_title("Static loads against constraints")
    line_handles, line_labels = axes[1, 1].get_legend_handles_labels()
    torque_handles, torque_labels = torque_axis.get_legend_handles_labels()
    axes[1, 1].legend(line_handles + torque_handles, line_labels + torque_labels, fontsize="small")

    figure.suptitle("Wright Stuff propeller optimization dashboard")
    figure.savefig(destination, dpi=130)
    plt.close(figure)
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(f"failed to write a nonempty dashboard to {destination}")
    return destination
