"""CLI subcommand and installed-entry-point smoke tests."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

from wright_bemt.cli import main


def test_solve_writes_strict_json(tmp_path: Path) -> None:
    path = tmp_path / "solve.json"
    assert main(["solve", "--rpm", "420", "--v-inf", "1.9", "--json-out", str(path)]) == 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["rpm"] == pytest.approx(420.0)
    assert payload["thrust_n"] > 0.0
    assert len(payload["radial"]) == 35
    assert all(np_is_finite(record["thrust_density_n_per_m"]) for record in payload["radial"])


def np_is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def test_sweep_writes_csv_without_radial(tmp_path: Path) -> None:
    path = tmp_path / "sweep.csv"
    assert main(["sweep", "--rpms", "250", "400", "600", "--csv-out", str(path)]) == 0
    frame = pd.read_csv(path)
    assert len(frame) == 3
    assert "radial" not in frame.columns
    assert {"rpm", "thrust_n", "efficiency"}.issubset(frame.columns)
    assert (frame["rpm"].to_numpy() == [250.0, 400.0, 600.0]).all()


def test_flight_writes_telemetry_csv(tmp_path: Path) -> None:
    path = tmp_path / "flight.csv"
    assert (
        main(
            [
                "flight",
                "--max-turns",
                "120",
                "--ceiling",
                "0.5",
                "--csv-out",
                str(path),
            ]
        )
        == 0
    )
    frame = pd.read_csv(path)
    assert not frame.empty
    assert {"time_s", "phase", "altitude_m", "turns"}.issubset(frame.columns)
    assert frame["time_s"].is_monotonic_increasing


def test_optimize_writes_dashboard(tmp_path: Path) -> None:
    path = tmp_path / "dashboard.png"
    assert main(["optimize", "--objective", "cruise_eta", "--plot-out", str(path)]) == 0
    assert path.exists()
    assert path.stat().st_size > 0


def test_polars_writes_csv(tmp_path: Path) -> None:
    path = tmp_path / "polars.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["polars", "--csv-out", str(path)]) == 0
    frame = pd.read_csv(path)
    assert len(frame) == 125
    assert list(frame.columns) == ["re", "alpha_deg", "cl", "cd"]


def test_invalid_solver_run_returns_nonzero() -> None:
    assert main(["solve", "--rpm", "0", "--v-inf", "1.9"]) == 1


def test_installed_console_script_smoke() -> None:
    executable = Path(sys.executable).with_name("wright-bemt.exe")
    if not executable.exists():
        executable = Path(sys.executable).with_name("wright-bemt")
    if not executable.exists():
        pytest.skip("installed console script not found")
    result = subprocess.run(
        [str(executable), "solve", "--rpm", "420", "--v-inf", "1.9"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0
    assert "eta:" in result.stdout


def test_polars_default_stdout(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["polars"]) == 0


def test_sweep_without_csv() -> None:
    assert main(["sweep", "--rpms", "300", "500"]) == 0


def test_flight_without_csv() -> None:
    assert main(["flight", "--max-turns", "100", "--ceiling", "0.5"]) == 0


def test_csv_module_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "tiny.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [{"a": "1", "b": "2"}]
