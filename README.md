# wright-bemt

`wright-bemt` is a typed Python package for blade-element momentum theory (BEMT) analysis, rubber-motor flight simulation, and pitch-flare optimization of the Wright Stuff / Ikara-style two-blade propeller.

The package uses SI units internally and in every public result unless a field name says otherwise (`thrust_g`, `torque_mNm`, `alpha_deg`). It is an engineering model, not an experimentally validated or flight-certified tool.

## Model summary

- **Geometry**: 35 cosine-spaced stations from the hub radius to the tip, an elliptical planform with `c(xi) = c_max*sqrt(max(0, 1-(2*xi-1)^2))`, and a natural cubic-spline pitch-ratio distribution through four radial knots.
- **Polars**: deterministic analytical low-Reynolds-number polars over `-12..12 deg` and `Re = 3000..35000`, extended with Viterna-Corrigan equations through `+/-90 deg`. Optional XFOIL runs are attempted only when a healthy executable is available.
- **BEMT**: singularity-free residual solve for the inflow angle at each interior station, Prandtl tip and hub losses, implicit Reynolds coupling, and Simpson integration of radial thrust and torque densities.
- **Motor**: a value-continuous, strictly increasing torque curve in remaining turns with a low-torque let-down, a linear plateau, and a launch burst.
- **Flight**: deterministic one-dimensional energy/phase model with climb, cruise, powered let-down, and unpowered glide.
- **Optimizer**: bounded SLSQP over four independent pitch ratios with static thrust and torque constraints.

### Assumptions and calibration

- Air density is `1.20 kg/m^3` and kinematic viscosity is `1.51e-5 m^2/s`.
- The stock propeller has diameter `0.24 m`, hub radius `0.012 m`, two blades, maximum chord `0.032 m`, and stock pitch ratio `1.40`.
- Motor defaults are `N_max = 1400` turns, `Q_peak = 2.8 mN m`, and `Q_plateau = 1.2 mN m`.
- Flight defaults are mass `0.008 kg`, powered axial airspeed `1.9 m/s`, glide sink rate `0.25 m/s`, ceiling `8.0 m`, and fixed integration step `0.25 s`.
- The analytical polars are engineering approximations. A documented deep-stall lift calibration is ramped from unity at the 12-degree anchor to a scale of `1.25` by 15 degrees. This preserves anchor continuity and reproduces the specified static-thrust operating point; it is not an experimentally validated correction.
- XFOIL output varies between versions and machines, so failure at any Reynolds number discards all XFOIL data and selects the analytical fallback.

All public calibration values live in `src/wright_bemt/constants.py`.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer.

```powershell
uv venv .venv
uv pip install -e ".[dev]"
```

Run commands through the isolated environment:

```powershell
uv run wright-bemt --version
```

## Commands

### Solve one operating point

```powershell
uv run wright-bemt solve --rpm 420 --v-inf 1.9 --pd-root 1.35 --pd-tip 1.50 --json-out solve.json
```

Prints advance ratio, thrust and power coefficients, efficiency, thrust, torque, and power. The optional JSON file contains all scalar fields plus the full radial records.

### Sweep RPM

```powershell
uv run wright-bemt sweep --rpms 250 400 600 --v-inf 1.9 --csv-out sweep.csv
```

Writes one row per operating point. Nested radial data are excluded from the CSV.

### Simulate the flight

```powershell
uv run wright-bemt flight --max-turns 1400 --ceiling 8.0 --csv-out flight.csv
```

Writes ordered telemetry and prints the typed summary, including phase durations, maximum altitude, final turns, and the mean cruise efficiency.

### Optimize the pitch flare

```powershell
uv run wright-bemt optimize --objective cruise_eta --min-static-thrust-g 4.5 --max-static-torque-mNm 2.8 --plot-out dashboard.png
```

Supports `cruise_eta` and `flight_time` objectives. Both baseline and optimized results are evaluated at the reference cruise point of `420 RPM` and `1.9 m/s`; static constraints are evaluated at `420 RPM` and zero airspeed. The optional dashboard is a headless 2x2 PNG.

### Generate the polar table

```powershell
uv run wright-bemt polars --csv-out polars.csv
```

Uses XFOIL only with a healthy executable at every Reynolds number; otherwise it emits one warning and writes the analytical fallback table. The tidy CSV columns are `re`, `alpha_deg`, `cl`, and `cd`.

## Library use

```python
from wright_bemt import (
    BEMTPropellerSolver,
    FlightSimulator,
    IkaraGeometry,
    LowRePolarModel,
    PitchFlareOptimizer,
    RubberMotorModel,
)

geometry = IkaraGeometry.stock()
polar_model = LowRePolarModel.analytical(geometry.aspect_ratio)
solver = BEMTPropellerSolver(geometry, polar_model)

static = solver.solve(420.0, 0.0)
cruise = solver.solve(420.0, 1.9)
flight = FlightSimulator(solver, RubberMotorModel()).simulate()
optimization = PitchFlareOptimizer(polar_model=polar_model).optimize()

print(static.thrust_n, cruise.efficiency, flight.summary.total_time_s)
print(optimization.success, optimization.optimized_pitch_knots)
```

## Validation

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
uv run pytest --cov=wright_bemt --cov-report=term-missing --cov-fail-under=80
uv run wright-bemt optimize --plot-out dashboard.png
uv run wright-bemt flight
```

The test suite is deterministic and does not require XFOIL. It covers geometry, polars and fallback behavior, BEMT invariants, motor and flight phase logic, optimizer constraints, visualization, and all five CLI subcommands.

## Limitations

- The polars, losses, and motor/flight calibration are low-Reynolds-number engineering approximations.
- Flight is a one-dimensional energy/phase model, not full aircraft dynamics; it does not model attitude, stability, or lateral motion.
- XFOIL is optional and its output can vary. Fallback results are deterministic but less detailed.
- The optimizer can be sensitive to noisy objectives; `flight_time` is slower than `cruise_eta` because each candidate runs a flight simulation.
- The model is intended for design exploration and educational use, not certification or safety-critical decisions.
