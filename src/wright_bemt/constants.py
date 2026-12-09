"""Named physical constants and documented calibration values for ``wright_bemt``.

All quantities use SI units unless the name explicitly says otherwise, for
example ``*_g`` (grams-force), ``*_mNm`` (millinewton-metres), or ``*_deg``.
The aerodynamic polars and the motor/flight model are low-Reynolds-number
engineering approximations, not experimentally validated flight models.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Atmosphere and gravity
# ---------------------------------------------------------------------------
RHO_KG_M3 = 1.20
NU_M2_S = 1.51e-5
GRAVITY_M_S2 = 9.80665

# ---------------------------------------------------------------------------
# Propeller geometry
# ---------------------------------------------------------------------------
DIAMETER_M = 0.24
RADIUS_M = DIAMETER_M / 2.0
HUB_RADIUS_M = 0.012
BLADE_COUNT = 2
CHORD_MAX_M = 0.032
STOCK_PITCH_RATIO = 1.40
N_STATIONS = 35
DEFAULT_PITCH_KNOT_XI: tuple[float, ...] = (0.1, 0.4, 0.7, 1.0)
DEFAULT_PITCH_KNOT_PD: tuple[float, ...] = (STOCK_PITCH_RATIO,) * 4
PITCH_KNOT_SPAN_MIN = 1.0e-9
PITCH_RATIO_MIN = 1.0e-9

# ---------------------------------------------------------------------------
# Numerical settings
# ---------------------------------------------------------------------------
PHI_BRACKET_MIN_RAD = 0.015
PHI_BRACKET_MAX_RAD = math.pi / 2.0 - 0.015
PHI_BRACKET_POINTS = 80
PHI_BRENTQ_XTOL = 1.0e-7
PRANDTL_F_MIN = 1.0e-3
PRANDTL_F_MAX = 1.0
STATIC_INFLOW_FLOOR_M_S = 0.05
DEGREES_PER_RADIAN = 180.0 / math.pi

# ---------------------------------------------------------------------------
# Reference operating points
# ---------------------------------------------------------------------------
STATIC_RPM = 420.0
CRUISE_RPM = 420.0
CRUISE_AIRSPEED_M_S = 1.9
STATIC_AIRSPEED_M_S = 0.0

# ---------------------------------------------------------------------------
# Reynolds-number grid and analytical polar calibration
# ---------------------------------------------------------------------------
REYNOLDS_GRID: tuple[float, ...] = (3000.0, 5000.0, 10000.0, 20000.0, 35000.0)
POLAR_ALPHA_MIN_DEG = -12.0
POLAR_ALPHA_MAX_DEG = 12.0
POLAR_ALPHA_STEP_DEG = 1.0
POLAR_ALPHA_ZERO_RAD = -2.0 * 0.05
POLAR_LIFT_SLOPE_BASE = 0.80
POLAR_LIFT_SLOPE_RE = 0.10
POLAR_CD0_BASE = 0.060
POLAR_CD0_RE = 0.035
POLAR_CDI_BASE = 0.045
POLAR_CDI_RE = 0.015
VITERNA_CD_MAX_BASE = 1.11
VITERNA_CD_MAX_AR = 0.018
VITERNA_LIFT_SCALE = 1.25
VITERNA_LIFT_RAMP_START_DEG = 12.0
VITERNA_LIFT_RAMP_END_DEG = 15.0
POLAR_SATURATION_LIMIT_DEG = 90.0

# ---------------------------------------------------------------------------
# Airfoil and XFOIL settings
# ---------------------------------------------------------------------------
AIRFOIL_CAMBER_FRACTION = 0.05
AIRFOIL_THICKNESS_FRACTION = 0.01
AIRFOIL_POINTS = 61
XFOIL_NCRIT = 6.0
XFOIL_TIMEOUT_S = 120.0
XFOIL_ALPHA_MIN_DEG = -12.0
XFOIL_ALPHA_MAX_DEG = 12.0
XFOIL_ALPHA_STEP_DEG = 1.0

# ---------------------------------------------------------------------------
# Rubber motor defaults
# ---------------------------------------------------------------------------
MOTOR_N_MAX = 1400.0
MOTOR_Q_PEAK_NM = 2.8e-3
MOTOR_Q_PLATEAU_NM = 1.2e-3
MOTOR_TAU_LOW = 0.15
MOTOR_TAU_HIGH = 0.85
MOTOR_LOW_EXPONENT = 0.65
MOTOR_PLATEAU_RISE = 1.10
MOTOR_BURST_EXPONENT = 1.8

# ---------------------------------------------------------------------------
# Flight defaults
# ---------------------------------------------------------------------------
FLIGHT_MASS_KG = 0.008
FLIGHT_AIRSPEED_M_S = 1.9
GLIDE_SINK_M_S = 0.25
FLIGHT_CEILING_M = 8.0
FLIGHT_DT_S = 0.25
FLIGHT_MAX_TIME_S = 600.0
FLIGHT_STOP_RPM = 20.0
FLIGHT_STOP_TURNS = 1.0e-9
FLIGHT_RPM_MIN = 30.0
FLIGHT_RPM_MAX = 6000.0
EQUILIBRIUM_SCAN_POINTS = 12
EQUILIBRIUM_BRACKET_MAX_EXPANSIONS = 8
EQUILIBRIUM_BRACKET_FACTOR = 1.35
FLIGHT_WARM_START_RPM = 300.0

# ---------------------------------------------------------------------------
# Optimizer defaults
# ---------------------------------------------------------------------------
OPT_PITCH_MIN = 0.85
OPT_PITCH_MAX = 2.20
OPT_STATIC_RPM = 420.0
OPT_MIN_STATIC_THRUST_G = 4.5
OPT_MAX_STATIC_TORQUE_MNM = 2.8
OPT_MAXITER = 40
OPT_FTOL = 1.0e-7
OPT_CONSTRAINT_TOL = 1.0e-6
OPT_INVALID_PENALTY = 1.0e6
OPT_REFERENCE_OBJECTIVE = "cruise_eta"
OPT_CACHE_DECIMALS = 12

# ---------------------------------------------------------------------------
# Unit conversions
# ---------------------------------------------------------------------------
NEWTONS_TO_GRAMS_FORCE = 1000.0 / GRAVITY_M_S2
MILLINEWTON_METERS_PER_NEWTON_METER = 1000.0
