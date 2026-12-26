"""
Stage 4 shared configuration and lightweight dataclasses.
Kept separate from mpc.py so world.py, planner.py, sim.py, and visualize.py
can share vehicle geometry and data structures without circular imports.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class SimConfig:
    # Unified vehicle & physics parameters
    wheelbase: float = 2.5                     # [m]
    car_length: float = 3.2                    # [m]
    car_width: float = 1.6                     # [m]
    rear_overhang: float = 0.4                 # [m] rear bumper behind rear axle
    max_steer: float = np.deg2rad(35.0)        # [rad]
    max_steer_rate: float = np.deg2rad(500.0)  # [rad/s]
    max_accel: float = 4.5                     # [m/s^2] low-speed torque limit
    max_brake: float = -6.0                    # [m/s^2]
    power_to_mass: float = 22.0                # [W/kg] = P_max / m
    mu: float = 0.80                           # [-] tire-road friction coefficient
    g: float = 9.81                            # [m/s^2]
    max_speed: float = 15.0                    # [m/s]
    min_speed: float = 0.0                     # [m/s]
    max_reverse_speed: float = 4.0             # [m/s]

    # MPC & simulation timing
    dt: float = 0.1                            # [s] 10 Hz control loop
    horizon: int = 25                          # [steps] 2.5 s lookahead
    sim_duration: float = 25.0                 # [s]

    # Stage 4 parameterized B-spline & SFC parameters
    spline_num_ctrl: int = 25                  # M control points (M - 3 cubic segments)
    spline_ds: float = 2.0                     # [m] nominal arc-length spacing per control point
    sfc_max_faces: int = 4                     # K_max half-spaces per knot (4 = box, 6-8 = polygon)

    # Anti-ICS longitudinal safety & failsafe parameters
    t_delay: float = 0.2                       # [s] fallback / actuation latency margin
    brake_safe_factor: float = 0.7             # [-] fraction of |max_brake| reserved for safe stop
    max_shifted_fallback_steps: int = 2        # steps to reuse shifted plan before emergency brake

    # Custom test track & corridor parameters (used until world.py/planner.py are wired in)
    fig8_a: float = 12.0                       # [m]
    fig8_b: float = 6.0                        # [m]
    rect_a: float = 40.0                       # [m]
    rect_b: float = 10.0                       # [m]
    rect_corner_radius: float = 4.0            # [m]
    corridor_half_width: float = 2.5           # [m] real wall half-width
    wall_hard_pad: float = 0.15                # [m] mandatory hard clearance beyond vehicle body
    # TODO: Calibrate placeholders once sensor noise & actuation latency are modeled in sim
    wall_margin_base: float = 0.15             # [m] placeholder static localization noise (d_0)
    wall_margin_tau: float = 0.08              # [s] placeholder lateral reaction/slip time (tau_lat)

    # World / LiDAR / Occupancy grid parameters (shared with future world.py & planner.py)
    grid_resolution: float = 0.25              # [m/cell]
    lidar_range: float = 25.0                  # [m]
    lidar_num_rays: int = 360                  # [-] 1-degree angular resolution
    replan_hz: float = 2.0                     # [Hz] periodic replanning cadence

    # MPCC cost weights
    w_c: float = 0.05                          # contouring error weight
    w_l: float = 50.0                          # lag error weight (keep >> w_c to lock theta)
    w_prog: float = 10.0                       # progress reward weight (-w_prog * v_theta)
    w_wall: float = 40.0                       # normalized speed-dependent cubic wall cushion weight
    w_psi: float = 0.0                         # heading alignment weight
    w_a: float = 0.05                          # longitudinal acceleration weight
    w_delta_dot: float = 2.0                   # steering rate weight
    w_da: float = 0.3                          # longitudinal accel smoothness
    w_dv_theta: float = 0.01                   # virtual progress speed smoothness
    w_slack_lin: float = 500.0                 # heavy penalty on friction-circle violation
    w_slack_quad: float = 2000.0

    @property
    def car_half_width(self) -> float:
        return 0.5 * self.car_width

    @property
    def effective_corridor_half_width(self) -> float:
        return self.corridor_half_width - self.car_half_width - self.wall_hard_pad

    @property
    def a_brake_safe(self) -> float:
        return self.brake_safe_factor * abs(self.max_brake)


@dataclass
class SplineSegment:
    """Uniform cubic B-spline segment passed to the zero-rebuild MPCC solver."""
    ctrl_pts: np.ndarray        # shape (2, M) [x; y]
    ds: float                   # [m] arc-length per parameter unit
    length: float               # [m] total valid arc length = (M - 3) * ds
    theta_frontier: float       # [m] known-free arc length along this segment (Anti-ICS)
    gear: int = 1               # +1 forward, -1 reverse


@dataclass
class Corridor:
    """
    Per-knot Safe Flight Corridor half-spaces: A[k] @ p_k <= b[k] for k = 1..N.
    Unused faces are padded with A = [0, 0], b = 100.0 so they never trigger the wall cushion.
    """
    A: np.ndarray               # shape (N, K_max, 2)
    b: np.ndarray               # shape (N, K_max)


@dataclass
class ControlResult:
    """Structured output returned by KinematicMPCC.solve()."""
    u: np.ndarray               # [a, delta_dot]
    v_theta: float
    X_pred: np.ndarray          # shape (5, N + 1)
    Theta_pred: np.ndarray      # shape (N + 1,)
    solve_ms: float
    status: str = "ok"          # "ok" | "shifted_fallback" | "emergency_brake"


@dataclass
class LidarScan:
    """360-degree 2D LiDAR scan returned by world.py."""
    angles: np.ndarray          # shape (R,) world-frame or ego-frame ray angles [rad]
    ranges: np.ndarray          # shape (R,) measured range [m]
    hits: np.ndarray            # shape (R,) bool: True if obstacle hit, False if max range
    endpoints: np.ndarray       # shape (R, 2) world-frame (x, y) ray endpoints


@dataclass
class OccupancyGrid:
    """Three-state 2D occupancy grid: -1 = UNKNOWN, 0 = FREE, 1 = OCCUPIED."""
    data: np.ndarray            # shape (H, W), int8
    resolution: float           # [m/cell]
    origin_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))  # world (x, y) of cell (0, 0)