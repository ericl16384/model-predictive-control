"""
Configuration parameters for Stage 3 Cartesian MPCC simulation.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class SimConfig:
    # Vehicle & physics parameters (kept identical to Stage 2)
    wheelbase: float = 2.5                     # [m]
    max_steer: float = np.deg2rad(35.0)        # [rad]
    max_steer_rate: float = np.deg2rad(500.0)  # [rad/s]
    max_accel: float = 4.5                     # [m/s^2] low-speed torque limit
    max_brake: float = -6.0                    # [m/s^2]
    power_to_mass: float = 22.0                # [W/kg] = P_max / m (caps high-speed accel)
    mu: float = 0.80                           # [-] tire-road friction coefficient
    g: float = 9.81                            # [m/s^2]
    max_speed: float = 15.0                    # [m/s]
    min_speed: float = 0.0                     # [m/s]

    # MPC parameters
    dt: float = 0.1                            # [s]
    horizon: int = 25                          # [steps] (2.5 s lookahead)
    sim_duration: float = 25.0                 # [s]

    # Reference path & corridor parameters
    fig8_a: float = 12.0                       # [m]
    fig8_b: float = 6.0                        # [m]
    rect_a: float = 40.0                       # [m]
    rect_b: float = 10.0                       # [m]
    rect_corner_radius: float = 4.0            # [m] (>= R_min = L / tan(max_steer) ~ 3.57 m)
    corridor_half_width: float = 2.5           # [m] real wall half-width (drawn in visualize.py)
    car_half_width: float = 0.8                # [m] physical vehicle half-width (matches visualize.py width=1.6)
    wall_hard_pad: float = 0.15                # [m] mandatory hard clearance beyond vehicle body
    # TODO: Calibrate placeholders once sensor noise & actuation latency are modeled in sim
    wall_margin_base: float = 0.15             # [m] placeholder static localization noise (d_0)
    wall_margin_tau: float = 0.08              # [s] placeholder lateral reaction/slip time (tau_lat)

    # MPCC cost weights
    w_c: float = 0.05                          # contouring error weight; tiny tie-breaker (wall-driven line)
    w_l: float = 50.0                          # lag error weight (keep >> w_c to lock theta)
    w_prog: float = 10.0                       # progress reward weight (-w_prog * v_theta)
    w_wall: float = 40.0                       # normalized speed-dependent cubic wall cushion weight
    w_psi: float = 0.0                         # small heading alignment weight (can zero later)
    w_a: float = 0.05                          # longitudinal acceleration weight
    w_delta_dot: float = 2.0                   # steering rate weight
    w_da: float = 0.3                          # longitudinal accel smoothness
    w_dv_theta: float = 0.01                   # virtual progress speed smoothness
    w_slack_lin: float = 500.0                 # heavy penalty on friction-circle violation
    w_slack_quad: float = 2000.0

    @property
    def effective_corridor_half_width(self) -> float:
        return self.corridor_half_width - self.car_half_width - self.wall_hard_pad