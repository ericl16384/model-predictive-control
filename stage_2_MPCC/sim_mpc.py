"""
Stage 2: Kinematic Bicycle NMPC with:
  - Steering angle (delta) promoted to a state; steering rate (delta_dot) as control
  - Kamm's circle (friction circle) constraint with feasibility slack
  - Velocity-dependent motor power curve
"""

from dataclasses import dataclass
import time
import casadi as ca
import numpy as np


@dataclass
class SimConfig:
    # Vehicle & physics parameters
    wheelbase: float = 2.5                 # [m]
    max_steer: float = np.deg2rad(35.0)    # [rad]
    max_steer_rate: float = np.deg2rad(500.0)  # [rad/s]     # I set this really high because it makes it easier for me to look at
    max_accel: float = 4.5                 # [m/s^2] low-speed torque limit
    max_brake: float = -6.0                # [m/s^2]
    power_to_mass: float = 22.0            # [W/kg] = P_max / m (caps high-speed accel)
    mu: float = 0.80                       # [-] tire-road friction coefficient
    g: float = 9.81                        # [m/s^2]
    max_speed: float = 15.0                # [m/s]
    min_speed: float = 0.0                 # [m/s]

    # MPC parameters
    dt: float = 0.1                        # [s]
    horizon: int = 25                      # [steps] (2.5 s lookahead to brake for turns)
    sim_duration: float = 25.0             # [s]

    ref_speed: float = 9.5                 # [m/s] target speed (intentionally above corner limit)

    # Reference path parameters (figure-8)
    fig8_a: float = 12.0                   # [m]
    fig8_b: float = 6.0                    # [m]

    # Reference path parameters (rectangle)
    rect_a: float = 40.0                   # [m]
    rect_b: float = 10.0                    # [m]

    # Cost weights
    w_pos: float = 15.0
    w_psi: float = 8.0
    w_v: float = 2.5
    w_a: float = 0.05
    w_delta_dot: float = 2.0
    w_da: float = 0.3
    w_slack_lin: float = 500.0             # heavy penalty on friction-circle violation
    w_slack_quad: float = 2000.0


def build_rk4_integrator(wheelbase: float, dt: float) -> ca.Function:
    """RK4 integrator for 5-state kinematic bicycle: x=[px, py, psi, v, delta], u=[a, delta_dot]."""
    x = ca.SX.sym("x", 5)
    u = ca.SX.sym("u", 2)

    def f(state, ctrl):
        psi, v, delta = state[2], state[3], state[4]
        a, delta_dot = ctrl[0], ctrl[1]
        return ca.vertcat(
            v * ca.cos(psi),
            v * ca.sin(psi),
            (v / wheelbase) * ca.tan(delta),
            a,
            delta_dot,
        )

    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    x_next = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("rk4_step", [x, u], [x_next])


def generate_figure8(cfg: SimConfig, n_points: int = 800) -> tuple[np.ndarray, float]:
    """
    Generates an arc-length-uniform figure-8 reference path.
    Returns:
        ref_path: array of shape (n_points, 4) with columns [x, y, psi, v_ref]
        ds: uniform arc-length spacing [m]
    """
    # Dense initial sampling to compute accurate arc length
    t_dense = np.linspace(0.0, 2.0 * np.pi, 5000, endpoint=False)
    x_dense = cfg.fig8_a * np.sin(t_dense)
    y_dense = cfg.fig8_b * np.sin(2.0 * t_dense)

    dx = np.diff(np.append(x_dense, x_dense[0]))
    dy = np.diff(np.append(y_dense, y_dense[0]))
    s_cum = np.concatenate(([0.0], np.cumsum(np.hypot(dx, dy))))
    total_len = s_cum[-1]

    # Resample uniformly by arc length
    s_uniform = np.linspace(0.0, total_len, n_points, endpoint=False)
    ds = total_len / n_points

    x_u = np.interp(s_uniform, s_cum, np.append(x_dense, x_dense[0]))
    y_u = np.interp(s_uniform, s_cum, np.append(y_dense, y_dense[0]))

    # Compute tangent heading via central differences (periodic)
    dx_u = np.roll(x_u, -1) - np.roll(x_u, 1)
    dy_u = np.roll(y_u, -1) - np.roll(y_u, 1)
    psi_u = np.arctan2(dy_u, dx_u)
    v_u = np.full(n_points, cfg.ref_speed)

    ref_path = np.column_stack([x_u, y_u, psi_u, v_u])
    return ref_path, ds

def generate_rectangle(cfg: SimConfig, n_points: int = 800) -> tuple[np.ndarray, float]:
    """
    Generates an arc-length-uniform rectangular reference path centered at the origin.
    Returns:
        ref_path: array of shape (n_points, 4) with columns [x, y, psi, v_ref]
        ds: uniform arc-length spacing [m]
    """
    a, b = cfg.rect_a, cfg.rect_b

    # Define the 4 corners (counter-clockwise, centered at origin)
    x_corners = np.array([-a / 2.0,  a / 2.0,  a / 2.0, -a / 2.0])
    y_corners = np.array([-b / 2.0, -b / 2.0,  b / 2.0,  b / 2.0])

    dx = np.diff(np.append(x_corners, x_corners[0]))
    dy = np.diff(np.append(y_corners, y_corners[0]))
    s_cum = np.concatenate(([0.0], np.cumsum(np.hypot(dx, dy))))
    total_len = s_cum[-1]

    # Resample uniformly by arc length
    s_uniform = np.linspace(0.0, total_len, n_points, endpoint=False)
    ds = total_len / n_points

    x_u = np.interp(s_uniform, s_cum, np.append(x_corners, x_corners[0]))
    y_u = np.interp(s_uniform, s_cum, np.append(y_corners, y_corners[0]))

    # Compute tangent heading via central differences (periodic)
    dx_u = np.roll(x_u, -1) - np.roll(x_u, 1)
    dy_u = np.roll(y_u, -1) - np.roll(y_u, 1)
    psi_u = np.arctan2(dy_u, dx_u)
    v_u = np.full(n_points, cfg.ref_speed)

    ref_path = np.column_stack([x_u, y_u, psi_u, v_u])
    return ref_path, ds


class KinematicMPC:
    """Stage 2 Cartesian NMPC with steering rate limits, Kamm's circle, and power curve."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.N = cfg.horizon
        self.rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

        self.opti = ca.Opti()
        self.X = self.opti.variable(5, self.N + 1)   # [px, py, psi, v, delta]
        self.U = self.opti.variable(2, self.N)       # [a, delta_dot]
        self.S = self.opti.variable(self.N + 1)      # friction-circle slack (>= 0)

        self.P_x0 = self.opti.parameter(5)
        self.P_ref = self.opti.parameter(4, self.N + 1)
        self.P_a_prev = self.opti.parameter(1)

        a_fric_sq = (cfg.mu * cfg.g) ** 2

        cost = 0
        for k in range(self.N):
            ex = self.X[0, k] - self.P_ref[0, k]
            ey = self.X[1, k] - self.P_ref[1, k]
            e_psi = 1.0 - ca.cos(self.X[2, k] - self.P_ref[2, k])
            ev = self.X[3, k] - self.P_ref[3, k]

            a_k = self.U[0, k]
            delta_dot_k = self.U[1, k]
            a_prev = self.P_a_prev if k == 0 else self.U[0, k - 1]

            cost += (
                cfg.w_pos * (ex**2 + ey**2)
                + cfg.w_psi * e_psi
                + cfg.w_v * (ev**2)
                + cfg.w_a * (a_k**2)
                + cfg.w_delta_dot * (delta_dot_k**2)
                + cfg.w_da * ((a_k - a_prev) ** 2)
                + cfg.w_slack_lin * self.S[k]
                + cfg.w_slack_quad * (self.S[k] ** 2)
            )

            # Kamm's circle: a_long^2 + a_lat^2 <= (mu * g)^2 + slack
            a_lat_k = (self.X[3, k] ** 2) * ca.tan(self.X[4, k]) / cfg.wheelbase
            self.opti.subject_to(a_k**2 + a_lat_k**2 <= a_fric_sq + self.S[k])

            # Motor power curve: a * (v + eps) <= P_max / m (smooth, active only for a > 0)
            self.opti.subject_to(a_k * (self.X[3, k] + 0.1) <= cfg.power_to_mass)

        # Terminal cost & terminal lateral friction limit
        ex_N = self.X[0, self.N] - self.P_ref[0, self.N]
        ey_N = self.X[1, self.N] - self.P_ref[1, self.N]
        e_psi_N = 1.0 - ca.cos(self.X[2, self.N] - self.P_ref[2, self.N])
        ev_N = self.X[3, self.N] - self.P_ref[3, self.N]
        cost += (
            2.0 * (cfg.w_pos * (ex_N**2 + ey_N**2) + cfg.w_psi * e_psi_N + cfg.w_v * (ev_N**2))
            + cfg.w_slack_lin * self.S[self.N]
            + cfg.w_slack_quad * (self.S[self.N] ** 2)
        )
        a_lat_N = (self.X[3, self.N] ** 2) * ca.tan(self.X[4, self.N]) / cfg.wheelbase
        self.opti.subject_to(a_lat_N**2 <= a_fric_sq + self.S[self.N])

        self.opti.minimize(cost)

        # Dynamics & initial state
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == self.rk4(self.X[:, k], self.U[:, k]))

        # Box constraints on states, controls, and slack
        self.opti.subject_to(self.opti.bounded(cfg.min_speed, self.X[3, :], cfg.max_speed))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.X[4, :], cfg.max_steer))
        self.opti.subject_to(self.opti.bounded(cfg.max_brake, self.U[0, :], cfg.max_accel))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer_rate, self.U[1, :], cfg.max_steer_rate))
        self.opti.subject_to(self.S >= 0.0)

        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 150,
            "ipopt.acceptable_tol": 1e-4,
        }
        self.opti.solver("ipopt", opts)

        self._prev_X: np.ndarray | None = None
        self._prev_U: np.ndarray | None = None

    def solve(
        self, x0: np.ndarray, ref_horizon: np.ndarray, a_prev: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_ref, ref_horizon)
        self.opti.set_value(self.P_a_prev, a_prev)

        if self._prev_X is not None and self._prev_U is not None:
            X_guess = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            U_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, U_guess)
        else:
            X_init = np.vstack([ref_horizon, np.zeros((1, self.N + 1))])
            self.opti.set_initial(self.X, X_init)
            self.opti.set_initial(self.U, np.zeros((2, self.N)))
        self.opti.set_initial(self.S, np.zeros(self.N + 1))

        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            X_pred = np.array(sol.value(self.X))
            U_opt = np.array(sol.value(self.U))
        except RuntimeError:
            # Fallback to best iterate if IPOPT hits max_iter
            X_pred = np.array(self.opti.debug.value(self.X))
            U_opt = np.array(self.opti.debug.value(self.U))
        solve_ms = (time.perf_counter() - t0) * 1000.0

        self._prev_X = X_pred
        self._prev_U = U_opt
        return U_opt[:, 0], X_pred, solve_ms


def extract_horizon_reference(
    ref_path: np.ndarray,
    ds: float,
    current_pos: np.ndarray,
    current_speed: float,
    last_idx: int,
    cfg: SimConfig,
) -> tuple[np.ndarray, int]:
    """
    Finds the closest point in a local forward window and spaces horizon targets
    using current speed (clamped) so the reference doesn't outrun the car in corners.
    """
    n_pts = len(ref_path)
    candidate_indices = (last_idx + np.arange(-5, 45)) % n_pts
    diffs = ref_path[candidate_indices, :2] - current_pos
    closest_idx = int(candidate_indices[int(np.argmin(np.sum(diffs**2, axis=1)))])

    pace_speed = float(np.clip(current_speed, 3.0, cfg.ref_speed))
    step_indices = max(1, int(round((pace_speed * cfg.dt) / ds)))
    horizon_indices = (closest_idx + np.arange(cfg.horizon + 1) * step_indices) % n_pts
    return ref_path[horizon_indices].T, closest_idx


def run_simulation(cfg: SimConfig | None = None) -> dict:
    if cfg is None:
        cfg = SimConfig()

    ref_path, ds = generate_rectangle(cfg)
    mpc = KinematicMPC(cfg)
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    # Initial 5-state: [x, y, psi, v, delta]
    state = np.array([ref_path[0, 0], ref_path[0, 1] - 0.8, ref_path[0, 2], 1.0, 0.0])
    a_prev = 0.0
    last_idx = 0

    n_steps = int(cfg.sim_duration / cfg.dt)
    states = np.zeros((n_steps + 1, 5))
    controls = np.zeros((n_steps, 2))          # [a, delta_dot]
    predictions = np.zeros((n_steps, 5, cfg.horizon + 1))
    a_lat_log = np.zeros(n_steps)
    cte = np.zeros(n_steps)
    solve_times = np.zeros(n_steps)

    states[0] = state

    for k in range(n_steps):
        ref_horizon, last_idx = extract_horizon_reference(
            ref_path, ds, state[:2], state[3], last_idx, cfg
        )
        cte[k] = float(np.hypot(state[0] - ref_path[last_idx, 0], state[1] - ref_path[last_idx, 1]))
        a_lat_log[k] = (state[3] ** 2) * np.tan(state[4]) / cfg.wheelbase

        u_opt, X_pred, solve_ms = mpc.solve(state, ref_horizon, a_prev)

        state = np.array(plant_rk4(state, u_opt)).flatten()
        a_prev = float(u_opt[0])

        states[k + 1] = state
        controls[k] = u_opt
        predictions[k] = X_pred
        solve_times[k] = solve_ms

    return {
        "cfg": cfg,
        "time": np.arange(n_steps) * cfg.dt,
        "ref_path": ref_path,
        "states": states,
        "controls": controls,
        "predictions": predictions,
        "a_lat": a_lat_log,
        "cte": cte,
        "solve_times_ms": solve_times,
    }


if __name__ == "__main__":
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    print(f"Stage 2 complete ({len(results['time'])} steps).")
    print(f"Mean CTE:         {np.mean(results['cte']):.3f} m")
    print(f"Max speed:        {np.max(results['states'][:, 3]):.2f} m/s")
    print(f"Peak |a_total|:   {np.max(a_tot):.2f} / {cfg.mu * cfg.g:.2f} m/s^2 (mu*g)")
    print(f"Mean solve time:  {np.mean(results['solve_times_ms']):.2f} ms")