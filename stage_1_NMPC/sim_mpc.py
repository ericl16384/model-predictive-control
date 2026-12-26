"""
Stage 1: Kinematic Bicycle NMPC (Cartesian) + Simulation Loop.
Run `visualize.py` to execute and animate, or run this file directly for a text summary.
"""

from dataclasses import dataclass
import time
import casadi as ca
import numpy as np


@dataclass
class SimConfig:
    # Vehicle parameters
    wheelbase: float = 2.5          # [m]
    max_steer: float = np.deg2rad(35.0)  # [rad]
    max_accel: float = 3.0          # [m/s^2]
    max_brake: float = -4.0         # [m/s^2]
    max_speed: float = 12.0         # [m/s]
    min_speed: float = 0.0          # [m/s]

    # MPC parameters
    dt: float = 0.1                 # [s] discretization step
    horizon: int = 20               # [steps] (2.0 s lookahead)
    sim_duration: float = 25.0      # [s]

    # Cost weights
    w_pos: float = 10.0
    w_psi: float = 8.0
    w_v: float = 2.0
    w_a: float = 0.1
    w_delta: float = 0.1
    w_da: float = 0.5               # acceleration smoothness
    w_ddelta: float = 15.0          # steering smoothness

    ref_speed: float = 6.0          # [m/s]

    # Reference path parameters (figure-8)
    fig8_a: float = 12.0            # [m] x-amplitude
    fig8_b: float = 6.0             # [m] y-amplitude

    # Reference path parameters (rectangle)
    rect_a: float = 20.0            # [m] x-width
    rect_b: float = 6.0             # [m] y-height


def build_rk4_integrator(wheelbase: float, dt: float) -> ca.Function:
    """Returns a CasADi RK4 integrator for the kinematic bicycle model."""
    x = ca.SX.sym("x", 4)  # [px, py, psi, v]
    u = ca.SX.sym("u", 2)  # [a, delta]

    def f(state, ctrl):
        psi, v = state[2], state[3]
        a, delta = ctrl[0], ctrl[1]
        return ca.vertcat(
            v * ca.cos(psi),
            v * ca.sin(psi),
            (v / wheelbase) * ca.tan(delta),
            a,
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
    """Nonlinear MPC tracker in Cartesian coordinates using CasADi + IPOPT."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.N = cfg.horizon
        self.rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

        self.opti = ca.Opti()
        self.X = self.opti.variable(4, self.N + 1)
        self.U = self.opti.variable(2, self.N)

        self.P_x0 = self.opti.parameter(4)
        self.P_ref = self.opti.parameter(4, self.N + 1)
        self.P_u_prev = self.opti.parameter(2)

        # Objective function
        cost = 0
        for k in range(self.N):
            ex = self.X[0, k] - self.P_ref[0, k]
            ey = self.X[1, k] - self.P_ref[1, k]
            e_psi = 1.0 - ca.cos(self.X[2, k] - self.P_ref[2, k])
            ev = self.X[3, k] - self.P_ref[3, k]

            cost += (
                cfg.w_pos * (ex**2 + ey**2)
                + cfg.w_psi * e_psi
                + cfg.w_v * (ev**2)
                + cfg.w_a * (self.U[0, k] ** 2)
                + cfg.w_delta * (self.U[1, k] ** 2)
            )

            u_prev = self.P_u_prev if k == 0 else self.U[:, k - 1]
            du = self.U[:, k] - u_prev
            cost += cfg.w_da * (du[0] ** 2) + cfg.w_ddelta * (du[1] ** 2)

        # Terminal state cost
        ex_N = self.X[0, self.N] - self.P_ref[0, self.N]
        ey_N = self.X[1, self.N] - self.P_ref[1, self.N]
        e_psi_N = 1.0 - ca.cos(self.X[2, self.N] - self.P_ref[2, self.N])
        ev_N = self.X[3, self.N] - self.P_ref[3, self.N]
        cost += 2.0 * (cfg.w_pos * (ex_N**2 + ey_N**2) + cfg.w_psi * e_psi_N + cfg.w_v * (ev_N**2))

        self.opti.minimize(cost)

        # Dynamics & initial condition constraints
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == self.rk4(self.X[:, k], self.U[:, k]))

        # State and control bounds
        self.opti.subject_to(self.opti.bounded(cfg.min_speed, self.X[3, :], cfg.max_speed))
        self.opti.subject_to(self.opti.bounded(cfg.max_brake, self.U[0, :], cfg.max_accel))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.U[1, :], cfg.max_steer))

        # Solver configuration (silent)
        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 100,
        }
        self.opti.solver("ipopt", opts)

        self._prev_X: np.ndarray | None = None
        self._prev_U: np.ndarray | None = None

    def solve(
        self, x0: np.ndarray, ref_horizon: np.ndarray, u_prev: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Solves the NMPC problem for one step.
        Returns:
            u_opt: optimal first control [a, delta]
            X_pred: predicted state trajectory of shape (4, N + 1)
            solve_ms: solver wall time in milliseconds
        """
        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_ref, ref_horizon)
        self.opti.set_value(self.P_u_prev, u_prev)

        # Warm-start with shifted previous solution
        if self._prev_X is not None and self._prev_U is not None:
            X_guess = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            U_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, U_guess)
        else:
            self.opti.set_initial(self.X, ref_horizon)
            self.opti.set_initial(self.U, np.zeros((2, self.N)))

        t0 = time.perf_counter()
        sol = self.opti.solve()
        solve_ms = (time.perf_counter() - t0) * 1000.0

        X_pred = np.array(sol.value(self.X))
        U_opt = np.array(sol.value(self.U))

        self._prev_X = X_pred
        self._prev_U = U_opt
        return U_opt[:, 0], X_pred, solve_ms


def extract_horizon_reference(
    ref_path: np.ndarray, ds: float, current_pos: np.ndarray, last_idx: int, cfg: SimConfig
) -> tuple[np.ndarray, int]:
    """
    Finds the closest point in a local forward window (prevents jumping branches
    at the figure-8 intersection) and returns the N+1 horizon reference points.
    """
    n_pts = len(ref_path)
    window = 40
    candidate_indices = (last_idx + np.arange(-5, window)) % n_pts
    diffs = ref_path[candidate_indices, :2] - current_pos
    best_local = int(np.argmin(np.sum(diffs**2, axis=1)))
    closest_idx = int(candidate_indices[best_local])

    step_indices = max(1, int(round((cfg.ref_speed * cfg.dt) / ds)))
    horizon_indices = (closest_idx + np.arange(cfg.horizon + 1) * step_indices) % n_pts
    return ref_path[horizon_indices].T, closest_idx


def run_simulation(cfg: SimConfig | None = None) -> dict:
    """Runs the closed-loop Stage 1 simulation and returns logged telemetry."""
    if cfg is None:
        cfg = SimConfig()

    ref_path, ds = generate_rectangle(cfg)
    mpc = KinematicMPC(cfg)
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    # Start slightly off the path with zero speed to test recovery
    state = np.array([ref_path[0, 0], ref_path[0, 1] - 1.2, ref_path[0, 2], 0.5])
    u_prev = np.zeros(2)
    last_idx = 0

    n_steps = int(cfg.sim_duration / cfg.dt)
    states = np.zeros((n_steps + 1, 4))
    controls = np.zeros((n_steps, 2))
    predictions = np.zeros((n_steps, 4, cfg.horizon + 1))
    cte = np.zeros(n_steps)
    solve_times = np.zeros(n_steps)

    states[0] = state

    for k in range(n_steps):
        ref_horizon, last_idx = extract_horizon_reference(
            ref_path, ds, state[:2], last_idx, cfg
        )
        cte[k] = float(np.hypot(state[0] - ref_path[last_idx, 0], state[1] - ref_path[last_idx, 1]))

        u_opt, X_pred, solve_ms = mpc.solve(state, ref_horizon, u_prev)

        # Advance true vehicle state
        state = np.array(plant_rk4(state, u_opt)).flatten()
        u_prev = u_opt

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
        "cte": cte,
        "solve_times_ms": solve_times,
    }


if __name__ == "__main__":
    results = run_simulation()
    print(f"Simulation complete ({len(results['time'])} steps).")
    print(f"Mean CTE:        {np.mean(results['cte']):.3f} m")
    print(f"Max CTE:         {np.max(results['cte']):.3f} m")
    print(f"Mean solve time: {np.mean(results['solve_times_ms']):.2f} ms")