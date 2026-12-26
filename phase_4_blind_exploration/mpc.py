"""
Stage 4: Zero-Rebuild Cartesian MPCC (Model Predictive Contouring Control) with:
  - Parameterized uniform cubic B-spline (opti.parameter(2, M)) -> zero solver rebuilds
  - Per-knot Safe Flight Corridor half-spaces: A_k @ p_k <= b_k (fixed K_max budget)
  - Speed-dependent normalized cubic wall cushion evaluated directly on SFC face clearances
  - Anti-ICS terminal braking envelope: |v_N| * t_delay + v_N^2 / (2 * a_brake_safe) <= d_visible
  - Reverse gear support via parameterized velocity bounds and gear sign
  - Safe infeasibility failsafe: shifted-plan reuse -> emergency braking (no opti.debug.value)
"""

import time
import casadi as ca
import numpy as np

from config import ControlResult, Corridor, SimConfig, SplineSegment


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


def _cubic_bspline_basis_casadi(s: ca.MX) -> tuple[ca.MX, ca.MX]:
    """
    Uniform cubic B-spline basis N_3(s) and derivative dN_3/ds supported on [0, 4].
    C^2 smooth everywhere with no abs() singularities.
    """
    b0 = (s**3) / 6.0
    b1 = (-3.0 * s**3 + 12.0 * s**2 - 12.0 * s + 4.0) / 6.0
    b2 = (3.0 * s**3 - 24.0 * s**2 + 60.0 * s - 44.0) / 6.0
    b3 = ((4.0 - s) ** 3) / 6.0

    db0 = 0.5 * s**2
    db1 = 0.5 * (-3.0 * s**2 + 8.0 * s - 4.0)
    db2 = 0.5 * (3.0 * s**2 - 16.0 * s + 20.0)
    db3 = -0.5 * ((4.0 - s) ** 2)

    val = ca.if_else(
        s < 0.0, 0.0,
        ca.if_else(
            s < 1.0, b0,
            ca.if_else(
                s < 2.0, b1,
                ca.if_else(
                    s < 3.0, b2,
                    ca.if_else(s < 4.0, b3, 0.0),
                ),
            ),
        ),
    )
    dval = ca.if_else(
        s < 0.0, 0.0,
        ca.if_else(
            s < 1.0, db0,
            ca.if_else(
                s < 2.0, db1,
                ca.if_else(
                    s < 3.0, db2,
                    ca.if_else(s < 4.0, db3, 0.0),
                ),
            ),
        ),
    )
    return val, dval


def eval_bspline_casadi(theta: ca.MX, ctrl_pts: ca.MX, ds: ca.MX, M: int) -> tuple[ca.MX, ca.MX, ca.MX, ca.MX]:
    """
    Evaluates a uniform cubic B-spline and its d/dtheta tangent at arc length theta.
    Valid domain: theta in [0, (M - 3) * ds].
    """
    u = theta / ds
    x_ref = 0
    y_ref = 0
    dx_du = 0
    dy_du = 0
    for i in range(M):
        s_i = u - i + 3.0
        b_i, db_i = _cubic_bspline_basis_casadi(s_i)
        x_ref = x_ref + b_i * ctrl_pts[0, i]
        y_ref = y_ref + b_i * ctrl_pts[1, i]
        dx_du = dx_du + db_i * ctrl_pts[0, i]
        dy_du = dy_du + db_i * ctrl_pts[1, i]
    return x_ref, y_ref, dx_du / ds, dy_du / ds


def eval_bspline_numpy(theta: float, ctrl_pts: np.ndarray, ds: float) -> tuple[float, float, float, float, float]:
    """NumPy mirror of eval_bspline_casadi. Returns (x_ref, y_ref, cos_phi, sin_phi, phi)."""
    M = ctrl_pts.shape[1]
    u = float(np.clip(theta / ds, 0.0, M - 3.0 - 1e-9))
    seg = min(int(np.floor(u)), M - 4)
    t = u - seg

    # Uniform cubic B-spline basis on local segment t in [0, 1] for control points seg..seg+3
    b = np.array([
        ((1.0 - t) ** 3) / 6.0,
        (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0,
        (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0,
        (t**3) / 6.0,
    ])
    db = np.array([
        -0.5 * ((1.0 - t) ** 2),
        0.5 * (3.0 * t**2 - 4.0 * t),
        0.5 * (-3.0 * t**2 + 2.0 * t + 1.0),
        0.5 * (t**2),
    ]) / ds

    pts = ctrl_pts[:, seg : seg + 4]
    pos = pts @ b
    tan = pts @ db
    norm = float(np.hypot(tan[0], tan[1])) + 1e-12
    return float(pos[0]), float(pos[1]), float(tan[0] / norm), float(tan[1] / norm), float(np.arctan2(tan[1], tan[0]))


class KinematicMPCC:
    """
    Stage 4 zero-rebuild Cartesian MPCC.
    Built once at startup; updated every step/replan purely via opti.set_value().
    """

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.N = cfg.horizon
        self.M = cfg.spline_num_ctrl
        self.K_max = cfg.sfc_max_faces
        self.rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

        self.opti = ca.Opti()
        self.X = self.opti.variable(5, self.N + 1)     # [px, py, psi, v, delta]
        self.Theta = self.opti.variable(self.N + 1)    # virtual progress [m]
        self.U = self.opti.variable(2, self.N)         # [a, delta_dot]
        self.V_theta = self.opti.variable(self.N)      # virtual progress speed [m/s]
        self.S = self.opti.variable(self.N + 1)        # friction-circle slack (>= 0)

        # Runtime parameters (zero solver rebuilds on replan or gear switch)
        self.P_x0 = self.opti.parameter(5)
        self.P_theta0 = self.opti.parameter(1)
        self.P_a_prev = self.opti.parameter(1)
        self.P_v_theta_prev = self.opti.parameter(1)
        self.P_ctrl = self.opti.parameter(2, self.M)
        self.P_ds = self.opti.parameter(1)
        self.P_theta_max = self.opti.parameter(1)
        self.P_theta_frontier = self.opti.parameter(1)
        self.P_v_min = self.opti.parameter(1)
        self.P_v_max = self.opti.parameter(1)
        self.P_gear = self.opti.parameter(1)           # +1.0 forward, -1.0 reverse
        self.P_sfc_A = self.opti.parameter(self.N * self.K_max, 2)
        self.P_sfc_b = self.opti.parameter(self.N * self.K_max, 1)

        a_fric_sq = (cfg.mu * cfg.g) ** 2

        def contouring_terms(x_k, theta_k):
            xr, yr, dx, dy = eval_bspline_casadi(theta_k, self.P_ctrl, self.P_ds, self.M)
            norm = ca.sqrt(dx**2 + dy**2 + 1e-12)
            cos_phi = dx / norm
            sin_phi = dy / norm

            ex = x_k[0] - xr
            ey = x_k[1] - yr
            e_c = sin_phi * ex - cos_phi * ey
            e_l = -cos_phi * ex - sin_phi * ey
            e_psi = 1.0 - self.P_gear * (ca.cos(x_k[2]) * cos_phi + ca.sin(x_k[2]) * sin_phi)
            return e_c, e_l, e_psi

        def sfc_wall_cushion(x_k, k_idx: int):
            """Per-face SFC clearance d_i = b_i - a_i^T p_k fed into normalized cubic cushion."""
            v_abs = ca.sqrt(x_k[3] ** 2 + 1e-4)
            d_margin = cfg.wall_margin_base + cfg.wall_margin_tau * v_abs
            p_k = x_k[0:2]
            row0 = (k_idx - 1) * self.K_max
            cushion = 0
            for f in range(self.K_max):
                a_f = self.P_sfc_A[row0 + f, :]
                b_f = self.P_sfc_b[row0 + f, 0]
                d_f = b_f - ca.mtimes(a_f, p_k)
                self.opti.subject_to(d_f >= 0.0)
                pen = ca.fmax(0.0, d_margin - d_f) / d_margin
                cushion = cushion + cfg.w_wall * (pen**3)
            return cushion

        cost = 0
        for k in range(self.N):
            e_c_k, e_l_k, e_psi_k = contouring_terms(self.X[:, k], self.Theta[k])

            a_k = self.U[0, k]
            delta_dot_k = self.U[1, k]
            v_theta_k = self.V_theta[k]
            a_prev = self.P_a_prev if k == 0 else self.U[0, k - 1]
            vt_prev = self.P_v_theta_prev if k == 0 else self.V_theta[k - 1]

            cost += (
                cfg.w_c * (e_c_k**2)
                + cfg.w_l * (e_l_k**2)
                + cfg.w_psi * e_psi_k
                - cfg.w_prog * v_theta_k
                + cfg.w_a * (a_k**2)
                + cfg.w_delta_dot * (delta_dot_k**2)
                + cfg.w_da * ((a_k - a_prev) ** 2)
                + cfg.w_dv_theta * ((v_theta_k - vt_prev) ** 2)
                + cfg.w_slack_lin * self.S[k]
                + cfg.w_slack_quad * (self.S[k] ** 2)
            )

            # Per-knot SFC half-spaces + wall cushion (k >= 1 keeps fixed x0 feasible)
            if k >= 1:
                cost += sfc_wall_cushion(self.X[:, k], k)

            # Kamm's circle: a_long^2 + a_lat^2 <= (mu * g)^2 + slack
            a_lat_k = (self.X[3, k] ** 2) * ca.tan(self.X[4, k]) / cfg.wheelbase
            self.opti.subject_to(a_k**2 + a_lat_k**2 <= a_fric_sq + self.S[k])

            # Motor power curve (gear-aware for forward & reverse)
            self.opti.subject_to((self.P_gear * a_k) * (self.P_gear * self.X[3, k] + 0.1) <= cfg.power_to_mass)

        # Terminal stage (k = N)
        e_c_N, e_l_N, e_psi_N = contouring_terms(self.X[:, self.N], self.Theta[self.N])
        cost += (
            2.0 * (cfg.w_c * (e_c_N**2) + cfg.w_l * (e_l_N**2) + cfg.w_psi * e_psi_N)
            + 2.0 * sfc_wall_cushion(self.X[:, self.N], self.N)
            + cfg.w_slack_lin * self.S[self.N]
            + cfg.w_slack_quad * (self.S[self.N] ** 2)
        )
        a_lat_N = (self.X[3, self.N] ** 2) * ca.tan(self.X[4, self.N]) / cfg.wheelbase
        self.opti.subject_to(a_lat_N**2 <= a_fric_sq + self.S[self.N])

        # Anti-ICS longitudinal safety envelope at horizon end N
        # TODO (future): refine a_brake_safe via static/kinetic friction margin & Contingency MPC
        v_N_abs = ca.sqrt(self.X[3, self.N] ** 2 + 1e-4)
        d_visible = self.P_theta_frontier - self.Theta[self.N]
        self.opti.subject_to(
            v_N_abs * cfg.t_delay + (self.X[3, self.N] ** 2) / (2.0 * cfg.a_brake_safe) <= d_visible
        )

        self.opti.minimize(cost)

        # Dynamics & initial conditions
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        self.opti.subject_to(self.Theta[0] == self.P_theta0)
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == self.rk4(self.X[:, k], self.U[:, k]))
            self.opti.subject_to(self.Theta[k + 1] == self.Theta[k] + self.V_theta[k] * cfg.dt)

        # Box constraints
        self.opti.subject_to(self.opti.bounded(self.P_v_min, self.X[3, :], self.P_v_max))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.X[4, :], cfg.max_steer))
        self.opti.subject_to(self.opti.bounded(cfg.max_brake, self.U[0, :], cfg.max_accel))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer_rate, self.U[1, :], cfg.max_steer_rate))
        self.opti.subject_to(self.opti.bounded(0.0, self.Theta, self.P_theta_max))
        self.opti.subject_to(self.opti.bounded(0.0, self.V_theta, cfg.max_speed))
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
        self._prev_Theta: np.ndarray | None = None
        self._prev_V_theta: np.ndarray | None = None
        self._fail_count: int = 0

    def reset_warm_start(self) -> None:
        """Call when switching spline segments or gear (e.g., at a reversal cusp)."""
        self._prev_X = None
        self._prev_U = None
        self._prev_Theta = None
        self._prev_V_theta = None

    def _emergency_brake_control(self, x0: np.ndarray) -> np.ndarray:
        """Decelerates toward v = 0 at max_brake with zero steering rate."""
        v = float(x0[3])
        if abs(v) < 0.05:
            a_cmd = -v / self.cfg.dt
        elif v > 0.0:
            a_cmd = max(self.cfg.max_brake, -v / self.cfg.dt)
        else:
            a_cmd = min(-self.cfg.max_brake, -v / self.cfg.dt)
        return np.array([a_cmd, 0.0], dtype=float)

    def solve(
        self,
        x0: np.ndarray,
        theta0: float,
        a_prev: float,
        v_theta_prev: float,
        spline: SplineSegment,
        corridor: Corridor,
    ) -> ControlResult:
        v_min = 0.0 if spline.gear >= 0 else -self.cfg.max_reverse_speed
        v_max = self.cfg.max_speed if spline.gear >= 0 else 0.0
        gear = 1.0 if spline.gear >= 0 else -1.0

        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_theta0, theta0)
        self.opti.set_value(self.P_a_prev, a_prev)
        self.opti.set_value(self.P_v_theta_prev, v_theta_prev)
        self.opti.set_value(self.P_ctrl, spline.ctrl_pts)
        self.opti.set_value(self.P_ds, spline.ds)
        self.opti.set_value(self.P_theta_max, spline.length)
        self.opti.set_value(self.P_theta_frontier, spline.theta_frontier)
        self.opti.set_value(self.P_v_min, v_min)
        self.opti.set_value(self.P_v_max, v_max)
        self.opti.set_value(self.P_gear, gear)
        self.opti.set_value(self.P_sfc_A, corridor.A.reshape(self.N * self.K_max, 2))
        self.opti.set_value(self.P_sfc_b, corridor.b.reshape(self.N * self.K_max, 1))

        if self._prev_X is not None and self._prev_Theta is not None:
            X_guess = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            U_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            vt_guess = np.append(self._prev_V_theta[1:], self._prev_V_theta[-1])
            theta_guess = np.append(
                self._prev_Theta[1:], self._prev_Theta[-1] + self._prev_V_theta[-1] * self.cfg.dt
            )
            theta_guess = np.clip(theta_guess - (theta_guess[0] - theta0), 0.0, spline.length)
            theta_guess[0] = theta0

            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, U_guess)
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, vt_guess)
        else:
            v_init = max(abs(float(x0[3])), 1.5)
            theta_guess = np.clip(
                theta0 + np.arange(self.N + 1) * v_init * self.cfg.dt,
                0.0,
                min(spline.length, spline.theta_frontier),
            )
            X_init = np.zeros((5, self.N + 1))
            phi_prev = float(x0[2])
            for k, th in enumerate(theta_guess):
                xr, yr, _, _, phi = eval_bspline_numpy(float(th), spline.ctrl_pts, spline.ds)
                if spline.gear < 0:
                    phi += np.pi
                phi = phi_prev + np.arctan2(np.sin(phi - phi_prev), np.cos(phi - phi_prev))
                phi_prev = phi
                X_init[:, k] = [xr, yr, phi, gear * v_init, 0.0]
            X_init[:, 0] = x0

            self.opti.set_initial(self.X, X_init)
            self.opti.set_initial(self.U, np.zeros((2, self.N)))
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, np.full(self.N, v_init))

        self.opti.set_initial(self.S, np.zeros(self.N + 1))

        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            X_pred = np.array(sol.value(self.X))
            U_opt = np.array(sol.value(self.U))
            Theta_pred = np.array(sol.value(self.Theta)).flatten()
            V_theta_opt = np.array(sol.value(self.V_theta)).flatten()
            solve_ms = (time.perf_counter() - t0) * 1000.0

            self._fail_count = 0
            self._prev_X = X_pred
            self._prev_U = U_opt
            self._prev_Theta = Theta_pred
            self._prev_V_theta = V_theta_opt
            return ControlResult(
                u=U_opt[:, 0],
                v_theta=float(V_theta_opt[0]),
                X_pred=X_pred,
                Theta_pred=Theta_pred,
                solve_ms=solve_ms,
                status="ok",
            )
        except RuntimeError:
            solve_ms = (time.perf_counter() - t0) * 1000.0
            self._fail_count += 1

            # Failsafe Tier 1: execute shifted controls from last valid plan for 1-2 steps
            if (
                self._fail_count <= self.cfg.max_shifted_fallback_steps
                and self._prev_U is not None
                and self._prev_X is not None
                and self._prev_Theta is not None
                and self._prev_V_theta is not None
            ):
                self._prev_U = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
                self._prev_X = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
                self._prev_Theta = np.append(self._prev_Theta[1:], self._prev_Theta[-1])
                self._prev_V_theta = np.append(self._prev_V_theta[1:], 0.0)
                return ControlResult(
                    u=self._prev_U[:, 0].copy(),
                    v_theta=float(self._prev_V_theta[0]),
                    X_pred=self._prev_X.copy(),
                    Theta_pred=self._prev_Theta.copy(),
                    solve_ms=solve_ms,
                    status="shifted_fallback",
                )

            # Failsafe Tier 2: emergency braking until recovery or full stop
            u_eb = self._emergency_brake_control(x0)
            X_eb = np.repeat(x0[:, None], self.N + 1, axis=1)
            Theta_eb = np.full(self.N + 1, theta0)
            return ControlResult(
                u=u_eb,
                v_theta=0.0,
                X_pred=X_eb,
                Theta_pred=Theta_eb,
                solve_ms=solve_ms,
                status="emergency_brake",
            )


if __name__ == "__main__":
    # Standalone smoke test: straight-line spline with wide axis-aligned corridor
    cfg = SimConfig()
    mpc = KinematicMPCC(cfg)
    M = cfg.spline_num_ctrl
    xs = (np.arange(M) - 1.0) * cfg.spline_ds
    ctrl_pts = np.vstack([xs, np.zeros(M)])
    spline = SplineSegment(
        ctrl_pts=ctrl_pts,
        ds=cfg.spline_ds,
        length=(M - 3) * cfg.spline_ds,
        theta_frontier=25.0,
        gear=1,
    )
    A = np.zeros((cfg.horizon, cfg.sfc_max_faces, 2))
    b = np.full((cfg.horizon, cfg.sfc_max_faces), 100.0)
    A[:, 0, :] = [0.0, 1.0]
    b[:, 0] = cfg.effective_corridor_half_width
    A[:, 1, :] = [0.0, -1.0]
    b[:, 1] = cfg.effective_corridor_half_width
    corridor = Corridor(A=A, b=b)

    x0 = np.array([0.0, -0.5, 0.0, 2.0, 0.0])
    res = mpc.solve(x0, 0.0, 0.0, 2.0, spline, corridor)
    print(f"[mpc.py smoke test] status={res.status} | u={res.u.round(3)} | solve={res.solve_ms:.1f} ms")