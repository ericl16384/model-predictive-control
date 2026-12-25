"""
Stage 3: Cartesian MPCC (Model Predictive Contouring Control) with:
  - Smooth periodic CasADi cubic B-spline reference parameterized by arc length (theta)
  - 5-state plant [px, py, psi, v, delta]; virtual progress (theta, v_theta) inside solver
  - Contouring error (e_c), lag error (e_l), progress reward (-w_prog * v_theta)
  - Strict footprint-offset corridor + speed-dependent cubic wall cushion
  - Kamm's circle (with slack), motor power curve, and smooth accel / v_theta rates
"""

from dataclasses import dataclass
import time
import casadi as ca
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


def generate_figure8(cfg: SimConfig, n_points: int = 800) -> np.ndarray:
    """Generates closed-loop figure-8 (x, y) waypoints."""
    t = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    return np.column_stack([cfg.fig8_a * np.sin(t), cfg.fig8_b * np.sin(2.0 * t)])


def generate_rectangle(cfg: SimConfig, n_points: int = 800) -> np.ndarray:
    """
    Generates a counter-clockwise rounded rectangle centered at the origin,
    starting at the beginning of the bottom straight heading East (+x).
    """
    a, b = cfg.rect_a, cfg.rect_b
    r = min(cfg.rect_corner_radius, 0.45 * min(a, b))
    hx, hy = a / 2.0 - r, b / 2.0 - r

    n_seg = max(20, n_points // 8)
    pts = []

    def add_line(p0, p1):
        u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
        pts.append(p0 + np.outer(u, p1 - p0))

    def add_arc(cx, cy, ang0, ang1):
        ang = np.linspace(ang0, ang1, n_seg, endpoint=False)
        pts.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]))

    add_line(np.array([-hx, -b / 2.0]), np.array([hx, -b / 2.0]))
    add_arc(hx, -hy, -np.pi / 2.0, 0.0)
    add_line(np.array([a / 2.0, -hy]), np.array([a / 2.0, hy]))
    add_arc(hx, hy, 0.0, np.pi / 2.0)
    add_line(np.array([hx, b / 2.0]), np.array([-hx, b / 2.0]))
    add_arc(-hx, hy, np.pi / 2.0, np.pi)
    add_line(np.array([-a / 2.0, hy]), np.array([-a / 2.0, -hy]))
    add_arc(-hx, -hy, np.pi, 1.5 * np.pi)

    return np.vstack(pts)


class ReferenceSpline:
    """
    Periodic arc-length-parameterized C2 cubic B-spline for Cartesian MPCC.
    Tiles knots across [-pad_back, L + pad_fwd] so CasADi/IPOPT sees seamless
    periodic derivatives across the start/finish wrap-around seam.
    """

    def __init__(
        self,
        waypoints_xy: np.ndarray,
        n_knots: int = 200,
        pad_back: float = 10.0,
        pad_fwd: float = 60.0,
        n_lookup: int = 2000,
    ):
        # Compute cumulative arc length around closed loop
        closed = np.vstack([waypoints_xy, waypoints_xy[0]])
        seg_len = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
        s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        self.length = float(s_cum[-1])

        # Resample uniformly by arc length
        self.ds = self.length / n_knots
        s_u = np.linspace(0.0, self.length, n_knots, endpoint=False)
        x_u = np.interp(s_u, s_cum, closed[:, 0])
        y_u = np.interp(s_u, s_cum, closed[:, 1])

        # Tile periodically so B-spline endpoints never affect [0, L + horizon_reach]
        n_back = int(np.ceil(pad_back / self.ds))
        n_fwd = int(np.ceil(pad_fwd / self.ds))
        idx = np.arange(-n_back, n_knots + n_fwd + 1)
        s_ext = idx * self.ds
        x_ext = x_u[idx % n_knots]
        y_ext = y_u[idx % n_knots]

        # CasADi cubic B-spline interpolants & exact symbolic derivatives
        self.x_fn = ca.interpolant("x_ref", "bspline", [s_ext], x_ext)
        self.y_fn = ca.interpolant("y_ref", "bspline", [s_ext], y_ext)

        s_sym = ca.MX.sym("s")
        self.dx_fn = ca.Function("dx_ref", [s_sym], [ca.jacobian(self.x_fn(s_sym), s_sym)])
        self.dy_fn = ca.Function("dy_ref", [s_sym], [ca.jacobian(self.y_fn(s_sym), s_sym)])

        # Dense lookup table for fast closed-loop projection and plotting
        self._s_lut = np.linspace(0.0, self.length, n_lookup, endpoint=False)
        self._ds_lut = self.length / n_lookup
        self._x_lut = np.array([float(self.x_fn(s)) for s in self._s_lut])
        self._y_lut = np.array([float(self.y_fn(s)) for s in self._s_lut])
        dx_lut = np.array([float(self.dx_fn(s)) for s in self._s_lut])
        dy_lut = np.array([float(self.dy_fn(s)) for s in self._s_lut])
        norm = np.hypot(dx_lut, dy_lut) + 1e-12
        self._tx_lut = dx_lut / norm
        self._ty_lut = dy_lut / norm
        self._phi_lut = np.arctan2(dy_lut, dx_lut)

    def eval_point(self, theta: float) -> tuple[float, float, float, float, float]:
        """Returns (x_ref, y_ref, cos_phi, sin_phi, phi) at arc length theta."""
        s = float(theta % self.length)
        xr = float(self.x_fn(s))
        yr = float(self.y_fn(s))
        dx = float(self.dx_fn(s))
        dy = float(self.dy_fn(s))
        norm = float(np.hypot(dx, dy)) + 1e-12
        return xr, yr, dx / norm, dy / norm, float(np.arctan2(dy, dx))

    def project(self, x: float, y: float, last_theta: float | None = None, window_m: float = 12.0) -> float:
        """Projects (x, y) onto the spline in a local window around last_theta (or globally if None)."""
        n = len(self._s_lut)
        if last_theta is None:
            cand = np.arange(n)
        else:
            center_idx = int(round((last_theta % self.length) / self._ds_lut)) % n
            half_win = max(5, int(np.ceil(window_m / self._ds_lut)))
            cand = (center_idx + np.arange(-half_win, half_win + 1)) % n

        dx = x - self._x_lut[cand]
        dy = y - self._y_lut[cand]
        best_idx = int(cand[int(np.argmin(dx * dx + dy * dy))])

        # Local tangent refinement for sub-grid accuracy
        ex = x - self._x_lut[best_idx]
        ey = y - self._y_lut[best_idx]
        delta_s = ex * self._tx_lut[best_idx] + ey * self._ty_lut[best_idx]
        return float((self._s_lut[best_idx] + delta_s) % self.length)

    def sample_track(self, half_width: float, n_pts: int = 400) -> dict[str, np.ndarray]:
        """Samples closed-loop centerline and left/right strict corridor walls for plotting."""
        idx = np.linspace(0, len(self._s_lut) - 1, n_pts, dtype=int)
        idx = np.append(idx, idx[0])
        xc, yc = self._x_lut[idx], self._y_lut[idx]
        # Left normal = (-ty, tx)
        nx, ny = -self._ty_lut[idx], self._tx_lut[idx]
        return {
            "center": np.column_stack([xc, yc]),
            "left": np.column_stack([xc + half_width * nx, yc + half_width * ny]),
            "right": np.column_stack([xc - half_width * nx, yc - half_width * ny]),
        }


class KinematicMPCC:
    """Stage 3 Cartesian MPCC with strict corridor, Kamm's circle, and motor power curve."""

    def __init__(self, cfg: SimConfig, spline: ReferenceSpline):
        self.cfg = cfg
        self.spline = spline
        self.N = cfg.horizon
        self.rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

        self.opti = ca.Opti()
        self.X = self.opti.variable(5, self.N + 1)     # plant state [px, py, psi, v, delta]
        self.Theta = self.opti.variable(self.N + 1)    # virtual progress [m]
        self.U = self.opti.variable(2, self.N)         # plant control [a, delta_dot]
        self.V_theta = self.opti.variable(self.N)      # virtual progress speed [m/s]
        self.S = self.opti.variable(self.N + 1)        # friction-circle slack (>= 0)

        self.P_x0 = self.opti.parameter(5)
        self.P_theta0 = self.opti.parameter(1)
        self.P_a_prev = self.opti.parameter(1)
        self.P_v_theta_prev = self.opti.parameter(1)

        a_fric_sq = (cfg.mu * cfg.g) ** 2
        w_eff = cfg.effective_corridor_half_width

        def contouring_terms(x_k, theta_k):
            xr = spline.x_fn(theta_k)
            yr = spline.y_fn(theta_k)
            dx = spline.dx_fn(theta_k)
            dy = spline.dy_fn(theta_k)
            norm = ca.sqrt(dx**2 + dy**2 + 1e-12)
            cos_phi = dx / norm
            sin_phi = dy / norm

            ex = x_k[0] - xr
            ey = x_k[1] - yr
            e_c = sin_phi * ex - cos_phi * ey
            e_l = -cos_phi * ex - sin_phi * ey
            # 1 - cos(psi - phi) via unit tangent (no atan2 branch cut)
            e_psi = 1.0 - (ca.cos(x_k[2]) * cos_phi + ca.sin(x_k[2]) * sin_phi)
            return e_c, e_l, e_psi

        def wall_cushion(e_c, v):
            d_margin = cfg.wall_margin_base + cfg.wall_margin_tau * v
            safe_limit = w_eff - d_margin
            pen_left = ca.fmax(0.0, e_c - safe_limit) / d_margin
            pen_right = ca.fmax(0.0, -e_c - safe_limit) / d_margin
            return cfg.w_wall * (pen_left**3 + pen_right**3)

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
                + wall_cushion(e_c_k, self.X[3, k])
            )

            # Strict footprint-offset corridor constraint (k >= 1 keeps fixed x0 feasible)
            if k >= 1:
                self.opti.subject_to(self.opti.bounded(-w_eff, e_c_k, w_eff))

            # Kamm's circle: a_long^2 + a_lat^2 <= (mu * g)^2 + slack
            a_lat_k = (self.X[3, k] ** 2) * ca.tan(self.X[4, k]) / cfg.wheelbase
            self.opti.subject_to(a_k**2 + a_lat_k**2 <= a_fric_sq + self.S[k])

            # Motor power curve: a * (v + eps) <= P_max / m
            self.opti.subject_to(a_k * (self.X[3, k] + 0.1) <= cfg.power_to_mass)

        # Terminal stage (k = N)
        e_c_N, e_l_N, e_psi_N = contouring_terms(self.X[:, self.N], self.Theta[self.N])
        cost += (
            2.0 * (
                cfg.w_c * (e_c_N**2)
                + cfg.w_l * (e_l_N**2)
                + cfg.w_psi * e_psi_N
                + wall_cushion(e_c_N, self.X[3, self.N])
            )
            + cfg.w_slack_lin * self.S[self.N]
            + cfg.w_slack_quad * (self.S[self.N] ** 2)
        )
        self.opti.subject_to(self.opti.bounded(-w_eff, e_c_N, w_eff))
        a_lat_N = (self.X[3, self.N] ** 2) * ca.tan(self.X[4, self.N]) / cfg.wheelbase
        self.opti.subject_to(a_lat_N**2 <= a_fric_sq + self.S[self.N])

        self.opti.minimize(cost)

        # Dynamics & initial conditions
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        self.opti.subject_to(self.Theta[0] == self.P_theta0)
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == self.rk4(self.X[:, k], self.U[:, k]))
            self.opti.subject_to(self.Theta[k + 1] == self.Theta[k] + self.V_theta[k] * cfg.dt)

        # Box constraints on states, controls, virtual speed, and slack
        self.opti.subject_to(self.opti.bounded(cfg.min_speed, self.X[3, :], cfg.max_speed))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.X[4, :], cfg.max_steer))
        self.opti.subject_to(self.opti.bounded(cfg.max_brake, self.U[0, :], cfg.max_accel))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer_rate, self.U[1, :], cfg.max_steer_rate))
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

    def solve(
        self, x0: np.ndarray, theta0: float, a_prev: float, v_theta_prev: float
    ) -> tuple[np.ndarray, float, np.ndarray, float]:
        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_theta0, theta0)
        self.opti.set_value(self.P_a_prev, a_prev)
        self.opti.set_value(self.P_v_theta_prev, v_theta_prev)

        if self._prev_X is not None and self._prev_Theta is not None:
            X_guess = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            U_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            vt_guess = np.append(self._prev_V_theta[1:], self._prev_V_theta[-1])
            theta_guess = np.append(
                self._prev_Theta[1:], self._prev_Theta[-1] + self._prev_V_theta[-1] * self.cfg.dt
            )
            # Align warm-start theta across periodic wrap-around seam
            if theta0 < theta_guess[0] - 0.5 * self.spline.length:
                theta_guess -= self.spline.length
            elif theta0 > theta_guess[0] + 0.5 * self.spline.length:
                theta_guess += self.spline.length
            theta_guess[0] = theta0

            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, U_guess)
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, vt_guess)
        else:
            v_init = max(float(x0[3]), 2.0)
            theta_guess = theta0 + np.arange(self.N + 1) * v_init * self.cfg.dt
            X_init = np.zeros((5, self.N + 1))
            phi_prev = float(x0[2])
            for k, th in enumerate(theta_guess):
                xr, yr, _, _, phi = self.spline.eval_point(th)
                phi = phi_prev + np.arctan2(np.sin(phi - phi_prev), np.cos(phi - phi_prev))
                phi_prev = phi
                X_init[:, k] = [xr, yr, phi, v_init, 0.0]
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
        except RuntimeError:
            # Fallback to best iterate if IPOPT hits max_iter or transient infeasibility
            X_pred = np.array(self.opti.debug.value(self.X))
            U_opt = np.array(self.opti.debug.value(self.U))
            Theta_pred = np.array(self.opti.debug.value(self.Theta)).flatten()
            V_theta_opt = np.array(self.opti.debug.value(self.V_theta)).flatten()
        solve_ms = (time.perf_counter() - t0) * 1000.0

        self._prev_X = X_pred
        self._prev_U = U_opt
        self._prev_Theta = Theta_pred
        self._prev_V_theta = V_theta_opt
        return U_opt[:, 0], float(V_theta_opt[0]), X_pred, solve_ms


def run_simulation(cfg: SimConfig | None = None) -> dict:
    if cfg is None:
        cfg = SimConfig()

    print(
        f"[Note] Using placeholder wall-cushion noise/latency params "
        f"(wall_margin_base={cfg.wall_margin_base:.2f} m, wall_margin_tau={cfg.wall_margin_tau:.2f} s) - "
        f"update once sensor noise and actuation latency are measured in simulation."
    )

    waypoints = generate_rectangle(cfg)
    pad_fwd = cfg.horizon * cfg.dt * cfg.max_speed + 20.0
    spline = ReferenceSpline(waypoints, pad_fwd=pad_fwd)
    mpc = KinematicMPCC(cfg, spline)
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    # Initial 5-state plant: [px, py, psi, v, delta] (0.8 m lateral offset inside effective corridor)
    x0_ref, y0_ref, _, _, phi0_ref = spline.eval_point(0.0)
    state = np.array([x0_ref, y0_ref - 0.8, phi0_ref, 1.0, 0.0])
    a_prev = 0.0
    v_theta_prev = float(state[3])
    theta = spline.project(state[0], state[1])
    total_progress = 0.0

    n_steps = int(cfg.sim_duration / cfg.dt)
    states = np.zeros((n_steps + 1, 5))
    controls = np.zeros((n_steps, 2))            # [a, delta_dot]
    v_theta_log = np.zeros(n_steps)
    theta_log = np.zeros(n_steps)
    progress_log = np.zeros(n_steps)
    ref_proj_log = np.zeros((n_steps, 2))        # active (x_ref(theta0), y_ref(theta0))
    e_c_log = np.zeros(n_steps)
    e_l_log = np.zeros(n_steps)
    predictions = np.zeros((n_steps, 5, cfg.horizon + 1))
    a_lat_log = np.zeros(n_steps)
    solve_times = np.zeros(n_steps)

    states[0] = state

    for k in range(n_steps):
        prev_theta = theta
        theta = spline.project(state[0], state[1], last_theta=prev_theta)
        d_theta = theta - prev_theta
        if d_theta < -0.5 * spline.length:
            d_theta += spline.length
        elif d_theta > 0.5 * spline.length:
            d_theta -= spline.length
        total_progress += d_theta

        xr, yr, cos_phi, sin_phi, _ = spline.eval_point(theta)
        ex, ey = state[0] - xr, state[1] - yr
        e_c_log[k] = sin_phi * ex - cos_phi * ey
        e_l_log[k] = -cos_phi * ex - sin_phi * ey
        ref_proj_log[k] = [xr, yr]
        theta_log[k] = theta
        progress_log[k] = total_progress
        a_lat_log[k] = (state[3] ** 2) * np.tan(state[4]) / cfg.wheelbase

        u_opt, v_theta_opt, X_pred, solve_ms = mpc.solve(state, theta, a_prev, v_theta_prev)

        state = np.array(plant_rk4(state, u_opt)).flatten()
        a_prev = float(u_opt[0])
        v_theta_prev = v_theta_opt

        states[k + 1] = state
        controls[k] = u_opt
        v_theta_log[k] = v_theta_opt
        predictions[k] = X_pred
        solve_times[k] = solve_ms

    return {
        "cfg": cfg,
        "time": np.arange(n_steps) * cfg.dt,
        "track": spline.sample_track(cfg.corridor_half_width),
        "track_length": spline.length,
        "states": states,
        "controls": controls,
        "v_theta": v_theta_log,
        "theta": theta_log,
        "progress": progress_log,
        "ref_proj": ref_proj_log,
        "e_c": e_c_log,
        "e_l": e_l_log,
        "predictions": predictions,
        "a_lat": a_lat_log,
        "solve_times_ms": solve_times,
    }


if __name__ == "__main__":
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    laps = results["progress"][-1] / results["track_length"]
    print(f"Stage 3 MPCC complete ({len(results['time'])} steps).")
    print(f"Distance / Laps:  {results['progress'][-1]:.1f} m ({laps:.2f} laps)")
    print(
        f"Max |e_c|:        {np.max(np.abs(results['e_c'])):.3f} / "
        f"{cfg.effective_corridor_half_width:.2f} m (eff) | {cfg.corridor_half_width:.2f} m (wall)"
    )
    print(f"Max speed:        {np.max(results['states'][:, 3]):.2f} m/s")
    print(f"Peak |a_total|:   {np.max(a_tot):.2f} / {cfg.mu * cfg.g:.2f} m/s^2 (mu*g)")
    print(f"Mean solve time:  {np.mean(results['solve_times_ms']):.2f} ms")