"""
Stage 7 World & Track Generators (with Asymmetric Variable-Width Profiles and Circular Obstacles),
2D LiDAR Sensor, Raw Log-Odds Occupancy Grid with Conservative Geometric Wedge Rasterization,
and Stage 7 Bridge Helpers (Local Uniform Cubic B-Spline + Frontier-Frozen Minimum-Curvature Pass,
Oriented-Rectangle SFC Extractor, Kamm-Aware Multi-Knot v_cap Envelope, and Virtual-Probe
Active Perception Visibility Gradient).
Depends only on `config.py`.
"""

import contourpy
import numpy as np

from config import SimConfig


# --- Pure-NumPy Uniform Cubic B-Spline Evaluators (Matching mpc.py Exactly) ---

def _bspline3_basis_and_derivs(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Uniform cubic B-spline basis N3(s) and its 1st & 2nd derivatives on s in [0, 4].
    Vectorized over arbitrary array shapes.
    """
    b = np.zeros_like(s, dtype=np.float64)
    db = np.zeros_like(s, dtype=np.float64)
    ddb = np.zeros_like(s, dtype=np.float64)

    m0 = (s >= 0.0) & (s < 1.0)
    if np.any(m0):
        t = s[m0]
        b[m0] = (t * t * t) / 6.0
        db[m0] = 0.5 * t * t
        ddb[m0] = t

    m1 = (s >= 1.0) & (s < 2.0)
    if np.any(m1):
        t = s[m1]
        b[m1] = (-3.0 * t * t * t + 12.0 * t * t - 12.0 * t + 4.0) / 6.0
        db[m1] = (-9.0 * t * t + 24.0 * t - 12.0) / 6.0
        ddb[m1] = -3.0 * t + 4.0

    m2 = (s >= 2.0) & (s < 3.0)
    if np.any(m2):
        t = s[m2]
        b[m2] = (3.0 * t * t * t - 24.0 * t * t + 60.0 * t - 44.0) / 6.0
        db[m2] = (9.0 * t * t - 48.0 * t + 60.0) / 6.0
        ddb[m2] = 3.0 * t - 8.0

    m3 = (s >= 3.0) & (s <= 4.0)
    if np.any(m3):
        u = 4.0 - s[m3]
        b[m3] = (u * u * u) / 6.0
        db[m3] = -0.5 * u * u
        ddb[m3] = u

    return b, db, ddb


def eval_uniform_cubic_bspline_2d(
    ctrl_pts: np.ndarray,
    u: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates a 2D uniform cubic B-spline with control points `ctrl_pts` of shape (2, M)
    at parameter `u` in [0, M - 3] (linearly extrapolated outside [0, M - 3] for C1 safety).
    Returns (pos, dpos_du, ddpos_du2), each of shape (2, len(u)) or (2,) if scalar u.
    """
    scalar = np.ndim(u) == 0
    u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
    M = ctrl_pts.shape[1]
    u_max = float(M - 3)

    u_c = np.clip(u_arr, 0.0, u_max)
    idx = np.arange(M, dtype=np.float64)
    # s[i, j] = u_c[j] - (i - 3)
    s = u_c[None, :] - (idx[:, None] - 3.0)
    B, dB, ddB = _bspline3_basis_and_derivs(s)

    pos = ctrl_pts @ B
    dpos = ctrl_pts @ dB
    ddpos = ctrl_pts @ ddB

    # Linear extrapolation outside [0, u_max]
    below = u_arr < 0.0
    if np.any(below):
        p0 = (ctrl_pts[:, 0] + 4.0 * ctrl_pts[:, 1] + ctrl_pts[:, 2]) / 6.0
        dp0 = 0.5 * (ctrl_pts[:, 2] - ctrl_pts[:, 0])
        pos[:, below] = p0[:, None] + dp0[:, None] * u_arr[None, below]
        dpos[:, below] = dp0[:, None]
        ddpos[:, below] = 0.0

    above = u_arr > u_max
    if np.any(above):
        p1 = (ctrl_pts[:, M - 3] + 4.0 * ctrl_pts[:, M - 2] + ctrl_pts[:, M - 1]) / 6.0
        dp1 = 0.5 * (ctrl_pts[:, M - 1] - ctrl_pts[:, M - 3])
        pos[:, above] = p1[:, None] + dp1[:, None] * (u_arr[None, above] - u_max)
        dpos[:, above] = dp1[:, None]
        ddpos[:, above] = 0.0

    if scalar:
        return pos[:, 0], dpos[:, 0], ddpos[:, 0]
    return pos, dpos, ddpos


def eval_uniform_cubic_bspline_1d(ctrl_vals: np.ndarray, u: np.ndarray | float) -> np.ndarray | float:
    """
    Evaluates a 1D uniform cubic B-spline with control values `ctrl_vals` of shape (M_v,)
    at parameter `u` clamped to [0, M_v - 3].
    """
    scalar = np.ndim(u) == 0
    u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
    M_v = len(ctrl_vals)
    u_c = np.clip(u_arr, 0.0, float(M_v - 3))
    idx = np.arange(M_v, dtype=np.float64)
    s = u_c[None, :] - (idx[:, None] - 3.0)
    B, _, _ = _bspline3_basis_and_derivs(s)
    vals = ctrl_vals @ B
    if scalar:
        return float(vals[0])
    return vals


# --- Track Waypoint & Profile Generators ---

def _smooth_bump(s: np.ndarray, s_center: float, half_span: float, length: float, periodic: bool = True) -> np.ndarray:
    """C1 raised-cosine bump in [0, 1] centered at `s_center` with radius `half_span`."""
    d = s - s_center
    if periodic:
        d = (d + 0.5 * length) % length - 0.5 * length
    u = np.clip(np.abs(d) / max(half_span, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * u))


def generate_figure8(cfg: SimConfig, n_points: int = 800) -> dict:
    """Generates closed-loop figure-8 (x, y) waypoints."""
    t = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    pts = np.column_stack([cfg.fig8_a * np.sin(t), cfg.fig8_b * np.sin(2.0 * t)])
    return {
        "waypoints": pts,
        "periodic": True,
        "hw_left": np.full(len(pts), cfg.corridor_half_width, dtype=np.float64),
        "hw_right": np.full(len(pts), cfg.corridor_half_width, dtype=np.float64),
        "obstacles": np.zeros((0, 3), dtype=np.float64),
        "start_s": 0.0,
        "start_lat_offset": -0.8,
    }


def generate_rectangle(cfg: SimConfig, n_points: int = 800) -> dict:
    """Generates a counter-clockwise rounded rectangle starting on the bottom straight heading East."""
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
    arr = np.vstack(pts)
    return {
        "waypoints": arr,
        "periodic": True,
        "hw_left": np.full(len(arr), cfg.corridor_half_width, dtype=np.float64),
        "hw_right": np.full(len(arr), cfg.corridor_half_width, dtype=np.float64),
        "obstacles": np.zeros((0, 3), dtype=np.float64),
        "start_s": 0.0,
        "start_lat_offset": -0.8,
    }


def generate_blind_loop(cfg: SimConfig, n_points: int = 1000) -> dict:
    """
    Closed loop with tight 90-deg left/right blind corners and a 180-deg blind hairpin
    after a long straight, forcing Anti-ICS deceleration before Kamm's circle alone.
    """
    r90 = 4.5
    r180 = 6.0
    n_seg = max(25, n_points // 10)
    pts = []

    def add_line(p0, p1):
        u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
        pts.append(p0 + np.outer(u, p1 - p0))

    def add_arc(cx, cy, radius, ang0, ang1):
        ang = np.linspace(ang0, ang1, n_seg, endpoint=False)
        pts.append(np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)]))

    add_line(np.array([r90, 0.0]), np.array([42.0, 0.0]))
    add_arc(42.0, r180, r180, -np.pi / 2.0, np.pi / 2.0)
    add_line(np.array([42.0, 12.0]), np.array([22.0 + r90, 12.0]))
    add_arc(22.0 + r90, 12.0 + r90, r90, -np.pi / 2.0, -np.pi)
    add_line(np.array([22.0, 12.0 + r90]), np.array([22.0, 34.0 - r90]))
    add_arc(22.0 - r90, 34.0 - r90, r90, 0.0, np.pi / 2.0)
    add_line(np.array([22.0 - r90, 34.0]), np.array([r90, 34.0]))
    add_arc(r90, 34.0 - r90, r90, np.pi / 2.0, np.pi)
    add_line(np.array([0.0, 34.0 - r90]), np.array([0.0, r90]))
    add_arc(r90, r90, r90, np.pi, 1.5 * np.pi)
    arr = np.vstack(pts)
    return {
        "waypoints": arr,
        "periodic": True,
        "hw_left": np.full(len(arr), cfg.corridor_half_width, dtype=np.float64),
        "hw_right": np.full(len(arr), cfg.corridor_half_width, dtype=np.float64),
        "obstacles": np.zeros((0, 3), dtype=np.float64),
        "start_s": 0.0,
        "start_lat_offset": -0.8,
    }


def generate_dead_end(cfg: SimConfig, n_points: int = 500) -> dict:
    """Open non-periodic corridor with a 90-deg blind corner ending at a hard wall."""
    r = 5.0
    n_seg = max(30, n_points // 3)
    pts = []

    u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    pts.append(np.array([0.0, 0.0]) + np.outer(u, np.array([30.0, 0.0])))
    ang = np.linspace(-np.pi / 2.0, 0.0, n_seg, endpoint=False)
    pts.append(np.column_stack([30.0 + r * np.cos(ang), r + r * np.sin(ang)]))
    u_end = np.linspace(0.0, 1.0, n_seg, endpoint=True)
    pts.append(np.array([35.0, r]) + np.outer(u_end, np.array([0.0, 20.0])))
    arr = np.vstack(pts)
    return {
        "waypoints": arr,
        "periodic": False,
        "hw_left": np.full(len(arr), cfg.corridor_half_width, dtype=np.float64),
        "hw_right": np.full(len(arr), cfg.corridor_half_width, dtype=np.float64),
        "obstacles": np.zeros((0, 3), dtype=np.float64),
        "start_s": 0.0,
        "start_lat_offset": -0.8,
    }


def generate_wide_circuit(n_points: int = 1600, add_obstacles: bool = False) -> dict:
    """
    Wide circuit (~15 m nominal width = 3x blind_loop):
    - Long ~130 m bottom straightaway with car starting 1/3 down (~43 m).
    - 180-deg hairpin (R = 12 m centerline -> ~4.5 m inner wall, ~19.5 m outer wall).
    - Asymmetric variable-width back section with a narrow bottleneck (~4.8 m total width).
    - Optional circular obstacles placed off-center in wide sections for SFC obstacle avoidance testing.
    """
    r_turn = 14.0
    r_hairpin = 12.0
    straight_x0 = r_turn
    straight_x1 = 144.0  # 130 m straightaway

    n_seg = max(40, n_points // 10)
    pts = []

    def add_line(p0, p1, n_s=n_seg):
        u = np.linspace(0.0, 1.0, n_s, endpoint=False)
        pts.append(p0 + np.outer(u, p1 - p0))

    def add_arc(cx, cy, radius, ang0, ang1, n_s=n_seg):
        ang = np.linspace(ang0, ang1, n_s, endpoint=False)
        pts.append(np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)]))

    # 1. Long bottom straightaway (East, 130 m)
    add_line(np.array([straight_x0, 0.0]), np.array([straight_x1, 0.0]), n_s=n_seg * 2)
    # 2. 180-deg hairpin at East end (y: 0 -> 24)
    add_arc(straight_x1, r_hairpin, r_hairpin, -np.pi / 2.0, np.pi / 2.0, n_s=n_seg * 2)
    # 3. Return straight heading West toward chicane/infield (x: 144 -> 90)
    add_line(np.array([straight_x1, 2.0 * r_hairpin]), np.array([90.0 + r_turn, 2.0 * r_hairpin]))
    # 4. 90-deg right turn heading North
    add_arc(90.0 + r_turn, 2.0 * r_hairpin + r_turn, r_turn, -np.pi / 2.0, -np.pi)
    # 5. Short North leg (contains the narrow bottleneck)
    add_line(np.array([90.0, 2.0 * r_hairpin + r_turn]), np.array([90.0, 74.0 - r_turn]))
    # 6. 90-deg left turn heading West onto top straight
    add_arc(90.0 - r_turn, 74.0 - r_turn, r_turn, 0.0, np.pi / 2.0)
    # 7. Top straight heading West (x: 76 -> 14)
    add_line(np.array([90.0 - r_turn, 74.0]), np.array([r_turn, 74.0]), n_s=n_seg)
    # 8. 90-deg left turn heading South
    add_arc(r_turn, 74.0 - r_turn, r_turn, np.pi / 2.0, np.pi)
    # 9. West straight heading South (y: 60 -> 14)
    add_line(np.array([0.0, 74.0 - r_turn]), np.array([0.0, r_turn]), n_s=n_seg)
    # 10. 90-deg left turn back onto the bottom straightaway
    add_arc(r_turn, r_turn, r_turn, np.pi, 1.5 * np.pi)

    arr = np.vstack(pts)
    closed = np.vstack([arr, arr[0]])
    seg_len = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    s_cum = np.concatenate(([0.0], np.cumsum(seg_len[:-1])))
    total_len = float(np.sum(seg_len))

    # Nominal 7.5 m half-width (15.0 m full width = 3x blind_loop)
    hw_left = np.full(len(arr), 7.5, dtype=np.float64)
    hw_right = np.full(len(arr), 7.5, dtype=np.float64)

    # Narrow bottleneck on the North leg (around x=90, y~49 -> s ~ 230 m)
    narrow_idx = int(np.argmin((arr[:, 0] - 90.0) ** 2 + (arr[:, 1] - 49.0) ** 2))
    s_narrow = float(s_cum[narrow_idx])
    bump_narrow = _smooth_bump(s_cum, s_narrow, half_span=18.0, length=total_len, periodic=True)
    # Taper asymmetrically down to 2.2 m left + 2.6 m right = 4.8 m total width
    hw_left -= 5.3 * bump_narrow
    hw_right -= 4.9 * bump_narrow

    # Slight asymmetric widening on the top straightaway for dynamic line variety
    top_idx = int(np.argmin((arr[:, 0] - 45.0) ** 2 + (arr[:, 1] - 74.0) ** 2))
    s_top = float(s_cum[top_idx])
    bump_top = _smooth_bump(s_cum, s_top, half_span=22.0, length=total_len, periodic=True)
    hw_right += 1.5 * bump_top
    hw_left -= 1.0 * bump_top

    if add_obstacles:
        obstacles = np.array([
            [98.0, 4.2, 1.8],    # Bottom straightaway, left of centerline
            [124.0, 20.0, 2.0],  # Return straight after hairpin, left side
            [52.0, 77.5, 2.2],   # Top straightaway, outer (right) side
            [4.0, 38.0, 1.8],    # West straightaway, inner (left) side
        ], dtype=np.float64)
    else:
        obstacles = np.zeros((0, 3), dtype=np.float64)

    return {
        "waypoints": arr,
        "periodic": True,
        "hw_left": hw_left,
        "hw_right": hw_right,
        "obstacles": obstacles,
        "start_s": 130.0 / 3.0,  # 1/3 down the 130 m bottom straightaway
        "start_lat_offset": 0.0,
    }


def _rdp_simplify_open(pts: np.ndarray, tol: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification for an open polyline (N, 2)."""
    n = len(pts)
    if n <= 2 or tol <= 0.0:
        return pts.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = pts[i0]
        p1 = pts[i1]
        v = p1 - p0
        v_len_sq = float(v[0] * v[0] + v[1] * v[1])
        seg_pts = pts[i0 + 1 : i1]
        if v_len_sq < 1e-12:
            dists = np.hypot(seg_pts[:, 0] - p0[0], seg_pts[:, 1] - p0[1])
        else:
            cross = np.abs((seg_pts[:, 0] - p0[0]) * v[1] - (seg_pts[:, 1] - p0[1]) * v[0])
            dists = cross / np.sqrt(v_len_sq)
        rel_idx = int(np.argmax(dists))
        if dists[rel_idx] > tol:
            mid = i0 + 1 + rel_idx
            keep[mid] = True
            stack.append((i0, mid))
            stack.append((mid, i1))
    return pts[keep]


def _rdp_simplify_closed(poly: np.ndarray, tol: float) -> np.ndarray:
    """Simplifies a closed polyline (N, 2) using RDP split at the farthest vertex from poly[0]."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1]):
        open_pts = pts[:-1]
    else:
        open_pts = pts
    if len(open_pts) <= 3 or tol <= 0.0:
        return np.vstack([open_pts, open_pts[0]])
    dists0 = np.hypot(open_pts[:, 0] - open_pts[0, 0], open_pts[:, 1] - open_pts[0, 1])
    split = int(np.argmax(dists0))
    if split == 0 or split == len(open_pts) - 1:
        part = _rdp_simplify_open(np.vstack([open_pts, open_pts[0]]), tol)
        return part
    first = _rdp_simplify_open(open_pts[: split + 1], tol)
    second = _rdp_simplify_open(np.vstack([open_pts[split:], open_pts[0]]), tol)
    out = np.vstack([first[:-1], second[:-1], first[0]])
    return out


def compile_multi_branch_walls(
    branches: list[dict],
    grid_res: float = 0.20,
    simplify_tol: float = 0.03,
) -> list[np.ndarray]:
    """
    Computes the 2D union of multiple spline-ribbon branches via signed distance field
    evaluation (`sdf = min_b sdf_b`) and `contourpy` zero-level contour extraction.
    Returns a list of closed (K, 2) wall polylines (outer perimeter + interior islands).
    """
    all_pts = np.vstack([np.asarray(b["waypoints"], dtype=np.float64) for b in branches])
    max_hw = max(
        float(max(np.max(np.asarray(b["hw_left"])), np.max(np.asarray(b["hw_right"]))))
        for b in branches
    )
    pad = max_hw + 4.0 * grid_res
    x_min = np.floor((all_pts[:, 0].min() - pad) / grid_res) * grid_res
    x_max = np.ceil((all_pts[:, 0].max() + pad) / grid_res) * grid_res
    y_min = np.floor((all_pts[:, 1].min() - pad) / grid_res) * grid_res
    y_max = np.ceil((all_pts[:, 1].max() + pad) / grid_res) * grid_res

    xs = np.arange(x_min, x_max + 0.5 * grid_res, grid_res, dtype=np.float64)
    ys = np.arange(y_min, y_max + 0.5 * grid_res, grid_res, dtype=np.float64)
    nx, ny = len(xs), len(ys)
    sdf = np.full((ny, nx), np.inf, dtype=np.float64)

    for b in branches:
        wp = np.asarray(b["waypoints"], dtype=np.float64)
        hw_l = np.asarray(b["hw_left"], dtype=np.float64)
        hw_r = np.asarray(b["hw_right"], dtype=np.float64)
        if b.get("periodic", True):
            wp = np.vstack([wp, wp[0]])
            hw_l = np.append(hw_l, hw_l[0])
            hw_r = np.append(hw_r, hw_r[0])

        for i in range(len(wp) - 1):
            p0 = wp[i]
            p1 = wp[i + 1]
            dx = float(p1[0] - p0[0])
            dy = float(p1[1] - p0[1])
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-12:
                continue
            hl0, hl1 = float(hw_l[i]), float(hw_l[i + 1])
            hr0, hr1 = float(hw_r[i]), float(hw_r[i + 1])
            seg_pad = max(hl0, hl1, hr0, hr1) + 3.0 * grid_res

            ix0 = max(0, int(np.floor((min(p0[0], p1[0]) - seg_pad - x_min) / grid_res)))
            ix1 = min(nx - 1, int(np.ceil((max(p0[0], p1[0]) + seg_pad - x_min) / grid_res)))
            iy0 = max(0, int(np.floor((min(p0[1], p1[1]) - seg_pad - y_min) / grid_res)))
            iy1 = min(ny - 1, int(np.ceil((max(p0[1], p1[1]) + seg_pad - y_min) / grid_res)))
            if ix0 > ix1 or iy0 > iy1:
                continue

            lx = xs[ix0 : ix1 + 1][None, :]
            ly = ys[iy0 : iy1 + 1][:, None]
            rx = lx - p0[0]
            ry = ly - p0[1]
            u = np.clip((rx * dx + ry * dy) / seg_len_sq, 0.0, 1.0)
            cx = rx - u * dx
            cy = ry - u * dy
            dist = np.hypot(cx, cy)

            if hl0 == hr0 and hl1 == hr1:
                hw_eff = (1.0 - u) * hl0 + u * hl1
            else:
                # Left normal is (-dy, dx)
                side = -rx * dy + ry * dx
                hw_eff = np.where(
                    side >= 0.0,
                    (1.0 - u) * hl0 + u * hl1,
                    (1.0 - u) * hr0 + u * hr1,
                )
            sdf_sub = sdf[iy0 : iy1 + 1, ix0 : ix1 + 1]
            np.minimum(sdf_sub, dist - hw_eff, out=sdf_sub)

    cg = contourpy.contour_generator(x=xs, y=ys, z=sdf)
    raw_lines = cg.lines(0.0)

    polylines: list[np.ndarray] = []
    for line in raw_lines:
        if len(line) < 4:
            continue
        closed = line if np.allclose(line[0], line[-1]) else np.vstack([line, line[0]])
        simp = _rdp_simplify_closed(closed, simplify_tol)
        if len(simp) >= 4:
            polylines.append(simp)
    return polylines


def generate_simple_forked_track(n_points: int = 1600, add_obstacles: bool = False) -> dict:
    """
    Stage 8 Phase 1 simple forked track (renamed from `deceptive_fork`):
    - Uniform 12.0 m path width (hw_left = hw_right = 6.0 m) on both branches.
    - Four evenly distributed horizontal straights at y = 0, 24, 48, 72 m (12.0 m island gaps).
    - Uniform corner/hairpin centerline radius R = 12.0 m.
    - Branch 1 (primary reference spline, periodic): long 3-hairpin switchback loop (~582.8 m).
    - Branch 2 (non-reference shortcut, open): East vertical connector at x = 156 (~133.7 m fork-to-merge),
      preserving the exact 12.0 m island gap to both East hairpins' outer walls (x = 138 vs x = 150).
    """
    hw = 6.0
    r = 12.0
    n_seg = max(40, n_points // 12)

    def _add_line(dst: list, p0, p1, n_s=n_seg, endpoint=False):
        u = np.linspace(0.0, 1.0, n_s, endpoint=endpoint)
        dst.append(np.asarray(p0, dtype=np.float64) + np.outer(u, np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)))

    def _add_arc(dst: list, cx, cy, radius, ang0, ang1, n_s=n_seg):
        ang = np.linspace(ang0, ang1, n_s, endpoint=False)
        dst.append(np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)]))

    # Branch 1 — Primary loop / reference spline (long 3-hairpin switchback circuit)
    b1_pts: list = []
    _add_line(b1_pts, [12.0, 0.0], [120.0, 0.0], n_s=n_seg * 2)              # 1. Bottom straight (East)
    _add_arc(b1_pts, 120.0, 12.0, r, -0.5 * np.pi, 0.5 * np.pi, n_s=n_seg)   # 2. East hairpin (180 deg left)
    _add_line(b1_pts, [120.0, 24.0], [36.0, 24.0], n_s=n_seg * 2)            # 3. Lower-infield straight (West)
    _add_arc(b1_pts, 36.0, 36.0, r, -0.5 * np.pi, -1.5 * np.pi, n_s=n_seg)   # 4. West-infield hairpin (180 deg right)
    _add_line(b1_pts, [36.0, 48.0], [120.0, 48.0], n_s=n_seg * 2)            # 5. Upper-infield straight (East)
    _add_arc(b1_pts, 120.0, 60.0, r, -0.5 * np.pi, 0.5 * np.pi, n_s=n_seg)   # 6. Upper-infield East hairpin (180 deg left)
    _add_line(b1_pts, [120.0, 72.0], [12.0, 72.0], n_s=n_seg * 2)            # 7. Top straight (West)
    _add_arc(b1_pts, 12.0, 60.0, r, 0.5 * np.pi, np.pi, n_s=n_seg)           # 8. NW 90 deg left turn
    _add_line(b1_pts, [0.0, 60.0], [0.0, 12.0], n_s=n_seg)                   # 9. West straight (South)
    _add_arc(b1_pts, 12.0, 12.0, r, np.pi, 1.5 * np.pi, n_s=n_seg)           # 10. SW 90 deg left turn
    wp1 = np.vstack(b1_pts)
    hw1_l = np.full(len(wp1), hw, dtype=np.float64)
    hw1_r = np.full(len(wp1), hw, dtype=np.float64)

    # Branch 2 — East vertical shortcut connector (non-reference, open branch)
    b2_pts: list = []
    _add_line(b2_pts, [120.0, 0.0], [144.0, 0.0], n_s=n_seg)                 # 1. Bottom fork extension (East)
    _add_arc(b2_pts, 144.0, 12.0, r, -0.5 * np.pi, 0.0, n_s=n_seg)           # 2. SE 90 deg left turn
    _add_line(b2_pts, [156.0, 12.0], [156.0, 60.0], n_s=n_seg)               # 3. Vertical straight (North)
    _add_arc(b2_pts, 144.0, 60.0, r, 0.0, 0.5 * np.pi, n_s=n_seg)            # 4. NE 90 deg left turn
    _add_line(b2_pts, [144.0, 72.0], [120.0, 72.0], n_s=n_seg, endpoint=True)  # 5. Top merge extension (West)
    wp2 = np.vstack(b2_pts)
    hw2_l = np.full(len(wp2), hw, dtype=np.float64)
    hw2_r = np.full(len(wp2), hw, dtype=np.float64)

    branches = [
        {
            "name": "primary_long",
            "waypoints": wp1,
            "hw_left": hw1_l,
            "hw_right": hw1_r,
            "periodic": True,
        },
        {
            "name": "east_shortcut",
            "waypoints": wp2,
            "hw_left": hw2_l,
            "hw_right": hw2_r,
            "periodic": False,
        },
    ]

    wall_polylines = compile_multi_branch_walls(branches, grid_res=0.20, simplify_tol=0.03)
    obstacles = np.zeros((0, 3), dtype=np.float64)

    return {
        "waypoints": wp1,
        "periodic": True,
        "hw_left": hw1_l,
        "hw_right": hw1_r,
        "obstacles": obstacles,
        "start_s": 108.0 / 3.0,  # 1/3 down the 108 m bottom straightaway (x ~ 48, y = 0)
        "start_lat_offset": 0.0,
        "branches": branches,
        "wall_polylines": wall_polylines,
    }


def generate_forked_track(n_points: int = 1800, add_obstacles: bool = True) -> dict:
    """
    Stage 8 Phase 2 varied deceptive forked track (`forked_track`):
    - Same two-branch deceptive-fork topology as `simple_forked_track`, authored as smooth C2
      uniform cubic B-splines.
    - Strictly horizontal bottom starting straight along y = 0.0 (collinear control points).
    - All other legs (lower-infield, upper-infield, top, West return, and East shortcut) are
      curved/tilted so none are strictly horizontal or vertical.
    - Smooth symmetric & asymmetric width variation around nominal 12.0 m (hw in [4.8, 7.2] m).
    - Visible interior island walls (>= 1.0 m thickness; well over 4 m away from Y-junction tips).
    - Optional off-center circular obstacles placed via spline-normal offsets (`add_obstacles = True`).
    """
    # Branch 1 closed uniform cubic B-spline control points (CCW, long 3-hairpin switchback loop)
    b1_ctrl = np.array([
        # Bottom starting straight: strictly collinear along y = 0.0 (heading East)
        [16.0, 0.0],
        [32.0, 0.0],
        [48.0, 0.0],
        [64.0, 0.0],
        [80.0, 0.0],
        [96.0, 0.0],
        [112.0, 0.0],
        # East hairpin (tilted gently outward/North)
        [130.0, 1.5],
        [139.0, 13.0],
        [131.0, 25.0],
        # Lower-infield wave (West, non-horizontal)
        [112.0, 24.5],
        [92.0, 30.0],
        [72.0, 23.0],
        [52.0, 29.0],
        [38.0, 28.0],
        # West-infield hairpin (shifted slightly East to clear bowed West return)
        [25.0, 34.0],
        [25.0, 47.0],
        [39.0, 52.0],
        # Upper-infield wave (East, non-horizontal & tilted slightly North)
        [56.0, 49.0],
        [76.0, 56.5],
        [98.0, 49.5],
        [116.0, 54.0],
        # Upper-East hairpin
        [134.0, 59.0],
        [135.0, 72.5],
        [118.0, 77.5],
        # Top arched wave (West, non-horizontal)
        [96.0, 82.0],
        [72.0, 76.5],
        [48.0, 82.5],
        [24.0, 77.5],
        # West return (smoothly bowed outward, non-vertical)
        [3.0, 70.0],
        [-5.0, 50.0],
        [2.0, 31.0],
        [-4.0, 14.0],
        [4.0, 2.0],
    ], dtype=np.float64).T  # shape (2, M1)

    m1 = b1_ctrl.shape[1]
    b1_ctrl_ext = np.hstack([b1_ctrl, b1_ctrl[:, :3]])
    u1 = np.linspace(0.0, float(m1), n_points, endpoint=False)
    pos1, dpos1, _ = eval_uniform_cubic_bspline_2d(b1_ctrl_ext, u1)
    wp1 = pos1.T
    tan1_norm = np.hypot(dpos1[0], dpos1[1]) + 1e-12
    nrm1 = np.column_stack([-dpos1[1] / tan1_norm, dpos1[0] / tan1_norm])

    closed1 = np.vstack([wp1, wp1[0]])
    seg1 = np.hypot(np.diff(closed1[:, 0]), np.diff(closed1[:, 1]))
    s1 = np.concatenate(([0.0], np.cumsum(seg1[:-1])))
    len1 = float(np.sum(seg1))

    # Locate exact bottom-straight point (~x = 104, y = 0) and top-merge point (~x = 114)
    # on Branch 1 so Branch 2 joins tangentially at both ends.
    fork_idx = int(np.argmin((wp1[:, 0] - 104.0) ** 2 + (wp1[:, 1] - 0.0) ** 2))
    merge_idx = int(np.argmin((wp1[:, 0] - 114.0) ** 2 + (wp1[:, 1] - 78.0) ** 2))
    p_fork = wp1[fork_idx]
    t_fork = dpos1[:, fork_idx] / (np.hypot(dpos1[0, fork_idx], dpos1[1, fork_idx]) + 1e-12)
    p_merge = wp1[merge_idx]
    t_merge = dpos1[:, merge_idx] / (np.hypot(dpos1[0, merge_idx], dpos1[1, merge_idx]) + 1e-12)

    # Branch 2 open uniform cubic B-spline control points (East curved shortcut, non-vertical)
    b2_ctrl = np.array([
        p_fork - 12.0 * t_fork,
        p_fork,
        p_fork + 12.0 * t_fork,
        [136.0, 0.5],
        [156.0, 4.5],
        [167.0, 18.0],
        [162.0, 38.0],
        [170.0, 56.0],
        [158.0, 72.0],
        [140.0, 78.5],
        p_merge - 12.0 * t_merge,
        p_merge,
        p_merge + 12.0 * t_merge,
    ], dtype=np.float64).T  # shape (2, M2)

    m2 = b2_ctrl.shape[1]
    n_b2 = max(400, n_points // 3)
    u2 = np.linspace(0.0, float(m2 - 3), n_b2, endpoint=True)
    pos2, dpos2, _ = eval_uniform_cubic_bspline_2d(b2_ctrl, u2)
    wp2 = pos2.T
    tan2_norm = np.hypot(dpos2[0], dpos2[1]) + 1e-12
    nrm2 = np.column_stack([-dpos2[1] / tan2_norm, dpos2[0] / tan2_norm])

    seg2 = np.hypot(np.diff(wp2[:, 0]), np.diff(wp2[:, 1]))
    s2 = np.concatenate(([0.0], np.cumsum(seg2)))
    len2 = float(np.sum(seg2))

    # Smooth symmetric & asymmetric width variation around nominal 6.0 m half-width (clamped to [4.8, 7.2] m)
    phi1 = 2.0 * np.pi * s1 / len1
    hw1_l = np.clip(6.0 + 0.7 * np.sin(3.0 * phi1 + 0.4) + 0.4 * np.cos(5.0 * phi1), 4.8, 7.2)
    hw1_r = np.clip(6.0 - 0.6 * np.sin(2.0 * phi1 - 0.3) + 0.5 * np.cos(4.0 * phi1 + 0.8), 4.8, 7.2)

    # Match Branch 1 half-widths at both junctions so outer walls transition with zero notch
    t2 = s2 / max(len2, 1e-6)
    base2_l = (1.0 - t2) * hw1_l[fork_idx] + t2 * hw1_l[merge_idx]
    base2_r = (1.0 - t2) * hw1_r[fork_idx] + t2 * hw1_r[merge_idx]
    phi2 = np.pi * t2
    hw2_l = np.clip(base2_l + 0.9 * np.sin(2.0 * phi2) * np.sin(phi2), 4.8, 7.2)
    hw2_r = np.clip(base2_r - 0.7 * np.sin(2.0 * phi2) * np.sin(phi2) + 0.5 * np.sin(phi2), 4.8, 7.2)

    branches = [
        {
            "name": "primary_long",
            "waypoints": wp1,
            "hw_left": hw1_l,
            "hw_right": hw1_r,
            "periodic": True,
        },
        {
            "name": "east_shortcut",
            "waypoints": wp2,
            "hw_left": hw2_l,
            "hw_right": hw2_r,
            "periodic": False,
        },
    ]

    wall_polylines = compile_multi_branch_walls(branches, grid_res=0.20, simplify_tol=0.03)

    if add_obstacles:
        obs_list = []

        def _place_obs(pts, nrms, s_arr, s_target, frac_offset, radius, hw_l, hw_r):
            idx = int(np.argmin(np.abs(s_arr - s_target)))
            lat_limit = hw_l[idx] if frac_offset >= 0.0 else hw_r[idx]
            lat = frac_offset * max(0.0, lat_limit - radius)
            cx = float(pts[idx, 0] + lat * nrms[idx, 0])
            cy = float(pts[idx, 1] + lat * nrms[idx, 1])
            obs_list.append([cx, cy, float(radius)])

        # 1. Bottom straightaway past start (left of centerline)
        _place_obs(wp1, nrm1, s1, 76.0, 0.72, 1.7, hw1_l, hw1_r)
        # 2. Lower-infield wave (off-center toward outer/left side)
        _place_obs(wp1, nrm1, s1, 198.0, 0.75, 1.8, hw1_l, hw1_r)
        # 3. Upper-infield wave (off-center toward right side)
        _place_obs(wp1, nrm1, s1, 326.0, -0.75, 1.8, hw1_l, hw1_r)
        # 4. Top arched wave (off-center toward right/outer side)
        _place_obs(wp1, nrm1, s1, 456.0, -0.78, 1.9, hw1_l, hw1_r)
        # 5. East curved shortcut (off-center toward right/outer side)
        _place_obs(wp2, nrm2, s2, 0.50 * len2, -0.75, 1.7, hw2_l, hw2_r)

        obstacles = np.array(obs_list, dtype=np.float64)
    else:
        obstacles = np.zeros((0, 3), dtype=np.float64)

    # Bottom straight starts near x ~ 16; start_s ~ 32 places car around x ~ 48, y = 0.0 heading East
    return {
        "waypoints": wp1,
        "periodic": True,
        "hw_left": hw1_l,
        "hw_right": hw1_r,
        "obstacles": obstacles,
        "start_s": 32.0,
        "start_lat_offset": 0.0,
        "branches": branches,
        "wall_polylines": wall_polylines,
    }


def build_track(cfg: SimConfig) -> dict:
    if cfg.track_type == "forked_track":
        return generate_forked_track(add_obstacles=cfg.add_obstacles)
    if cfg.track_type == "simple_forked_track":
        return generate_simple_forked_track(add_obstacles=cfg.add_obstacles)
    if cfg.track_type == "wide_circuit":
        return generate_wide_circuit(add_obstacles=cfg.add_obstacles)
    if cfg.track_type == "blind_loop":
        return generate_blind_loop(cfg)
    if cfg.track_type == "dead_end":
        return generate_dead_end(cfg)
    if cfg.track_type == "rectangle":
        return generate_rectangle(cfg)
    if cfg.track_type == "figure8":
        return generate_figure8(cfg)
    raise ValueError(f"Unknown track_type: {cfg.track_type!r}")


def track_wall_points(track: dict) -> np.ndarray:
    """Returns stacked (N, 2) wall vertex coordinates across `wall_polylines` or `left`/`right`."""
    polys = track.get("wall_polylines")
    if polys:
        return np.vstack(polys)
    return np.vstack([track["left"], track["right"]])


def build_wall_segments(track: dict) -> tuple[np.ndarray, np.ndarray]:
    """Builds (P, Q) endpoint arrays for all corridor wall segments (polylines or left/right ribbons)."""
    polys = track.get("wall_polylines")
    if polys:
        p_list = []
        q_list = []
        for poly in polys:
            arr = np.asarray(poly, dtype=np.float64)
            if len(arr) >= 2:
                p_list.append(arr[:-1])
                q_list.append(arr[1:])
        if p_list:
            return np.vstack(p_list), np.vstack(q_list)

    left, right = track["left"], track["right"]
    p_list = [left[:-1], right[:-1]]
    q_list = [left[1:], right[1:]]
    if not track["periodic"]:
        p_list.append(np.array([left[0], left[-1]]))
        q_list.append(np.array([right[0], right[-1]]))
    return np.vstack(p_list), np.vstack(q_list)


# --- 2D LiDAR Sensor (Wall Segments + Circular Obstacles) ---

class LidarSensor:
    """
    Vectorized 2D LiDAR raycaster against corridor wall segments and circular obstacles.
    Casts `lidar_n_rays` over `lidar_fov_deg` with optional per-ray random angular
    phase jitter within each angular bin for automatic antialiasing.
    """

    def __init__(
        self,
        cfg: SimConfig,
        wall_P: np.ndarray,
        wall_Q: np.ndarray,
        obstacles: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.wall_P = np.asarray(wall_P, dtype=np.float64)
        self.wall_Q = np.asarray(wall_Q, dtype=np.float64)
        self.wall_S = self.wall_Q - self.wall_P
        if obstacles is None or len(obstacles) == 0:
            self.obstacles = np.zeros((0, 3), dtype=np.float64)
        else:
            self.obstacles = np.asarray(obstacles, dtype=np.float64).reshape(-1, 3)

        self.n_rays = cfg.lidar_n_rays
        fov_rad = np.deg2rad(cfg.lidar_fov_deg)
        self.d_theta = fov_rad / self.n_rays
        self.base_angles = np.linspace(
            -0.5 * fov_rad + 0.5 * self.d_theta,
            0.5 * fov_rad - 0.5 * self.d_theta,
            self.n_rays,
            dtype=np.float64,
        )
        self._rng = np.random.default_rng(cfg.lidar_seed)

    def sensor_origin(self, x: float, y: float, psi: float) -> np.ndarray:
        return np.array([
            x + self.cfg.lidar_mount_offset * np.cos(psi),
            y + self.cfg.lidar_mount_offset * np.sin(psi),
        ], dtype=np.float64)

    def scan(self, x: float, y: float, psi: float, tick: int | None = None) -> dict[str, np.ndarray]:
        origin = self.sensor_origin(x, y, psi)

        if self.cfg.lidar_ray_jitter:
            if self.cfg.lidar_seed is not None and tick is not None:
                rng = np.random.default_rng(self.cfg.lidar_seed + int(tick))
            else:
                rng = self._rng
            jitter = rng.uniform(-0.5 * self.d_theta, 0.5 * self.d_theta, size=self.n_rays)
        else:
            jitter = 0.0

        angles = psi + self.base_angles + jitter
        dx = np.cos(angles)
        dy = np.sin(angles)
        max_range = self.cfg.lidar_range

        # 1. Ray vs. wall segments
        qp = self.wall_P - origin
        rxs = dx[:, None] * self.wall_S[None, :, 1] - dy[:, None] * self.wall_S[None, :, 0]
        valid = np.abs(rxs) > 1e-10
        safe_rxs = np.where(valid, rxs, 1.0)

        qp_x_s = qp[:, 0] * self.wall_S[:, 1] - qp[:, 1] * self.wall_S[:, 0]
        qp_x_r = qp[None, :, 0] * dy[:, None] - qp[None, :, 1] * dx[:, None]

        t = qp_x_s[None, :] / safe_rxs
        u = qp_x_r / safe_rxs
        hit_mask = valid & (t > 1e-6) & (t <= max_range) & (u >= 0.0) & (u <= 1.0)
        min_t = np.min(np.where(hit_mask, t, np.inf), axis=1)

        # 2. Ray vs. circular obstacles: |origin + t*d - c|^2 = r^2
        if self.obstacles.shape[0] > 0:
            oc_x = origin[0] - self.obstacles[:, 0]  # (K,)
            oc_y = origin[1] - self.obstacles[:, 1]  # (K,)
            r_obs = self.obstacles[:, 2]             # (K,)
            b = dx[:, None] * oc_x[None, :] + dy[:, None] * oc_y[None, :]
            c_term = (oc_x * oc_x + oc_y * oc_y - r_obs * r_obs)[None, :]
            disc = b * b - c_term
            has_hit = disc >= 0.0
            sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
            t1 = -b - sqrt_disc
            t2 = -b + sqrt_disc
            t_circ = np.where(t1 > 1e-6, t1, np.where(t2 > 1e-6, t2, np.inf))
            t_circ = np.where(has_hit & (t_circ <= max_range), t_circ, np.inf)
            min_t = np.minimum(min_t, np.min(t_circ, axis=1))

        hits = np.isfinite(min_t)
        ranges = np.where(hits, min_t, max_range)
        endpoints = np.column_stack([origin[0] + ranges * dx, origin[1] + ranges * dy])

        return {
            "origin": origin,
            "angles": angles,
            "ranges": ranges,
            "hits": hits,
            "endpoints": endpoints,
        }


# --- Raw Log-Odds Occupancy Grid (Stage 7: Conservative Geometric Wedge Rasterization) ---

class OccupancyGrid:
    """
    Raw (uninflated) 2D log-odds occupancy grid under a static-world assumption with
    clamped log-odds and Stage 7 conservative geometric LiDAR wedge rasterization.
    Cell (iy, ix) covers [x_min + ix*res, x_min + (ix+1)*res) x [y_min + iy*res, y_min + (iy+1)*res).
    """

    def __init__(self, cfg: SimConfig, x_min: float, y_min: float, width: int, height: int):
        self.cfg = cfg
        self.res = cfg.grid_res
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.width = int(width)
        self.height = int(height)
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)

        self._ray_step = 0.5 * self.res
        self._ray_dists = np.arange(0.0, cfg.lidar_range + 1e-9, self._ray_step, dtype=np.float64)

        # Stage 7 wedge interior sampling: chord width <= d_min, so at 0.5*res spacing
        # we only need n_sub = ceil(d_min / (0.5 * res)) interior chord fractions.
        n_sub = max(2, int(np.ceil(cfg.lidar_wedge_d_min / (0.5 * self.res))))
        self._wedge_lambdas = np.linspace(1.0 / n_sub, 1.0 - 1.0 / n_sub, n_sub - 1, dtype=np.float64)
        self._wedge_dists = np.arange(0.0, cfg.lidar_range + 1e-9, 0.75 * self.res, dtype=np.float64)

    @classmethod
    def from_track(cls, cfg: SimConfig, track: dict) -> "OccupancyGrid":
        all_walls = track_wall_points(track)
        res = cfg.grid_res
        pad = cfg.grid_pad
        x_min = np.floor((all_walls[:, 0].min() - pad) / res) * res
        y_min = np.floor((all_walls[:, 1].min() - pad) / res) * res
        x_max = np.ceil((all_walls[:, 0].max() + pad) / res) * res
        y_max = np.ceil((all_walls[:, 1].max() + pad) / res) * res
        width = int(round((x_max - x_min) / res))
        height = int(round((y_max - y_min) / res))
        return cls(cfg, x_min, y_min, width, height)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        return (
            self.x_min,
            self.x_min + self.width * self.res,
            self.y_min,
            self.y_min + self.height * self.res,
        )

    def reset(self) -> None:
        self.log_odds.fill(0.0)

    def world_to_grid(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix = np.floor((x - self.x_min) / self.res).astype(np.int32)
        iy = np.floor((y - self.y_min) / self.res).astype(np.int32)
        return ix, iy

    def mark_footprint_free(self, x: float, y: float, psi: float) -> None:
        """Marks cells inside the car's initial 3-circle footprint as confirmed free."""
        c, s = np.cos(psi), np.sin(psi)
        r = self.cfg.circle_radius
        r_sq = r * r
        for d_off in self.cfg.circle_offsets:
            cx = x + d_off * c
            cy = y + d_off * s
            ix0 = max(0, int(np.floor((cx - r - self.x_min) / self.res)))
            ix1 = min(self.width - 1, int(np.floor((cx + r - self.x_min) / self.res)))
            iy0 = max(0, int(np.floor((cy - r - self.y_min) / self.res)))
            iy1 = min(self.height - 1, int(np.floor((cy + r - self.y_min) / self.res)))
            if ix0 > ix1 or iy0 > iy1:
                continue
            xs = self.x_min + (np.arange(ix0, ix1 + 1) + 0.5) * self.res
            ys = self.y_min + (np.arange(iy0, iy1 + 1) + 0.5) * self.res
            inside = (xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2 <= r_sq
            sub = self.log_odds[iy0 : iy1 + 1, ix0 : ix1 + 1]
            sub[inside] = np.minimum(sub[inside], self.cfg.log_odds_free)

    def update(self, origin: np.ndarray, endpoints: np.ndarray, hits: np.ndarray) -> None:
        """
        Updates log-odds from a single LiDAR scan using:
        1. Primary ray traversal up to `ranges - 0.75 * res` (deduplicated per cell).
        2. Stage 7 conservative geometric wedge rasterization between adjacent sorted rays,
           capped by r_wedge = min(r_i - pad, r_{i+1} - pad, d_min / d_alpha_i).
        No morphological closing is ever performed.
        """
        ox, oy = float(origin[0]), float(origin[1])
        vec = endpoints - origin[None, :]
        ranges = np.hypot(vec[:, 0], vec[:, 1])
        valid_ray = ranges > 1e-6
        if not np.any(valid_ray):
            return

        safe_ranges = np.where(valid_ray, ranges, 1.0)
        ux = np.where(valid_ray, vec[:, 0] / safe_ranges, 0.0)
        uy = np.where(valid_ray, vec[:, 1] / safe_ranges, 0.0)

        # 1. Primary ray free cells
        free_limit = np.where(hits, np.maximum(0.0, ranges - 0.75 * self.res), ranges)
        sample_mask = valid_ray[:, None] & (self._ray_dists[None, :] < free_limit[:, None])

        free_parts = []
        ray_idx, dist_idx = np.nonzero(sample_mask)
        if ray_idx.size > 0:
            d_vals = self._ray_dists[dist_idx]
            fx = ox + d_vals * ux[ray_idx]
            fy = oy + d_vals * uy[ray_idx]
            ix_f, iy_f = self.world_to_grid(fx, fy)
            in_b = (ix_f >= 0) & (ix_f < self.width) & (iy_f >= 0) & (iy_f < self.height)
            if np.any(in_b):
                free_parts.append(iy_f[in_b].astype(np.int64) * self.width + ix_f[in_b])

        # 2. Conservative geometric wedge interior cells between adjacent rays
        if len(ranges) >= 2 and self.cfg.lidar_wedge_d_min > 0.0:
            cross = ux[:-1] * uy[1:] - uy[:-1] * ux[1:]
            dot = ux[:-1] * ux[1:] + uy[:-1] * uy[1:]
            d_alpha = np.arctan2(cross, dot)
            # Only adjacent rays in the forward-sorted fan (never across rear FOV gap)
            max_da = np.deg2rad(max(4.0, 2.5 * self.cfg.lidar_fov_deg / max(self.cfg.lidar_n_rays, 1)))
            valid_wedge = valid_ray[:-1] & valid_ray[1:] & (d_alpha > 1e-6) & (d_alpha <= max_da)

            if np.any(valid_wedge):
                pad = self.cfg.lidar_wedge_pad_cells * self.res
                r_cap_ang = self.cfg.lidar_wedge_d_min / np.maximum(d_alpha, 1e-6)
                r_wedge = np.minimum(np.minimum(ranges[:-1] - pad, ranges[1:] - pad), r_cap_ang)
                r_wedge = np.where(valid_wedge, np.maximum(0.0, r_wedge), 0.0)

                # Only fill interior chords where adjacent ray separation exceeds 0.5 * grid_res
                min_fill_r = (0.5 * self.res) / np.maximum(d_alpha, 1e-6)
                w_mask = (
                    (self._wedge_dists[None, :] >= min_fill_r[:, None])
                    & (self._wedge_dists[None, :] < r_wedge[:, None])
                )
                w_idx, wd_idx = np.nonzero(w_mask)
                if w_idx.size > 0:
                    dw = self._wedge_dists[wd_idx]  # (K,)
                    ux0 = ux[w_idx]
                    uy0 = uy[w_idx]
                    ux1 = ux[w_idx + 1]
                    uy1 = uy[w_idx + 1]
                    lam = self._wedge_lambdas[:, None]  # (L, 1)
                    # Points strictly on straight chord inside triangle (O, A_i, B_i)
                    wx = ox + dw[None, :] * ((1.0 - lam) * ux0[None, :] + lam * ux1[None, :])
                    wy = oy + dw[None, :] * ((1.0 - lam) * uy0[None, :] + lam * uy1[None, :])
                    ix_w, iy_w = self.world_to_grid(wx.ravel(), wy.ravel())
                    in_bw = (ix_w >= 0) & (ix_w < self.width) & (iy_w >= 0) & (iy_w < self.height)
                    if np.any(in_bw):
                        free_parts.append(iy_w[in_bw].astype(np.int64) * self.width + ix_w[in_bw])

        if free_parts:
            free_flat = np.unique(np.concatenate(free_parts))
        else:
            free_flat = np.empty(0, dtype=np.int64)

        occ_flat = np.empty(0, dtype=np.int64)
        if np.any(hits):
            hx = endpoints[hits, 0]
            hy = endpoints[hits, 1]
            ix_o, iy_o = self.world_to_grid(hx, hy)
            in_b = (ix_o >= 0) & (ix_o < self.width) & (iy_o >= 0) & (iy_o < self.height)
            if np.any(in_b):
                occ_flat = np.unique(iy_o[in_b].astype(np.int64) * self.width + ix_o[in_b])

        if free_flat.size > 0 and occ_flat.size > 0:
            free_flat = np.setdiff1d(free_flat, occ_flat, assume_unique=True)

        flat_grid = self.log_odds.ravel()
        if free_flat.size > 0:
            flat_grid[free_flat] += self.cfg.log_odds_free
        if occ_flat.size > 0:
            flat_grid[occ_flat] += self.cfg.log_odds_occ

        np.clip(self.log_odds, self.cfg.log_odds_min, self.cfg.log_odds_max, out=self.log_odds)

    def update_from_polar(
        self,
        origin: np.ndarray,
        angles: np.ndarray,
        ranges: np.ndarray,
        hits: np.ndarray,
    ) -> None:
        """Convenience updater for replaying saved polar LiDAR scans."""
        endpoints = np.column_stack([
            origin[0] + ranges * np.cos(angles),
            origin[1] + ranges * np.sin(angles),
        ])
        self.update(origin, endpoints, hits)

    def is_free(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vectorized check whether world coordinates (x, y) lie in confirmed FREE cells."""
        ix, iy = self.world_to_grid(x, y)
        in_b = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        ix_c = np.clip(ix, 0, self.width - 1)
        iy_c = np.clip(iy, 0, self.height - 1)
        return in_b & (self.log_odds[iy_c, ix_c] <= self.cfg.log_odds_free_thresh)

    def is_occupied(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vectorized check whether world coordinates (x, y) lie in confirmed OCCUPIED cells."""
        ix, iy = self.world_to_grid(x, y)
        in_b = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        ix_c = np.clip(ix, 0, self.width - 1)
        iy_c = np.clip(iy, 0, self.height - 1)
        return in_b & (self.log_odds[iy_c, ix_c] >= self.cfg.log_odds_occ_thresh)

    def mapped_areas(self) -> tuple[float, float]:
        """Returns (confirmed_free_area_m2, confirmed_occ_area_m2)."""
        cell_area = self.res * self.res
        n_free = int(np.sum(self.log_odds <= self.cfg.log_odds_free_thresh))
        n_occ = int(np.sum(self.log_odds >= self.cfg.log_odds_occ_thresh))
        return n_free * cell_area, n_occ * cell_area

    def compute_spline_frontier(self, theta: float, spline) -> tuple[float, np.ndarray]:
        """
        Walks forward along `spline` from `theta` and checks a footprint-wide lateral band
        (without baking inflation into the raw grid). Stops at the first cell that is not
        confirmed FREE (either UNKNOWN or OCCUPIED).
        """
        xr0, yr0, _, _, _ = spline.eval_point(theta)
        max_s = (
            self.cfg.frontier_scan_max
            if spline.periodic
            else min(self.cfg.frontier_scan_max, max(0.0, spline.length - theta))
        )
        if max_s <= 1e-6:
            return theta, np.array([xr0, yr0], dtype=np.float64)

        ds = self.res
        s_start = min(self.cfg.lidar_mount_offset, max_s)
        s_samples = np.arange(s_start, max_s + 1e-9, ds)
        if s_samples.size == 0 or s_samples[-1] < max_s - 1e-6:
            s_samples = np.append(s_samples, max_s)

        s_query = theta + s_samples
        if spline.periodic:
            s_mod = np.mod(s_query, spline.length)
            s_lut = np.append(spline._s_lut, spline.length)
            x_lut = np.append(spline._x_lut, spline._x_lut[0])
            y_lut = np.append(spline._y_lut, spline._y_lut[0])
            tx_lut = np.append(spline._tx_lut, spline._tx_lut[0])
            ty_lut = np.append(spline._ty_lut, spline._ty_lut[0])
        else:
            s_mod = np.clip(s_query, 0.0, spline.length)
            s_lut = spline._s_lut
            x_lut = spline._x_lut
            y_lut = spline._y_lut
            tx_lut = spline._tx_lut
            ty_lut = spline._ty_lut

        xc = np.interp(s_mod, s_lut, x_lut)
        yc = np.interp(s_mod, s_lut, y_lut)
        tx = np.interp(s_mod, s_lut, tx_lut)
        ty = np.interp(s_mod, s_lut, ty_lut)
        t_norm = np.hypot(tx, ty) + 1e-12
        nx = -ty / t_norm
        ny = tx / t_norm

        band_hw = self.cfg.circle_radius + self.cfg.wall_hard_pad
        n_lat = int(np.ceil(2.0 * band_hw / (0.5 * self.res))) + 1
        lat_offsets = np.linspace(-band_hw, band_hw, n_lat)

        px = xc[:, None] + nx[:, None] * lat_offsets[None, :]
        py = yc[:, None] + ny[:, None] * lat_offsets[None, :]
        cell_free = self.is_free(px, py)
        band_free = np.all(cell_free, axis=1)

        if np.all(band_free):
            best_idx = len(s_samples) - 1
            return theta + float(s_samples[best_idx]), np.array([xc[best_idx], yc[best_idx]])

        first_blocked = int(np.argmax(~band_free))
        if first_blocked == 0:
            return theta, np.array([xr0, yr0], dtype=np.float64)

        best_idx = first_blocked - 1
        return theta + float(s_samples[best_idx]), np.array([xc[best_idx], yc[best_idx]])

    def to_rgb(self) -> np.ndarray:
        """
        Renders the log-odds grid as a pure-greyscale (H, W, 3) uint8 RGB image with
        perceptually-spaced luminance discontinuities across both thresholds:
        - Confirmed OCCUPIED (l >= log_odds_occ_thresh): charcoal [0.24] -> pure black [0.00].
        - UNKNOWN (free_thresh < l < occ_thresh):       medium grey [0.56 -> 0.42].
        - Confirmed FREE (l <= log_odds_free_thresh):   light grey [0.74] -> near-white [0.98],
          curved (t ** 0.75) to compensate for logarithmic/sRGB perception in bright shades.
        """
        lo = self.log_odds
        l_min = float(self.cfg.log_odds_min)
        l_max = float(self.cfg.log_odds_max)
        f_th = float(self.cfg.log_odds_free_thresh)
        o_th = float(self.cfg.log_odds_occ_thresh)

        # UNKNOWN band: [0.56 at free_thresh -> 0.42 at occ_thresh]
        span_unk = max(o_th - f_th, 1e-6)
        t_unk = np.clip((lo - f_th) / span_unk, 0.0, 1.0).astype(np.float32)
        gray = 0.56 - 0.14 * t_unk

        # Confirmed FREE band: [0.74 at free_thresh -> 0.98 at log_odds_min] (0.18 jump from 0.56)
        free_mask = lo <= f_th
        if np.any(free_mask):
            span_free = max(f_th - l_min, 1e-6)
            t_free = np.clip((f_th - lo[free_mask]) / span_free, 0.0, 1.0).astype(np.float32)
            gray[free_mask] = 0.74 + 0.24 * np.power(t_free, 0.75)

        # Confirmed OCCUPIED band: [0.24 at occ_thresh -> 0.00 at log_odds_max] (0.18 jump from 0.42)
        occ_mask = lo >= o_th
        if np.any(occ_mask):
            span_occ = max(l_max - o_th, 1e-6)
            t_occ = np.clip((lo[occ_mask] - o_th) / span_occ, 0.0, 1.0).astype(np.float32)
            gray[occ_mask] = 0.24 * (1.0 - t_occ)

        rgb_u8 = np.clip(gray * 255.0, 0.0, 255.0).astype(np.uint8)
        return np.stack([rgb_u8, rgb_u8, rgb_u8], axis=-1)


# --- Stage 7 Bridge Helpers (Move/Extend into planner.py in Stage 8) ---

def _sample_global_spline(spline, s_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized lookup of (x, y, tx, ty) along `spline` with linear endpoint extrapolation."""
    s_vals = np.asarray(s_vals, dtype=np.float64)
    if spline.periodic:
        s_mod = np.mod(s_vals, spline.length)
        s_lut = np.append(spline._s_lut, spline.length)
        x_lut = np.append(spline._x_lut, spline._x_lut[0])
        y_lut = np.append(spline._y_lut, spline._y_lut[0])
        tx_lut = np.append(spline._tx_lut, spline._tx_lut[0])
        ty_lut = np.append(spline._ty_lut, spline._ty_lut[0])
        x = np.interp(s_mod, s_lut, x_lut)
        y = np.interp(s_mod, s_lut, y_lut)
        tx = np.interp(s_mod, s_lut, tx_lut)
        ty = np.interp(s_mod, s_lut, ty_lut)
        nrm = np.hypot(tx, ty) + 1e-12
        return x, y, tx / nrm, ty / nrm

    s_c = np.clip(s_vals, 0.0, spline.length)
    x = np.interp(s_c, spline._s_lut, spline._x_lut)
    y = np.interp(s_c, spline._s_lut, spline._y_lut)
    tx = np.interp(s_c, spline._s_lut, spline._tx_lut)
    ty = np.interp(s_c, spline._s_lut, spline._ty_lut)
    nrm = np.hypot(tx, ty) + 1e-12
    tx, ty = tx / nrm, ty / nrm

    below = s_vals < 0.0
    if np.any(below):
        x[below] = spline._x_lut[0] + s_vals[below] * spline._tx_lut[0]
        y[below] = spline._y_lut[0] + s_vals[below] * spline._ty_lut[0]
        tx[below] = spline._tx_lut[0]
        ty[below] = spline._ty_lut[0]

    above = s_vals > spline.length
    if np.any(above):
        ds_ex = s_vals[above] - spline.length
        x[above] = spline._x_lut[-1] + ds_ex * spline._tx_lut[-1]
        y[above] = spline._y_lut[-1] + ds_ex * spline._ty_lut[-1]
        tx[above] = spline._tx_lut[-1]
        ty[above] = spline._ty_lut[-1]

    return x, y, tx, ty


def build_local_bspline(
    x: float,
    y: float,
    theta: float,
    theta_frontier: float,
    spline,
    occ_grid: OccupancyGrid,
    cfg: SimConfig,
) -> dict:
    """
    Constructs the local M-point uniform cubic B-spline control polygon and applies
    a frontier-frozen minimum-curvature relaxation pass strictly inside confirmed FREE
    space, followed by a dense-sample post-pass clearance check.
    Returns dict with `ctrl_pts` (2, M), `s_start`, `theta_loc0`, `theta_frontier_loc`.
    """
    M = cfg.bspline_n_ctrl
    ds = cfg.bspline_ctrl_ds
    n_back = cfg.bspline_n_back

    # u = (s_glob - s_start) / ds; control point i peaks at u = i - 1
    s_start = theta - n_back * ds
    s_ctrl = s_start + (np.arange(M, dtype=np.float64) - 1.0) * ds
    bx, by, tx, ty = _sample_global_spline(spline, s_ctrl)
    nx, ny = -ty, tx  # unit left normal

    base_pts = np.vstack([bx, by])  # (2, M)
    theta_frontier_loc = max(0.0, theta_frontier - s_start)

    # Freeze anchor points behind/at car and all points whose support reaches theta_frontier
    # Control point i affects u in [i-3, i+1], so freeze i if (i - 3) * ds >= theta_frontier_loc
    # Wait: to guarantee curve at u >= u_frontier is 100% untouched, any point influencing u >= u_frontier
    # satisfies i + 1 > u_frontier -> i >= floor(u_frontier) - 0 -> freeze i >= ceil(u_frontier) - 1.
    # More conservatively: freeze i where (i - 1) * ds >= theta_frontier_loc - 2.0 * ds.
    i_min_free = max(2, n_back + 1)
    u_frontier = theta_frontier_loc / ds
    i_max_free = min(M - 3, int(np.floor(u_frontier)) - 2)

    alpha = np.zeros(M, dtype=np.float64)
    ctrl_pts = base_pts.copy()

    if i_max_free >= i_min_free and cfg.bspline_smooth_iters > 0:
        # Compute confirmed FREE lateral intervals for movable control points
        pad = cfg.circle_radius + cfg.wall_hard_pad + 0.15
        step = 0.5 * occ_grid.res
        max_lat = cfg.sfc_max_lat
        d_probe = np.arange(0.0, max_lat + 1e-9, step, dtype=np.float64)

        lat_min = np.zeros(M, dtype=np.float64)
        lat_max = np.zeros(M, dtype=np.float64)
        movable = np.zeros(M, dtype=bool)

        for i in range(i_min_free, i_max_free + 1):
            px_l = bx[i] + d_probe * nx[i]
            py_l = by[i] + d_probe * ny[i]
            free_l = occ_grid.is_free(px_l, py_l)
            if not free_l[0]:
                continue
            d_l = float(d_probe[int(np.argmax(~free_l)) - 1]) if not np.all(free_l) else max_lat

            px_r = bx[i] - d_probe * nx[i]
            py_r = by[i] - d_probe * ny[i]
            free_r = occ_grid.is_free(px_r, py_r)
            d_r = float(d_probe[int(np.argmax(~free_r)) - 1]) if not np.all(free_r) else max_lat

            hi = d_l - pad
            lo = -(d_r - pad)
            if hi > lo:
                lat_min[i] = lo
                lat_max[i] = hi
                movable[i] = True

        # Gauss-Seidel minimum-curvature (biharmonic) relaxation projected onto [lat_min, lat_max]
        omega = cfg.bspline_smooth_omega
        for _ in range(cfg.bspline_smooth_iters):
            for i in range(i_min_free, i_max_free + 1):
                if not movable[i]:
                    continue
                target = (
                    4.0 * (ctrl_pts[:, i - 1] + ctrl_pts[:, i + 1])
                    - (ctrl_pts[:, i - 2] + ctrl_pts[:, i + 2])
                ) / 6.0
                # Project target onto normal ray from base point
                a_targ = (target[0] - bx[i]) * nx[i] + (target[1] - by[i]) * ny[i]
                a_new = (1.0 - omega) * alpha[i] + omega * a_targ
                a_new = float(np.clip(a_new, lat_min[i], lat_max[i]))
                alpha[i] = a_new
                ctrl_pts[0, i] = bx[i] + a_new * nx[i]
                ctrl_pts[1, i] = by[i] + a_new * ny[i]

        # Post-pass dense-sample clearance check: pull back any control points whose curve grazes non-free
        if np.any(movable):
            u_lo = max(0.0, float(i_min_free - 3))
            u_hi = min(float(M - 3), float(i_max_free + 1))
            n_check = max(8, int(np.ceil((u_hi - u_lo) * 4.0)) + 1)
            u_check = np.linspace(u_lo, u_hi, n_check)
            check_pad = cfg.circle_radius + cfg.wall_hard_pad

            for _ in range(5):
                pos_c, dpos_c, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, u_check)
                tn = np.hypot(dpos_c[0], dpos_c[1]) + 1e-12
                cnx = -dpos_c[1] / tn
                cny = dpos_c[0] / tn
                ok_c = occ_grid.is_free(pos_c[0], pos_c[1])
                ok_l = occ_grid.is_free(pos_c[0] + check_pad * cnx, pos_c[1] + check_pad * cny)
                ok_r = occ_grid.is_free(pos_c[0] - check_pad * cnx, pos_c[1] - check_pad * cny)
                bad = ~(ok_c & ok_l & ok_r)
                if not np.any(bad):
                    break
                bad_u = u_check[bad]
                pulled = False
                for ub in bad_u:
                    j = int(np.floor(ub))
                    for ci in range(max(i_min_free, j), min(i_max_free, j + 3) + 1):
                        if movable[ci] and abs(alpha[ci]) > 1e-4:
                            alpha[ci] *= 0.5
                            ctrl_pts[0, ci] = bx[ci] + alpha[ci] * nx[ci]
                            ctrl_pts[1, ci] = by[ci] + alpha[ci] * ny[ci]
                            pulled = True
                if not pulled:
                    break

    # Project current vehicle position (x, y) onto local B-spline near u = n_back
    u_search = np.linspace(max(0.0, n_back - 2.0), min(float(M - 3), n_back + 2.0), 81)
    p_s, dp_s, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, u_search)
    best = int(np.argmin((p_s[0] - x) ** 2 + (p_s[1] - y) ** 2))
    dp_norm_sq = float(dp_s[0, best] ** 2 + dp_s[1, best] ** 2) + 1e-12
    du = ((x - p_s[0, best]) * dp_s[0, best] + (y - p_s[1, best]) * dp_s[1, best]) / dp_norm_sq
    u0 = float(np.clip(u_search[best] + du, 0.0, float(M - 3)))
    theta_loc0 = u0 * ds

    return {
        "ctrl_pts": ctrl_pts,
        "s_start": s_start,
        "theta_loc0": theta_loc0,
        "theta_frontier_loc": theta_frontier_loc,
    }


def extract_oriented_rectangle_sfcs(
    seed_xy: np.ndarray,
    seed_headings: np.ndarray,
    occ_grid: OccupancyGrid,
    cfg: SimConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts per-knot path-aligned oriented-rectangle Safe Flight Corridors (K_max = 4)
    around `seed_xy` (shape (N, 2)) with headings `seed_headings` (shape (N,)).
    Returns:
      - sfc_Ax:      (K_max, N) unit outward normal x-components
      - sfc_Ay:      (K_max, N) unit outward normal y-components
      - sfc_b:       (K_max, N) half-space offsets (already inset by circle_radius + wall_hard_pad)
      - sfc_corners: (N, 4, 2) world vertices of the obstacle-free rectangles for visualization
    """
    N = seed_xy.shape[0]
    K_max = cfg.sfc_k_max
    sfc_Ax = np.zeros((K_max, N), dtype=np.float64)
    sfc_Ay = np.zeros((K_max, N), dtype=np.float64)
    sfc_b = np.full((K_max, N), 100.0, dtype=np.float64)  # inactive padded faces: 0*x + 0*y <= 100
    sfc_corners = np.full((N, K_max, 2), np.nan, dtype=np.float64)

    res = occ_grid.res
    half_cell = 0.5 * res
    pad_total = cfg.circle_radius + cfg.wall_hard_pad
    pad_with_cell = pad_total + half_cell
    w_core = pad_with_cell + half_cell
    core_fwd_target = cfg.front_reach + half_cell + cfg.sfc_core_fwd_pad
    core_back_target = cfg.back_reach + half_cell + cfg.sfc_core_back_pad
    max_lat = cfg.sfc_max_lat
    max_fwd = cfg.sfc_max_long_fwd
    max_back = cfg.sfc_max_long_back
    search_r = max(max_lat, max_fwd, max_back) + 1.0
    mode = cfg.sfc_expansion_mode
    if mode not in ("three_phase", "alternating"):
        raise ValueError(f"Unknown sfc_expansion_mode '{mode}'. Expected 'three_phase' or 'alternating'.")

    lo_grid = occ_grid.log_odds
    free_thresh = cfg.log_odds_free_thresh
    occ_thresh = cfg.log_odds_occ_thresh

    for k in range(N):
        sx, sy = float(seed_xy[k, 0]), float(seed_xy[k, 1])
        psi = float(seed_headings[k])
        tx, ty = np.cos(psi), np.sin(psi)
        nx, ny = -ty, tx

        # Check if seed itself is in confirmed FREE space; if in UNKNOWN space, fall back to OCCUPIED-only
        seed_free = bool(occ_grid.is_free(np.array([sx]), np.array([sy]))[0])

        ix0 = max(0, int(np.floor((sx - search_r - occ_grid.x_min) / res)))
        ix1 = min(occ_grid.width - 1, int(np.floor((sx + search_r - occ_grid.x_min) / res)))
        iy0 = max(0, int(np.floor((sy - search_r - occ_grid.y_min) / res)))
        iy1 = min(occ_grid.height - 1, int(np.floor((sy + search_r - occ_grid.y_min) / res)))

        sub = lo_grid[iy0 : iy1 + 1, ix0 : ix1 + 1]
        if seed_free:
            blk_mask = sub > free_thresh
            eff_max_lat = max_lat
            eff_max_fwd = max_fwd
            eff_max_back = max_back
        else:
            blk_mask = sub >= occ_thresh
            eff_max_lat = min(max_lat, 5.0)
            eff_max_fwd = min(max_fwd, 6.0)
            eff_max_back = min(max_back, 4.0)

        by_idx, bx_idx = np.nonzero(blk_mask)
        if bx_idx.size > 0:
            wx = occ_grid.x_min + (ix0 + bx_idx + 0.5) * res - sx
            wy = occ_grid.y_min + (iy0 + by_idx + 0.5) * res - sy
            u_blk = wx * tx + wy * ty
            v_blk = wx * nx + wy * ny
        else:
            u_blk = np.empty(0, dtype=np.float64)
            v_blk = np.empty(0, dtype=np.float64)

        # Local frame around seed (sx, sy) aligned with path tangent (tx, ty):
        #   u_lo, u_hi = back / front edges along tangent (tx, ty)
        #   v_lo, v_hi = right / left edges along left normal (nx, ny)
        u_lo, u_hi = -half_cell, half_cell
        v_lo, v_hi = -half_cell, half_cell
        eps = 1e-6

        if mode == "three_phase":
            # Phase 1a: Expand tight lateral core around seed strip
            def _expand_v_hi(limit: float) -> float:
                if u_blk.size == 0:
                    return limit
                hit = (v_blk > v_hi - eps) & (v_blk <= limit) & (u_blk > u_lo + eps) & (u_blk < u_hi - eps)
                return max(v_hi, float(np.min(v_blk[hit]))) if np.any(hit) else limit

            def _expand_v_lo(limit: float) -> float:
                if u_blk.size == 0:
                    return limit
                hit = (v_blk < v_lo + eps) & (v_blk >= limit) & (u_blk > u_lo + eps) & (u_blk < u_hi - eps)
                return min(v_lo, float(np.max(v_blk[hit]))) if np.any(hit) else limit

            def _expand_u_hi(limit: float) -> float:
                if u_blk.size == 0:
                    return limit
                hit = (u_blk > u_hi - eps) & (u_blk <= limit) & (v_blk > v_lo + eps) & (v_blk < v_hi - eps)
                return max(u_hi, float(np.min(u_blk[hit]))) if np.any(hit) else limit

            def _expand_u_lo(limit: float) -> float:
                if u_blk.size == 0:
                    return limit
                hit = (u_blk < u_lo + eps) & (u_blk >= limit) & (v_blk > v_lo + eps) & (v_blk < v_hi - eps)
                return min(u_lo, float(np.max(u_blk[hit]))) if np.any(hit) else limit

            lat_core_cap = min(eff_max_lat, w_core)
            v_hi = _expand_v_hi(lat_core_cap)
            v_lo = _expand_v_lo(-lat_core_cap)
            # If off-center seed hits a wall on one side within w_core, shift allowance to opposite side
            if v_hi < w_core - eps and -v_lo >= w_core - eps:
                v_lo = _expand_v_lo(-min(eff_max_lat, 2.0 * w_core - v_hi))
            elif -v_lo < w_core - eps and v_hi >= w_core - eps:
                v_hi = _expand_v_hi(min(eff_max_lat, 2.0 * w_core + v_lo))

            # Phase 1b: Establish guaranteed longitudinal chassis core inside tight lateral bounds
            u_hi = _expand_u_hi(min(eff_max_fwd, core_fwd_target))
            u_lo = _expand_u_lo(-min(eff_max_back, core_back_target))

            # Phase 2: Maximize lateral clearance across the guaranteed chassis-covering box
            v_hi = _expand_v_hi(eff_max_lat)
            v_lo = _expand_v_lo(-eff_max_lat)

            # Phase 3: Expand remaining longitudinal reach within the maximized lateral bounds
            u_hi = _expand_u_hi(eff_max_fwd)
            u_lo = _expand_u_lo(-eff_max_back)
        else:
            can_u_hi = True
            can_u_lo = True
            can_v_hi = True
            can_v_lo = True

            du_step = 1.0  # [m] forward/backward growth per iteration
            dv_step = 0.5  # [m] lateral growth per iteration (slower so forward reach establishes first)

            while can_u_hi or can_u_lo or can_v_hi or can_v_lo:
                if can_u_hi:
                    u_try = min(eff_max_fwd, u_hi + du_step)
                    if u_blk.size > 0:
                        hit = (u_blk > u_hi - eps) & (u_blk <= u_try) & (v_blk > v_lo + eps) & (v_blk < v_hi - eps)
                        if np.any(hit):
                            u_hi = max(u_hi, float(np.min(u_blk[hit])))
                            can_u_hi = False
                        else:
                            u_hi = u_try
                    else:
                        u_hi = u_try
                    if u_hi >= eff_max_fwd - eps:
                        can_u_hi = False

                if can_u_lo:
                    u_try = max(-eff_max_back, u_lo - du_step)
                    if u_blk.size > 0:
                        hit = (u_blk < u_lo + eps) & (u_blk >= u_try) & (v_blk > v_lo + eps) & (v_blk < v_hi - eps)
                        if np.any(hit):
                            u_lo = min(u_lo, float(np.max(u_blk[hit])))
                            can_u_lo = False
                        else:
                            u_lo = u_try
                    else:
                        u_lo = u_try
                    if u_lo <= -eff_max_back + eps:
                        can_u_lo = False

                if can_v_hi:
                    v_try = min(eff_max_lat, v_hi + dv_step)
                    if u_blk.size > 0:
                        hit = (v_blk > v_hi - eps) & (v_blk <= v_try) & (u_blk > u_lo + eps) & (u_blk < u_hi - eps)
                        if np.any(hit):
                            v_hi = max(v_hi, float(np.min(v_blk[hit])))
                            can_v_hi = False
                        else:
                            v_hi = v_try
                    else:
                        v_hi = v_try
                    if v_hi >= eff_max_lat - eps:
                        can_v_hi = False

                if can_v_lo:
                    v_try = max(-eff_max_lat, v_lo - dv_step)
                    if u_blk.size > 0:
                        hit = (v_blk < v_lo + eps) & (v_blk >= v_try) & (u_blk > u_lo + eps) & (u_blk < u_hi - eps)
                        if np.any(hit):
                            v_lo = min(v_lo, float(np.max(v_blk[hit])))
                            can_v_lo = False
                        else:
                            v_lo = v_try
                    else:
                        v_lo = v_try
                    if v_lo <= -eff_max_lat + eps:
                        can_v_lo = False

        # Trim lateral edges (v_lo = right wall, v_hi = left wall) slightly inward by 0.5*res
        # to keep a clean margin away from jagged occupancy-grid wall pixels.
        if (v_hi - v_lo) > res:
            v_hi -= half_cell
            v_lo += half_cell

        # Record unshrunk obstacle-free rectangle corners for visualization
        corners_local = np.array([
            [u_lo, v_lo],
            [u_hi, v_lo],
            [u_hi, v_hi],
            [u_lo, v_hi],
        ], dtype=np.float64)
        sfc_corners[k, :4, 0] = sx + corners_local[:, 0] * tx + corners_local[:, 1] * nx
        sfc_corners[k, :4, 1] = sy + corners_local[:, 0] * ty + corners_local[:, 1] * ny

        # Inset all 4 faces by 3-circle radius + wall_hard_pad + half-cell
        u_hi_in = u_hi - pad_with_cell
        u_lo_in = u_lo + pad_with_cell
        if u_hi_in < u_lo_in:
            mid_u = 0.5 * (u_hi_in + u_lo_in)
            u_hi_in = u_lo_in = mid_u

        v_hi_in = v_hi - pad_with_cell
        v_lo_in = v_lo + pad_with_cell
        if v_hi_in < v_lo_in:
            mid_v = 0.5 * (v_hi_in + v_lo_in)
            v_hi_in = v_lo_in = mid_v

        # Convert to 4 world-frame linear half-spaces: a_i^T p <= b_i
        # 0: +t (front), 1: -t (back), 2: +n (left), 3: -n (right)
        sfc_Ax[0, k], sfc_Ay[0, k], sfc_b[0, k] = tx, ty, sx * tx + sy * ty + u_hi_in
        sfc_Ax[1, k], sfc_Ay[1, k], sfc_b[1, k] = -tx, -ty, -(sx * tx + sy * ty) - u_lo_in
        sfc_Ax[2, k], sfc_Ay[2, k], sfc_b[2, k] = nx, ny, sx * nx + sy * ny + v_hi_in
        sfc_Ax[3, k], sfc_Ay[3, k], sfc_b[3, k] = -nx, -ny, -(sx * nx + sy * ny) - v_lo_in

    return sfc_Ax, sfc_Ay, sfc_b, sfc_corners


def _clip_convex_polygon_halfspace(
    verts: np.ndarray,
    ax: float,
    ay: float,
    b: float,
    eps: float = 1e-9,
) -> np.ndarray:
    """Sutherland-Hodgman clip of a CCW convex polygon (V, 2) against ax*x + ay*y <= b."""
    n = verts.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    vals = verts[:, 0] * ax + verts[:, 1] * ay - b
    if np.all(vals <= eps):
        return verts
    if np.all(vals >= -eps):
        return np.empty((0, 2), dtype=np.float64)

    out = []
    for i in range(n):
        j = (i + 1) % n
        pi, pj = verts[i], verts[j]
        vi, vj = float(vals[i]), float(vals[j])
        in_i = vi <= eps
        in_j = vj <= eps
        if in_i:
            out.append(pi)
        if in_i != in_j:
            denom = vi - vj
            if abs(denom) > 1e-12:
                t = vi / denom
                t = float(np.clip(t, 0.0, 1.0))
                out.append(pi + t * (pj - pi))

    if len(out) < 3:
        return np.empty((0, 2), dtype=np.float64)

    # Remove consecutive near-duplicate vertices
    cleaned = [out[0]]
    for pt in out[1:]:
        if np.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-7:
            cleaned.append(pt)
    if len(cleaned) >= 2 and np.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-7:
        cleaned.pop()
    if len(cleaned) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(cleaned, dtype=np.float64)


def _prune_convex_polygon_vertices(verts: np.ndarray, k_max: int) -> np.ndarray:
    """
    Reduces a CCW convex polygon to at most `k_max` vertices by iteratively removing the
    vertex whose deletion discards the smallest triangle area. Because the resulting edge
    is a chord of a convex polygon, the result is a strict inner convex subset.
    """
    cur = np.asarray(verts, dtype=np.float64)
    while cur.shape[0] > k_max:
        n = cur.shape[0]
        prev_v = np.roll(cur, 1, axis=0)
        next_v = np.roll(cur, -1, axis=0)
        d1 = cur - prev_v
        d2 = next_v - prev_v
        areas = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        drop_idx = int(np.argmin(areas))
        cur = np.delete(cur, drop_idx, axis=0)
    return cur


def _nudge_point_laterally_to_free(
    pt: np.ndarray,
    nx: float,
    ny: float,
    occ_grid: OccupancyGrid,
    max_lat: float,
    pad_pref: float,
) -> tuple[np.ndarray, bool]:
    """
    If `pt` is not in confirmed FREE space, probes strictly along the lateral normal
    `+-(nx, ny)` to find the nearest confirmed FREE point (preferring a spot where
    `pt +- 0.5*pad_pref` is also FREE if available).
    """
    p_arr = np.asarray(pt, dtype=np.float64)
    if bool(occ_grid.is_free(np.array([p_arr[0]]), np.array([p_arr[1]]))[0]):
        return p_arr, True

    step = 0.5 * occ_grid.res
    n_steps = int(np.floor(max_lat / step))
    if n_steps <= 0:
        return p_arr, False

    offs = np.arange(1, n_steps + 1, dtype=np.float64) * step
    half_pad = 0.5 * pad_pref

    first_free = None
    for d in offs:
        for sign in (1.0, -1.0):
            cand_x = p_arr[0] + sign * d * nx
            cand_y = p_arr[1] + sign * d * ny
            if bool(occ_grid.is_free(np.array([cand_x]), np.array([cand_y]))[0]):
                if first_free is None:
                    first_free = np.array([cand_x, cand_y], dtype=np.float64)
                if half_pad <= 1e-6:
                    return first_free, True
                l_ok = bool(occ_grid.is_free(np.array([cand_x + half_pad * nx]), np.array([cand_y + half_pad * ny]))[0])
                r_ok = bool(occ_grid.is_free(np.array([cand_x - half_pad * nx]), np.array([cand_y - half_pad * ny]))[0])
                if l_ok and r_ok:
                    return np.array([cand_x, cand_y], dtype=np.float64), True

    if first_free is not None:
        return first_free, True
    return p_arr, False


def extract_spline_indexed_polygon_sfcs(
    ctrl_pts: np.ndarray,
    s_start_loc: float,
    s_end_loc: float,
    occ_grid: OccupancyGrid,
    cfg: SimConfig,
) -> list[dict]:
    """
    Extracts a shared spline-indexed sequence of convex polygons (<= `cfg.sfc_k_max` faces)
    using iterative tangent half-space clipping (DecompUtil / Liu et al. style) seeded on
    consecutive spline segments spaced by `cfg.sfc_station_ds`.

    Each returned dict contains:
      - `s_mid`: float local arc-length midpoint of the station segment
      - `Ax`, `Ay`, `b`: (K_max,) world-frame inset half-space arrays (`Ax*x + Ay*y <= b`)
      - `n_faces`: int active face count
      - `verts`: (K_max, 2) world-frame CCW outer polygon vertices (NaN-padded) for visualization
    """
    L_loc = cfg.bspline_active_length
    s0_all = float(np.clip(s_start_loc, 0.0, L_loc))
    s1_all = float(np.clip(s_end_loc, s0_all + 0.5, L_loc))
    if s1_all <= s0_all + 1e-6:
        s0_all = max(0.0, L_loc - 1.0)
        s1_all = L_loc

    ds_station = max(1.0, float(cfg.sfc_station_ds))
    n_segs = max(1, int(np.ceil((s1_all - s0_all) / ds_station)))
    s_edges = np.linspace(s0_all, s1_all, n_segs + 1)

    pos_edges, dpos_edges, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, s_edges / cfg.bspline_ctrl_ds)

    res = occ_grid.res
    half_cell = 0.5 * res
    pad_total = cfg.circle_radius + cfg.wall_hard_pad
    pad_with_cell = pad_total + half_cell
    max_lat = float(cfg.sfc_max_lat)
    long_pad = float(cfg.sfc_poly_long_pad)
    K_max = int(cfg.sfc_k_max)

    lo_grid = occ_grid.log_odds
    free_thresh = cfg.log_odds_free_thresh
    occ_thresh = cfg.log_odds_occ_thresh

    poly_seq: list[dict] = []
    for m in range(n_segs):
        p0 = pos_edges[:, m].astype(np.float64).copy()
        p1 = pos_edges[:, m + 1].astype(np.float64).copy()
        seg_vec = p1 - p0
        seg_len = float(np.hypot(seg_vec[0], seg_vec[1]))
        if seg_len > 1e-6:
            tx, ty = seg_vec[0] / seg_len, seg_vec[1] / seg_len
        else:
            d0 = dpos_edges[:, m]
            dn = float(np.hypot(d0[0], d0[1])) + 1e-12
            tx, ty = float(d0[0] / dn), float(d0[1] / dn)
        nx, ny = -ty, tx

        # Nudge station endpoints strictly laterally into confirmed FREE space if blocked
        p0, free0 = _nudge_point_laterally_to_free(p0, nx, ny, occ_grid, max_lat, pad_total)
        p1, free1 = _nudge_point_laterally_to_free(p1, nx, ny, occ_grid, max_lat, pad_total)

        # Handle segments inside / straddling the UNKNOWN frontier
        if free0:
            use_free_only = True
            if not free1:
                dist01 = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                n_chk = max(2, int(np.ceil(dist01 / half_cell)) + 1)
                ts = np.linspace(0.0, 1.0, n_chk)
                mx = p0[0] + ts * (p1[0] - p0[0])
                my = p0[1] + ts * (p1[1] - p0[1])
                ok = occ_grid.is_free(mx, my)
                if not np.all(ok):
                    first_bad = int(np.argmax(~ok))
                    last_good = max(0, first_bad - 1)
                    p1 = np.array([mx[last_good], my[last_good]], dtype=np.float64)
        elif free1:
            use_free_only = True
            dist01 = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            n_chk = max(2, int(np.ceil(dist01 / half_cell)) + 1)
            ts = np.linspace(0.0, 1.0, n_chk)
            mx = p0[0] + ts * (p1[0] - p0[0])
            my = p0[1] + ts * (p1[1] - p0[1])
            ok = occ_grid.is_free(mx, my)
            first_good = int(np.argmax(ok))
            p0 = np.array([mx[first_good], my[first_good]], dtype=np.float64)
        else:
            use_free_only = False

        if use_free_only:
            eff_max_lat = max_lat
            eff_long_pad = long_pad
        else:
            eff_max_lat = min(max_lat, 5.0)
            eff_long_pad = min(long_pad, 5.0)

        c = 0.5 * (p0 + p1)
        seg_vec = p1 - p0
        seg_len = float(np.hypot(seg_vec[0], seg_vec[1]))
        h = 0.5 * seg_len
        if seg_len > 1e-6:
            tx, ty = seg_vec[0] / seg_len, seg_vec[1] / seg_len
            nx, ny = -ty, tx

        u_lo = -(h + eff_long_pad)
        u_hi = h + eff_long_pad
        v_lo = -eff_max_lat
        v_hi = eff_max_lat

        # World AABB enclosing the rotated local bounding box
        half_w_x = abs(tx) * (h + eff_long_pad) + abs(nx) * eff_max_lat + res
        half_w_y = abs(ty) * (h + eff_long_pad) + abs(ny) * eff_max_lat + res
        ix0 = max(0, int(np.floor((c[0] - half_w_x - occ_grid.x_min) / res)))
        ix1 = min(occ_grid.width - 1, int(np.floor((c[0] + half_w_x - occ_grid.x_min) / res)))
        iy0 = max(0, int(np.floor((c[1] - half_w_y - occ_grid.y_min) / res)))
        iy1 = min(occ_grid.height - 1, int(np.floor((c[1] + half_w_y - occ_grid.y_min) / res)))

        if ix0 <= ix1 and iy0 <= iy1:
            sub = lo_grid[iy0 : iy1 + 1, ix0 : ix1 + 1]
            blk_mask = (sub > free_thresh) if use_free_only else (sub >= occ_thresh)
            by_idx, bx_idx = np.nonzero(blk_mask)
            if bx_idx.size > 0:
                wx = occ_grid.x_min + (ix0 + bx_idx + 0.5) * res - c[0]
                wy = occ_grid.y_min + (iy0 + by_idx + 0.5) * res - c[1]
                u_blk = wx * tx + wy * ty
                v_blk = wx * nx + wy * ny
                in_box = (u_blk >= u_lo) & (u_blk <= u_hi) & (v_blk >= v_lo) & (v_blk <= v_hi)
                u_blk = u_blk[in_box]
                v_blk = v_blk[in_box]
            else:
                u_blk = np.empty(0, dtype=np.float64)
                v_blk = np.empty(0, dtype=np.float64)
        else:
            u_blk = np.empty(0, dtype=np.float64)
            v_blk = np.empty(0, dtype=np.float64)

        # Initial local CCW bounding box around seed segment [-h, +h] x {0}
        verts_loc = np.array([
            [u_lo, v_lo],
            [u_hi, v_lo],
            [u_hi, v_hi],
            [u_lo, v_hi],
        ], dtype=np.float64)

        # Iterative tangent half-space clipping (DecompUtil / Liu et al. style)
        max_clip_iters = 32
        for _ in range(max_clip_iters):
            if u_blk.size == 0:
                break
            u_seg = np.clip(u_blk, -h, h)
            du = u_blk - u_seg
            dv = v_blk
            d2 = du * du + dv * dv
            idx = int(np.argmin(d2))
            if d2[idx] < 1e-10:
                keep = np.ones(u_blk.size, dtype=bool)
                keep[idx] = False
                u_blk = u_blk[keep]
                v_blk = v_blk[keep]
                continue
            dist = float(np.sqrt(d2[idx]))
            ax_l = float(du[idx] / dist)
            ay_l = float(dv[idx] / dist)
            b_l = float(ax_l * u_blk[idx] + ay_l * v_blk[idx])

            clipped = _clip_convex_polygon_halfspace(verts_loc, ax_l, ay_l, b_l)
            if clipped.shape[0] < 3:
                verts_loc = np.empty((0, 2), dtype=np.float64)
                break
            verts_loc = clipped

            keep = (ax_l * u_blk + ay_l * v_blk) < (b_l - 1e-6)
            u_blk = u_blk[keep]
            v_blk = v_blk[keep]

        if verts_loc.shape[0] < 3:
            verts_loc = np.array([
                [-half_cell, -half_cell],
                [half_cell, -half_cell],
                [half_cell, half_cell],
                [-half_cell, half_cell],
            ], dtype=np.float64)

        # Inner-subset vertex pruning to enforce <= K_max faces without obstacle leakage
        verts_loc = _prune_convex_polygon_vertices(verts_loc, K_max)

        # Ensure CCW winding order via signed area
        xs_l, ys_l = verts_loc[:, 0], verts_loc[:, 1]
        signed_area2 = float(np.sum(xs_l * np.roll(ys_l, -1) - np.roll(xs_l, -1) * ys_l))
        if signed_area2 < 0.0:
            verts_loc = verts_loc[::-1].copy()

        # Transform CCW vertices to world coordinates
        verts_w = np.empty_like(verts_loc)
        verts_w[:, 0] = c[0] + verts_loc[:, 0] * tx + verts_loc[:, 1] * nx
        verts_w[:, 1] = c[1] + verts_loc[:, 0] * ty + verts_loc[:, 1] * ny

        # Convert CCW edges into inset world-frame outward half-spaces: a_i^T p <= b_i
        centroid = np.mean(verts_w, axis=0)
        Ax = np.zeros(K_max, dtype=np.float64)
        Ay = np.zeros(K_max, dtype=np.float64)
        b = np.full(K_max, 100.0, dtype=np.float64)
        n_v = verts_w.shape[0]
        n_faces = 0
        for i in range(n_v):
            if n_faces >= K_max:
                break
            v0 = verts_w[i]
            v1 = verts_w[(i + 1) % n_v]
            ex = float(v1[0] - v0[0])
            ey = float(v1[1] - v0[1])
            el = float(np.hypot(ex, ey))
            if el < 1e-9:
                continue
            # Right-hand outward normal for CCW edge
            ax = ey / el
            ay = -ex / el
            b_raw = ax * float(v0[0]) + ay * float(v0[1])
            if ax * float(centroid[0]) + ay * float(centroid[1]) > b_raw:
                ax = -ax
                ay = -ay
                b_raw = -b_raw
            Ax[n_faces] = ax
            Ay[n_faces] = ay
            b[n_faces] = b_raw - pad_with_cell
            n_faces += 1

        verts_padded = np.full((K_max, 2), np.nan, dtype=np.float64)
        verts_padded[:n_v] = verts_w

        poly_seq.append({
            "s_mid": float(0.5 * (s_edges[m] + s_edges[m + 1])),
            "Ax": Ax,
            "Ay": Ay,
            "b": b,
            "n_faces": n_faces,
            "verts": verts_padded,
        })

    return poly_seq


def assign_knots_to_sfcs(
    seed_xy: np.ndarray,
    seed_s: np.ndarray,
    poly_seq: list[dict],
    cfg: SimConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Assigns each knot seed `(seed_xy[k], seed_s[k])` to the best-fitting convex polygon
    from the shared spline-indexed sequence `poly_seq` (maximizing minimum inset face
    margin among nearby stations).
    """
    N = seed_xy.shape[0]
    K_max = int(cfg.sfc_k_max)
    sfc_Ax = np.zeros((K_max, N), dtype=np.float64)
    sfc_Ay = np.zeros((K_max, N), dtype=np.float64)
    sfc_b = np.full((K_max, N), 100.0, dtype=np.float64)
    sfc_corners = np.full((N, K_max, 2), np.nan, dtype=np.float64)

    if not poly_seq:
        return sfc_Ax, sfc_Ay, sfc_b, sfc_corners

    s_mids = np.array([p["s_mid"] for p in poly_seq], dtype=np.float64)
    win_s = max(15.0, 2.5 * float(cfg.sfc_station_ds))

    for k in range(N):
        px, py = float(seed_xy[k, 0]), float(seed_xy[k, 1])
        sk = float(seed_s[k])
        cand_idx = np.nonzero(np.abs(s_mids - sk) <= win_s)[0]
        if cand_idx.size == 0:
            cand_idx = np.arange(len(poly_seq))

        best_key = None
        best_idx = int(cand_idx[0])
        for idx in cand_idx:
            p = poly_seq[int(idx)]
            nf = p["n_faces"]
            if nf == 0:
                min_margin = -1e9
            else:
                margins = p["b"][:nf] - (p["Ax"][:nf] * px + p["Ay"][:nf] * py)
                min_margin = float(np.min(margins))
            ds_dist = float(abs(p["s_mid"] - sk))
            key = (min_margin, -ds_dist)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = int(idx)

        chosen = poly_seq[best_idx]
        sfc_Ax[:, k] = chosen["Ax"]
        sfc_Ay[:, k] = chosen["Ay"]
        sfc_b[:, k] = chosen["b"]
        sfc_corners[k] = chosen["verts"]

    return sfc_Ax, sfc_Ay, sfc_b, sfc_corners


def compute_kamm_vcap(
    ctrl_pts: np.ndarray,
    theta_loc0: float,
    theta_frontier_loc: float,
    cfg: SimConfig,
) -> tuple[np.ndarray, float]:
    """
    Computes the 1D Kamm-aware backward-integrated safe speed envelope v_cap(theta)
    over the local B-spline window [0, L_loc] and returns:
      - vcap_ctrl: (vcap_n_knots,) control points of the 1D uniform cubic B-spline
      - vcap_0:    float safe speed cap evaluated at `theta_loc0`
    """
    L_loc = cfg.bspline_active_length
    ds_ctrl = cfg.bspline_ctrl_ds
    M_v = cfg.vcap_n_knots
    ds_vcap = L_loc / float(M_v - 3)

    # Dense 1D grid over [0, L_loc]
    ds_grid = 0.5
    n_grid = int(np.ceil(L_loc / ds_grid)) + 1
    s_grid = np.linspace(0.0, L_loc, n_grid)
    u_grid = s_grid / ds_ctrl

    _, dpos, ddpos = eval_uniform_cubic_bspline_2d(ctrl_pts, u_grid)
    # Derivatives w.r.t. u -> scale by ds_ctrl cancels in kappa!
    dx, dy = dpos[0], dpos[1]
    ddx, ddy = ddpos[0], ddpos[1]
    speed_u = np.hypot(dx, dy)
    kappa = np.abs(dx * ddy - dy * ddx) / (speed_u ** 3 + 1e-12)

    a_fric_safe = cfg.a_fric_safe
    a_brake_safe = cfg.a_brake_safe

    # 1. Lateral grip speed cap
    v_env = np.minimum(cfg.max_speed, np.sqrt(a_fric_safe / (kappa + 1e-9)))

    # 2. Anchor at frontier (shifted by ds_vcap so Schoenberg B-spline is strictly 0 at frontier - front_reach)
    s_stop = theta_frontier_loc - cfg.front_reach - ds_vcap
    if s_stop <= L_loc:
        v_env[s_grid >= max(0.0, s_stop)] = 0.0
    else:
        # Frontier is beyond L_loc: cap endpoint by stopping speed from s_stop
        v_end = float(np.sqrt(max(0.0, 2.0 * a_brake_safe * (s_stop - L_loc))))
        v_env[-1] = min(v_env[-1], v_end)

    # 3. Backward-integrate Kamm-limited braking
    a_fric_sq = a_fric_safe * a_fric_safe
    for i in range(n_grid - 2, -1, -1):
        ds_i = s_grid[i + 1] - s_grid[i]
        v_next = v_env[i + 1]
        a_lat = v_next * v_next * kappa[i]
        a_br_avail = min(a_brake_safe, float(np.sqrt(max(0.0, a_fric_sq - a_lat * a_lat))))
        v_prev_max = float(np.sqrt(v_next * v_next + 2.0 * a_br_avail * ds_i))
        if v_prev_max < v_env[i]:
            v_env[i] = v_prev_max

    # 4. Derate / shift by failsafe latency t_delay = N_failsafe * dt
    t_delay = cfg.t_delay
    if t_delay > 1e-9:
        v_del = v_env.copy()
        for _ in range(3):
            s_look = np.clip(s_grid + v_del * t_delay, 0.0, L_loc)
            v_look = np.interp(s_look, s_grid, v_env)
            v_del = np.minimum(v_del, v_look)
        v_env = v_del

    # 5. Sample Schoenberg control points (control point j peaks at u_v = j - 1)
    s_ctrl_v = np.clip((np.arange(M_v, dtype=np.float64) - 1.0) * ds_vcap, 0.0, L_loc)
    vcap_ctrl = np.interp(s_ctrl_v, s_grid, v_env)
    vcap_ctrl = np.clip(vcap_ctrl, 0.0, cfg.max_speed)

    u_v0 = theta_loc0 / ds_vcap
    vcap_0 = float(eval_uniform_cubic_bspline_1d(vcap_ctrl, u_v0))
    return vcap_ctrl, vcap_0


def estimate_visibility_gradient(
    x: float,
    y: float,
    psi: float,
    theta: float,
    theta_frontier: float,
    spline,
    occ_grid: OccupancyGrid,
    cfg: SimConfig,
) -> np.ndarray:
    """
    Zero-cheating virtual line-of-sight probe against already-mapped OCCUPIED cells
    in `occ_grid` to estimate g_vis = grad_{x,y}(theta_frontier) along the lateral normal.
    Automatically returns [0, 0] when theta_frontier is beyond horizon/stopping reach (Lap 2+).
    """
    d_front = theta_frontier - theta
    if d_front >= cfg.frontier_scan_max - 2.0 or cfg.vis_shift_gamma <= 0.0:
        return np.zeros(2, dtype=np.float64)

    _, _, cos_phi, sin_phi, _ = spline.eval_point(theta)
    nx, ny = -sin_phi, cos_phi  # unit left normal

    # Sensor origin at current pose
    ox = x + cfg.lidar_mount_offset * np.cos(psi)
    oy = y + cfg.lidar_mount_offset * np.sin(psi)

    # Clamp lateral probe offsets inside confirmed FREE space
    step = occ_grid.res
    d_nom = cfg.vis_probe_offset
    d_plus = 0.0
    for d in np.arange(step, d_nom + 1e-9, step):
        if occ_grid.is_free(np.array([ox + d * nx]), np.array([oy + d * ny]))[0]:
            d_plus = float(d)
        else:
            break

    d_minus = 0.0
    for d in np.arange(step, d_nom + 1e-9, step):
        if occ_grid.is_free(np.array([ox - d * nx]), np.array([oy - d * ny]))[0]:
            d_minus = float(d)
        else:
            break

    if d_plus + d_minus < 0.2:
        return np.zeros(2, dtype=np.float64)

    # Candidate spline targets starting at theta_frontier forward
    max_ahead = cfg.vis_probe_max_ahead
    if not spline.periodic:
        max_ahead = min(max_ahead, max(0.0, spline.length - theta_frontier))
    if max_ahead < 1.0:
        return np.zeros(2, dtype=np.float64)

    s_cand = theta_frontier + np.arange(1.0, max_ahead + 1e-9, 1.0)
    qx, qy, _, _ = _sample_global_spline(spline, s_cand)

    def probe_visible_s(px0: float, py0: float) -> float:
        best_s = theta_frontier
        for idx in range(len(s_cand)):
            dx = qx[idx] - px0
            dy = qy[idx] - py0
            dist = float(np.hypot(dx, dy))
            if dist > cfg.lidar_range:
                break
            n_steps = max(2, int(np.ceil(dist / occ_grid.res)))
            t_lin = np.linspace(0.0, 1.0, n_steps)
            rx = px0 + t_lin * dx
            ry = py0 + t_lin * dy
            if np.any(occ_grid.is_occupied(rx, ry)):
                break
            best_s = float(s_cand[idx])
        return best_s

    s_vis_plus = probe_visible_s(ox + d_plus * nx, oy + d_plus * ny)
    s_vis_minus = probe_visible_s(ox - d_minus * nx, oy - d_minus * ny)

    g_n = float(np.clip((s_vis_plus - s_vis_minus) / (d_plus + d_minus), -15.0, 15.0))
    return np.array([g_n * nx, g_n * ny], dtype=np.float64)
