"""
Stage 6 World & Track Generators (with Asymmetric Variable-Width Profiles and Circular Obstacles),
2D LiDAR Sensor, and Raw Log-Odds Occupancy Grid.
Depends only on `config.py`.
"""

import numpy as np

from config import SimConfig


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
    Stage 6 wide circuit (~15 m nominal width = 3x blind_loop):
    - Long ~130 m bottom straightaway with car starting 1/3 down (~43 m) to hit top speed (15 m/s).
    - 180-deg hairpin (R = 12 m centerline -> ~4.5 m inner wall, ~19.5 m outer wall).
    - Asymmetric variable-width back section with a narrow bottleneck (~4.8 m total width).
    - Circular obstacles placed off-center in wide sections for LiDAR mapping & future Stage 8 planning.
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

    # Circular obstacles [cx, cy, radius] placed in wide sections (off-center so Stage 6
    # centerline-bounded MPCC can still navigate cleanly, while ready for Stage 8 D* Lite)
    if add_obstacles:
        obstacles = np.array([
            [98.0, 4.2, 1.8],    # Bottom straightaway, left of centerline
            [124.0, 20.0, 2.0],  # Return straight after hairpin, left side
            [52.0, 77.5, 2.2],   # Top straightaway, outer (right) side
            [4.0, 38.0, 1.8],    # West straightaway, inner (left) side
        ], dtype=np.float64)
    else:
        obstacles = np.array([], dtype=np.float64)

    return {
        "waypoints": arr,
        "periodic": True,
        "hw_left": hw_left,
        "hw_right": hw_right,
        "obstacles": obstacles,
        "start_s": 130.0 / 3.0,  # 1/3 down the 130 m bottom straightaway
        "start_lat_offset": 0.0,
    }


def build_track(cfg: SimConfig) -> dict:
    if cfg.track_type == "wide_circuit":
        return generate_wide_circuit()
    if cfg.track_type == "blind_loop":
        return generate_blind_loop(cfg)
    if cfg.track_type == "dead_end":
        return generate_dead_end(cfg)
    if cfg.track_type == "rectangle":
        return generate_rectangle(cfg)
    if cfg.track_type == "figure8":
        return generate_figure8(cfg)
    raise ValueError(f"Unknown track_type: {cfg.track_type!r}")


def build_wall_segments(track: dict) -> tuple[np.ndarray, np.ndarray]:
    """Builds (P, Q) endpoint arrays for all corridor wall segments (including dead-end caps)."""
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
            # b = d . (origin - c), c_term = |origin - c|^2 - r^2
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


# --- Raw Log-Odds Occupancy Grid ---

class OccupancyGrid:
    """
    Raw (uninflated) 2D log-odds occupancy grid under a static-world assumption with
    clamped log-odds to prevent numerical overflow.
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

    @classmethod
    def from_track(cls, cfg: SimConfig, track: dict) -> "OccupancyGrid":
        all_walls = np.vstack([track["left"], track["right"]])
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
        """Updates log-odds from a single LiDAR scan (deduplicated per cell per scan)."""
        ox, oy = float(origin[0]), float(origin[1])
        vec = endpoints - origin[None, :]
        ranges = np.hypot(vec[:, 0], vec[:, 1])
        valid_ray = ranges > 1e-6
        if not np.any(valid_ray):
            return

        ux = np.where(valid_ray, vec[:, 0] / np.where(valid_ray, ranges, 1.0), 0.0)
        uy = np.where(valid_ray, vec[:, 1] / np.where(valid_ray, ranges, 1.0), 0.0)

        free_limit = np.where(hits, np.maximum(0.0, ranges - 0.75 * self.res), ranges)
        sample_mask = valid_ray[:, None] & (self._ray_dists[None, :] < free_limit[:, None])

        ray_idx, dist_idx = np.nonzero(sample_mask)
        free_flat = np.empty(0, dtype=np.int64)
        if ray_idx.size > 0:
            d_vals = self._ray_dists[dist_idx]
            fx = ox + d_vals * ux[ray_idx]
            fy = oy + d_vals * uy[ray_idx]
            ix_f, iy_f = self.world_to_grid(fx, fy)
            in_b = (ix_f >= 0) & (ix_f < self.width) & (iy_f >= 0) & (iy_f < self.height)
            if np.any(in_b):
                free_flat = np.unique(iy_f[in_b].astype(np.int64) * self.width + ix_f[in_b])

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
        ix, iy = self.world_to_grid(px, py)

        in_b = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        ix_c = np.clip(ix, 0, self.width - 1)
        iy_c = np.clip(iy, 0, self.height - 1)
        cell_free = in_b & (self.log_odds[iy_c, ix_c] <= self.cfg.log_odds_free_thresh)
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
        Renders the log-odds grid as an (H, W, 3) uint8 RGB image:
        - Grayscale base encoding continuous log-odds confidence.
        - Green tint on confirmed FREE cells (l <= log_odds_free_thresh).
        - Red tint on confirmed OCCUPIED cells (l >= log_odds_occ_thresh).
        """
        lo = self.log_odds
        l_min = self.cfg.log_odds_min
        l_max = self.cfg.log_odds_max

        gray = np.full(lo.shape, 0.62, dtype=np.float32)
        neg = lo < 0.0
        pos = lo > 0.0
        if np.any(neg):
            gray[neg] = 0.62 + 0.33 * (lo[neg] / l_min)
        if np.any(pos):
            gray[pos] = 0.62 - 0.47 * (lo[pos] / l_max)

        r = gray.copy()
        g = gray.copy()
        b = gray.copy()

        free_mask = lo <= self.cfg.log_odds_free_thresh
        if np.any(free_mask):
            w_g = 0.28
            r[free_mask] = (1.0 - w_g) * gray[free_mask] + w_g * 0.25
            g[free_mask] = (1.0 - w_g) * gray[free_mask] + w_g * 0.92
            b[free_mask] = (1.0 - w_g) * gray[free_mask] + w_g * 0.30

        occ_mask = lo >= self.cfg.log_odds_occ_thresh
        if np.any(occ_mask):
            w_r = 0.48
            r[occ_mask] = (1.0 - w_r) * gray[occ_mask] + w_r * 0.92
            g[occ_mask] = (1.0 - w_r) * gray[occ_mask] + w_r * 0.10
            b[occ_mask] = (1.0 - w_r) * gray[occ_mask] + w_r * 0.10

        rgb = np.stack([r, g, b], axis=-1)
        return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)