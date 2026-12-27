"""
Stage 5 2D LiDAR Sensor and Raw Log-Odds Occupancy Grid.
Depends only on `config.py`.
"""

import numpy as np

from config import SimConfig


class LidarSensor:
    """
    Vectorized 2D LiDAR raycaster against corridor wall segments.
    Casts `lidar_n_rays` over `lidar_fov_deg` with optional per-ray random angular
    phase jitter within each angular bin for automatic antialiasing.
    """

    def __init__(self, cfg: SimConfig, wall_P: np.ndarray, wall_Q: np.ndarray):
        self.cfg = cfg
        self.wall_P = np.asarray(wall_P, dtype=np.float64)
        self.wall_Q = np.asarray(wall_Q, dtype=np.float64)
        self.wall_S = self.wall_Q - self.wall_P

        self.n_rays = cfg.lidar_n_rays
        fov_rad = np.deg2rad(cfg.lidar_fov_deg)
        self.d_theta = fov_rad / self.n_rays
        # Place nominal rays at bin centers so +/- 0.5*d_theta jitter covers [-FOV/2, +FOV/2] cleanly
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

        # Ray: origin + t * d (t in (0, max_range]), Segment: wall_P + u * wall_S (u in [0, 1])
        qp = self.wall_P - origin
        rxs = dx[:, None] * self.wall_S[None, :, 1] - dy[:, None] * self.wall_S[None, :, 0]
        valid = np.abs(rxs) > 1e-10
        safe_rxs = np.where(valid, rxs, 1.0)

        qp_x_s = qp[:, 0] * self.wall_S[:, 1] - qp[:, 1] * self.wall_S[:, 0]
        qp_x_r = qp[None, :, 0] * dy[:, None] - qp[None, :, 1] * dx[:, None]

        t = qp_x_s[None, :] / safe_rxs
        u = qp_x_r / safe_rxs
        max_range = self.cfg.lidar_range
        hit_mask = valid & (t > 1e-6) & (t <= max_range) & (u >= 0.0) & (u <= 1.0)

        t_valid = np.where(hit_mask, t, np.inf)
        min_t = np.min(t_valid, axis=1)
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

        # Precompute ray-marching sample distances (half-cell step for Nyquist coverage)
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

        # Free-space samples stop strictly before the hit cell to avoid self-cancellation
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

        # Fast vectorized spline centerline & normal interpolation from spline LUT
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
        - Grayscale base encoding continuous log-odds confidence (unknown=mid-gray,
          free=brighter, occupied=darker).
        - Green tint on confirmed FREE cells (l <= log_odds_free_thresh).
        - Red tint on confirmed OCCUPIED cells (l >= log_odds_occ_thresh).
        """
        lo = self.log_odds
        l_min = self.cfg.log_odds_min
        l_max = self.cfg.log_odds_max

        # Smooth grayscale base: l=0 -> 0.62, l=l_min -> 0.95, l=l_max -> 0.15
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

        # Tint confirmed FREE cells green (preserving grayscale confidence gradient)
        free_mask = lo <= self.cfg.log_odds_free_thresh
        if np.any(free_mask):
            w_g = 0.28
            r[free_mask] = (1.0 - w_g) * gray[free_mask] + w_g * 0.25
            g[free_mask] = (1.0 - w_g) * gray[free_mask] + w_g * 0.92
            b[free_mask] = (1.0 - w_g) * gray[free_mask] + w_g * 0.30

        # Tint confirmed OCCUPIED cells red (preserving grayscale confidence gradient)
        occ_mask = lo >= self.cfg.log_odds_occ_thresh
        if np.any(occ_mask):
            w_r = 0.48
            r[occ_mask] = (1.0 - w_r) * gray[occ_mask] + w_r * 0.92
            g[occ_mask] = (1.0 - w_r) * gray[occ_mask] + w_r * 0.10
            b[occ_mask] = (1.0 - w_r) * gray[occ_mask] + w_r * 0.10

        rgb = np.stack([r, g, b], axis=-1)
        return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)