"""
Reusable Stage 7 visualization components shared by `visualize.py` dashboards:
- Resize-safe `_SafeTextBox` widget
- Source metadata/array adapters and car identity resolution
- Color, optimal grid layout, polygon deduplication, geometry, and segment helpers
- `OccupancyGridReplayer`, `TimelineScrubber`, `MapContextArtists`, `CarTrajectoryArtists`
- Blitted `FuncAnimation` setup with `draw_event` cache-recovery and `SIGINT` handling
"""

from dataclasses import dataclass
import colorsys
import itertools
import math
import signal
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.colors import same_color, to_hex, to_rgb
from matplotlib.patches import Circle, Polygon
from matplotlib.widgets import TextBox

from config import DEFAULT_CAR_COLORS, SimConfig
from save_load import LiveSimBuffer
from sim import get_car_circles
from world import OccupancyGrid, eval_uniform_cubic_bspline_2d

FAILSAFE_LABELS = {0: "NOMINAL", 1: "SHIFTED", 2: "FAILSAFE_BRAKE"}
KAMM_TRAIL_STEPS = 25

SFC_FACE_COLOR = (0.09, 0.75, 0.81, 0.06)
SFC_EDGE_COLOR = (0.05, 0.55, 0.65, 0.35)
SFC_TAIL_FACE_COLOR = (0.61, 0.35, 0.71, 0.04)
SFC_TAIL_EDGE_COLOR = (0.61, 0.35, 0.71, 0.24)


class _SafeTextBox(TextBox):
    """TextBox with resize-safe event handling, clear active styling, and Enter-to-commit."""

    def __init__(
        self,
        ax,
        label,
        initial: str = "",
        *,
        color: str = "#ffffff",
        hovercolor: str = "#eef2f6",
        activecolor: str = "#d6e0ec",
        active_edgecolor: str = "#2b6cb0",
        idle_edgecolor: str = "#888888",
        label_pad: float = 0.01,
        textalignment: str = "left",
    ):
        super().__init__(
            ax,
            label,
            initial=initial,
            color=color,
            hovercolor=hovercolor,
            label_pad=label_pad,
            textalignment=textalignment,
        )
        self.activecolor = activecolor
        self.active_edgecolor = active_edgecolor
        self.idle_edgecolor = idle_edgecolor
        self._apply_box_style(active=False)

    def _apply_box_style(self, active: bool, hovered: bool = False) -> None:
        fc = self.activecolor if active else (self.hovercolor if hovered else self.color)
        self.ax.set_facecolor(fc)
        ec = self.active_edgecolor if active else self.idle_edgecolor
        lw = 1.8 if active else 0.8
        for spine in self.ax.spines.values():
            spine.set_edgecolor(ec)
            spine.set_linewidth(lw)

    def _resize(self, event) -> None:
        # Deliberately omit @_call_with_reparented_event: ResizeEvent has no 'inaxes' attribute.
        if self.capturekeystrokes:
            self.stop_typing()

    def begin_typing(self) -> None:
        super().begin_typing()
        self._apply_box_style(active=True)

    def stop_typing(self) -> None:
        self._apply_box_style(active=False)
        super().stop_typing()

    def _motion(self, event) -> None:
        if self.ignore(event) or self.capturekeystrokes:
            return
        hovered = bool(self.ax.contains(event)[0])
        c = self.hovercolor if hovered else self.color
        if not same_color(c, self.ax.get_facecolor()):
            self.ax.set_facecolor(c)
            if self.drawon:
                self.ax.get_figure(root=True).canvas.draw()

    def _keypress(self, event) -> None:
        if not self.ignore(event) and self.capturekeystrokes and event.key in ("enter", "return"):
            self.stop_typing()
            return
        super()._keypress(event)


@dataclass
class SourceMeta:
    is_live: bool
    cfg: SimConfig
    track: dict
    periodic: bool
    track_length: float
    n_total: int
    time: np.ndarray
    init_pose: np.ndarray


def extract_source_meta(source: dict | LiveSimBuffer) -> SourceMeta:
    """Extracts immutable run metadata uniformly from either a live buffer or static dict."""
    is_live = isinstance(source, LiveSimBuffer)
    if is_live:
        return SourceMeta(
            is_live=True,
            cfg=source.cfg,
            track=source.track,
            periodic=source.periodic,
            track_length=source.track_length,
            n_total=source.n_steps,
            time=source.time,
            init_pose=source.states[0, :3],
        )
    return SourceMeta(
        is_live=False,
        cfg=source["cfg"],
        track=source["track"],
        periodic=source["periodic"],
        track_length=source["track_length"],
        n_total=len(source["time"]),
        time=source["time"],
        init_pose=source["states"][0, :3],
    )


def checkpoint_to_source_dict(ckpt: dict) -> dict:
    """Converts a `load_checkpoint()` dict into a standard playback results dict."""
    cfg: SimConfig = ckpt["cfg"]
    n = int(ckpt["n_completed"])
    logs = ckpt["logs"]
    out = {
        "cfg": cfg,
        "time": np.arange(n) * cfg.dt,
        "track": ckpt["track"],
        "track_length": float(ckpt["track_length"]),
        "periodic": bool(ckpt["periodic"]),
    }
    for name, arr in logs.items():
        out[name] = arr[: n + 1] if name == "states" else arr[:n]
    return out


def read_source_arrays(source: dict | LiveSimBuffer, cfg: SimConfig, n_total: int) -> dict:
    """Reads live or static simulation arrays cleanly behind a single interface."""
    if isinstance(source, LiveSimBuffer):
        n_ready, done, err = source.status()
        solve_ms = source.solve_times_ms
        return {
            "n_ready": n_ready,
            "done": done,
            "err": err,
            "states": source.states,
            "controls": source.controls,
            "v_theta": source.v_theta,
            "progress": source.progress,
            "ref_proj": source.ref_proj,
            "preds": source.predictions,
            "a_lat": source.a_lat,
            "solve_ms": solve_ms,
            "lidar_ms": getattr(source, "lidar_times_ms", np.zeros_like(solve_ms)),
            "grid_ms": getattr(source, "grid_times_ms", np.zeros_like(solve_ms)),
            "planner_ms": getattr(source, "planner_times_ms", np.zeros_like(solve_ms)),
            "other_ms": getattr(source, "other_times_ms", np.zeros_like(solve_ms)),
            "d_visible": source.d_visible,
            "min_clearance": source.min_clearance,
            "failsafe_mode": source.failsafe_mode,
            "lidar_origins": source.lidar_origins,
            "lidar_angles": source.lidar_angles,
            "lidar_ranges": source.lidar_ranges,
            "lidar_hits": source.lidar_hits,
            "mapped_free_area": source.mapped_free_area,
            "vcap_0": getattr(source, "vcap_0", np.full_like(solve_ms, cfg.max_speed)),
            "g_vis": getattr(source, "g_vis", np.zeros((len(solve_ms), 2))),
            "bspline_ctrl": getattr(source, "bspline_ctrl", None),
            "sfc_corners": getattr(source, "sfc_corners", None),
            "sfc_tail_corners": getattr(source, "sfc_tail_corners", None),
            "contingency_preds": getattr(source, "contingency_preds", None),
        }
    solve_ms = source["solve_times_ms"]
    return {
        "n_ready": n_total,
        "done": True,
        "err": None,
        "states": source["states"],
        "controls": source["controls"],
        "v_theta": source["v_theta"],
        "progress": source["progress"],
        "ref_proj": source["ref_proj"],
        "preds": source["predictions"],
        "a_lat": source["a_lat"],
        "solve_ms": solve_ms,
        "lidar_ms": source.get("lidar_times_ms", np.zeros_like(solve_ms)),
        "grid_ms": source.get("grid_times_ms", np.zeros_like(solve_ms)),
        "planner_ms": source.get("planner_times_ms", np.zeros_like(solve_ms)),
        "other_ms": source.get("other_times_ms", np.zeros_like(solve_ms)),
        "d_visible": source["d_visible"],
        "min_clearance": source["min_clearance"],
        "failsafe_mode": source["failsafe_mode"],
        "lidar_origins": source["lidar_origins"],
        "lidar_angles": source["lidar_angles"],
        "lidar_ranges": source["lidar_ranges"],
        "lidar_hits": source["lidar_hits"],
        "mapped_free_area": source["mapped_free_area"],
        "vcap_0": source.get("vcap_0", np.full_like(solve_ms, cfg.max_speed)),
        "g_vis": source.get("g_vis", np.zeros((len(solve_ms), 2))),
        "bspline_ctrl": source.get("bspline_ctrl", None),
        "sfc_corners": source.get("sfc_corners", None),
        "sfc_tail_corners": source.get("sfc_tail_corners", None),
        "contingency_preds": source.get("contingency_preds", None),
    }


def car_hue_shades(hex_color: str) -> dict[str, str]:
    """Derives car-matched colors: trail, body, and horizon share the exact car color; tail and tint differ."""
    r, g, b = to_rgb(hex_color)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    body = to_hex((r, g, b))
    tail = to_hex(colorsys.hsv_to_rgb(h, max(s * 0.45, 0.28), min(max(v * 1.15, 0.82), 0.98)))
    tint = to_hex(colorsys.hsv_to_rgb(h, min(s * 0.28, 0.26), 0.97))
    return {
        "trail": body,
        "body": body,
        "horizon": body,
        "tail": tail,
        "tint": tint,
    }


def resolve_car_identities(
    cfgs: list[SimConfig],
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Assigns unique colors, derived hue shades, and display labels across compared cars."""
    car_colors: list[str] = []
    used_colors: set[str] = set()
    for c_idx, c_cfg in enumerate(cfgs):
        col = c_cfg.car_color
        if col.lower() in used_colors:
            for cand in DEFAULT_CAR_COLORS:
                if cand.lower() not in used_colors:
                    col = cand
                    break
            else:
                col = DEFAULT_CAR_COLORS[c_idx % len(DEFAULT_CAR_COLORS)]
        used_colors.add(col.lower())
        car_colors.append(col)
    shades_list = [car_hue_shades(col) for col in car_colors]

    car_names: list[str] = []
    seen_names: set[str] = set()
    for c_idx, c_cfg in enumerate(cfgs):
        base_name = c_cfg.car_name or f"Car {c_idx + 1}"
        name = base_name
        if name in seen_names:
            name = f"{base_name} #{c_idx + 1}"
        seen_names.add(name)
        car_names.append(name)
    return car_colors, shades_list, car_names


def compute_optimal_grid(
    n_items: int,
    avail_w: float,
    avail_h: float,
    track_w: float,
    track_h: float,
) -> tuple[int, int]:
    """Selects (nrows, ncols) maximizing equal-aspect viewing scale for English-reading-order tiles."""
    if n_items <= 1:
        return 1, 1
    tw = max(track_w, 1e-6)
    th = max(track_h, 1e-6)
    best_key = None
    best_grid = (1, n_items)
    for nrows in range(1, n_items + 1):
        ncols = math.ceil(n_items / nrows)
        cell_w = avail_w / ncols
        eff_h = max(0.5, (avail_h - 0.25 * (nrows - 1)) / nrows)
        scale = min(cell_w / tw, eff_h / th)
        empty = nrows * ncols - n_items
        key = (scale, -empty, ncols)
        if best_key is None or key > best_key:
            best_key = key
            best_grid = (nrows, ncols)
    return best_grid


def dedup_sfc_polygons(
    corners_frame: np.ndarray | None,
    exclude_keys: set | None = None,
    stride: int = 1,
) -> tuple[list[np.ndarray], set]:
    """
    Strips NaN padding and deduplicates SFC polygons within a single frame so shared
    spline-indexed polygons are drawn once without stacking alpha.
    """
    unique: list[np.ndarray] = []
    keys: set = set()
    if corners_frame is None or corners_frame.ndim != 3:
        return unique, keys
    excl = exclude_keys if exclude_keys is not None else set()
    for poly in corners_frame[::stride]:
        valid = np.all(np.isfinite(poly), axis=1)
        pts = poly[valid]
        if pts.shape[0] < 3 or np.allclose(pts, 0.0):
            continue
        key = tuple(np.round(pts, 3).ravel().tolist())
        if key in keys or key in excl:
            continue
        keys.add(key)
        unique.append(pts)
    return unique, keys


def car_polygon_points(x: float, y: float, psi: float, length: float = 3.2, width: float = 1.6) -> np.ndarray:
    corners_local = np.array([
        [-0.4, -width / 2],
        [length - 0.4, -width / 2],
        [length - 0.4, width / 2],
        [-0.4, width / 2],
    ])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, -s], [s, c]])
    return corners_local @ rot.T + np.array([x, y])


def build_masked_segments(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds NaN-separated line segments (x[i], y[i]) -> (x[i+1], y[i+1]) for True entries in `mask`."""
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return np.empty(0), np.empty(0)
    n = idx.size
    xs = np.full(3 * n, np.nan, dtype=np.float64)
    ys = np.full(3 * n, np.nan, dtype=np.float64)
    xs[0::3] = x[idx]
    xs[1::3] = x[idx + 1]
    ys[0::3] = y[idx]
    ys[1::3] = y[idx + 1]
    return xs, ys


def split_horizon_by_limit(
    X_pred: np.ndarray,
    cfg: SimConfig,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Splits the N predicted MPC segments into:
    - Red:    max friction + braking (a_long < 0)
    - Yellow: max friction + engine-driven acceleration (a_long > 0)
    - Orange: other
    """
    px = X_pred[0]
    py = X_pred[1]
    v = X_pred[3]
    delta = X_pred[4]

    a_long = (v[1:] - v[:-1]) / cfg.dt
    a_lat = (v[:-1] ** 2) * np.tan(delta[:-1]) / cfg.wheelbase
    a_tot = np.hypot(a_long, a_lat)
    a_fric = cfg.mu * cfg.g

    at_fric = a_tot >= 0.99 * a_fric
    is_fric_brake = at_fric & (a_long < 0.0)
    is_fric_accel = at_fric & (a_long > 0.0)
    is_other = (~is_fric_brake) & (~is_fric_accel)

    return (
        build_masked_segments(px, py, is_fric_brake),
        build_masked_segments(px, py, is_fric_accel),
        build_masked_segments(px, py, is_other),
    )


def split_accel_by_limit(
    ts: np.ndarray,
    a_long: np.ndarray,
    a_lat: np.ndarray,
    cfg: SimConfig,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Splits raw a_long(t) telemetry into the same Red / Yellow / Orange segments as the MPC horizon."""
    if ts.size < 2:
        empty = (np.empty(0), np.empty(0))
        return empty, empty, empty

    a_tot = np.hypot(a_long[:-1], a_lat[:-1])
    a_fric = cfg.mu * cfg.g

    at_fric = a_tot >= 0.99 * a_fric
    is_fric_brake = at_fric & (a_long[:-1] < 0.0)
    is_fric_accel = at_fric & (a_long[:-1] > 0.0)
    is_other = (~is_fric_brake) & (~is_fric_accel)

    return (
        build_masked_segments(ts, a_long, is_fric_brake),
        build_masked_segments(ts, a_long, is_fric_accel),
        build_masked_segments(ts, a_long, is_other),
    )


def compute_vis_grad_segments(
    data: dict,
    frame_i: int,
    start_i: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Builds NaN-separated active-perception visibility-gradient sticks in [start_i, frame_i]."""
    gvs_hist = data["g_vis"][start_i : frame_i + 1]
    gv_norms = np.hypot(gvs_hist[:, 0], gvs_hist[:, 1])
    gv_norm = float(gv_norms[-1])
    valid_rel = np.nonzero(gv_norms > 1e-3)[0]
    if valid_rel.size == 0:
        return np.empty(0), np.empty(0), gv_norm
    valid_abs = valid_rel + start_i
    n_v = valid_rel.size
    scales = np.minimum(6.0, 0.8 * gv_norms[valid_rel]) / gv_norms[valid_rel]
    vx0 = data["states"][valid_abs, 0]
    vy0 = data["states"][valid_abs, 1]
    vxs = np.full(3 * n_v, np.nan, dtype=np.float64)
    vys = np.full(3 * n_v, np.nan, dtype=np.float64)
    vxs[0::3] = vx0
    vxs[1::3] = vx0 + gvs_hist[valid_rel, 0] * scales
    vys[0::3] = vy0
    vys[1::3] = vy0 + gvs_hist[valid_rel, 1] * scales
    return vxs, vys, gv_norm


def stacked_bar_verts(ts: np.ndarray, y0: np.ndarray, y1: np.ndarray, width: float) -> np.ndarray | list:
    """Vectorized (N, 4, 2) rectangle vertices for a single stacked bar layer."""
    if ts.size == 0:
        return []
    hw = 0.5 * width
    verts = np.empty((ts.size, 4, 2), dtype=np.float64)
    verts[:, 0, 0] = ts - hw
    verts[:, 0, 1] = y0
    verts[:, 1, 0] = ts + hw
    verts[:, 1, 1] = y0
    verts[:, 2, 0] = ts + hw
    verts[:, 2, 1] = y1
    verts[:, 3, 0] = ts - hw
    verts[:, 3, 1] = y1
    return verts


class OccupancyGridReplayer:
    """Incrementally replays LiDAR scans into a local OccupancyGrid synced to playback frames."""

    def __init__(self, cfg: SimConfig, track: dict, init_pose: np.ndarray):
        self.init_pose = init_pose
        self.grid = OccupancyGrid.from_track(cfg, track)
        self.grid.mark_footprint_free(*init_pose)
        self.frame = -1

    def sync(self, target_frame: int, data: dict) -> bool:
        if target_frame == self.frame:
            return False
        if target_frame < self.frame:
            self.grid.reset()
            self.grid.mark_footprint_free(*self.init_pose)
            self.frame = -1
        origins = data["lidar_origins"]
        angles = data["lidar_angles"]
        ranges = data["lidar_ranges"]
        hits = data["lidar_hits"]
        for idx in range(self.frame + 1, target_frame + 1):
            self.grid.update_from_polar(origins[idx], angles[idx], ranges[idx], hits[idx])
        self.frame = target_frame
        return True


class TimelineScrubber:
    """Click and click-and-drag timeline scrubbing across stacked telemetry axes."""

    def __init__(self, fig, graph_axes, play: dict, resolve_frame_fn, throttle_s: float = 0.04):
        self.fig = fig
        self.graph_axes = graph_axes
        self.play = play
        self._resolve_frame = resolve_frame_fn
        self._throttle_s = throttle_s
        self._state = {"active": False, "was_paused": False, "last_draw_t": 0.0}
        fig._timeline_scrubber = self
        fig.canvas.mpl_connect("button_press_event", self.on_mouse_press)
        fig.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        fig.canvas.mpl_connect("button_release_event", self.on_mouse_release)

    def _scrub_to_xdata(self, xdata: float) -> None:
        frame = self._resolve_frame(xdata)
        if frame is not None:
            self.play["frame"] = frame

    def on_mouse_press(self, event) -> None:
        if event.button != 1 or event.inaxes not in self.graph_axes or event.xdata is None:
            return
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        self._state["was_paused"] = self.play["paused"]
        self._state["active"] = True
        self.play["paused"] = True
        self._state["last_draw_t"] = time.perf_counter()
        self._scrub_to_xdata(event.xdata)

    def on_mouse_move(self, event) -> None:
        if not self._state["active"]:
            return
        now = time.perf_counter()
        if now - self._state["last_draw_t"] < self._throttle_s:
            return
        if event.inaxes in self.graph_axes and event.xdata is not None:
            xdata = event.xdata
        elif event.x is not None and event.y is not None:
            xdata = float(self.graph_axes[0].transData.inverted().transform((event.x, event.y))[0])
        else:
            return
        self._scrub_to_xdata(xdata)
        self._state["last_draw_t"] = now

    def on_mouse_release(self, event) -> None:
        if not self._state["active"]:
            return
        if event.inaxes in self.graph_axes and event.xdata is not None:
            self._scrub_to_xdata(event.xdata)
        self._state["active"] = False
        self.play["paused"] = self._state["was_paused"]


class MapContextArtists:
    """Shared world/perception map artists (grid, walls, obstacles, SFCs, B-spline, g_vis, LiDAR, 3-circle)."""

    def __init__(
        self,
        ax,
        init_grid: OccupancyGrid,
        track: dict,
        periodic: bool,
        init_pose: np.ndarray,
        cfg: SimConfig,
        *,
        show_outline: bool,
        show_spline: bool,
        show_circles: bool = False,
        wall_lw: float = 1.1,
        cap_lw: float = 1.8,
        obs_lw: float = 1.2,
        sfc_lw: float = 0.7,
        sfc_tail_lw: float = 0.6,
        center_lw: float = 1.1,
        center_alpha: float = 0.38,
        center_zorder: float = 4.4,
        vis_grad_lw: float = 1.5,
        bspline_lw: float = 1.4,
        bspline_alpha: float = 0.90,
        proj_lw: float = 1.0,
        lidar_ms: float = 3.2,
        circle_lw: float = 1.2,
        with_labels: bool = False,
    ):
        self.occ_img = ax.imshow(
            init_grid.to_rgb(),
            origin="lower",
            extent=init_grid.extent,
            interpolation="nearest",
            zorder=1,
        )
        self.static_walls = []
        self.wall_label_handle = None
        self.obs_label_handle = None
        if show_outline:
            wall_polys = track.get("wall_polylines")
            if wall_polys:
                for idx, poly in enumerate(wall_polys):
                    pl_line, = ax.plot(
                        poly[:, 0], poly[:, 1], "-",
                        color="#222222", lw=wall_lw, alpha=0.65, zorder=2,
                        label="True walls" if (with_labels and idx == 0) else None,
                    )
                    if idx == 0:
                        self.wall_label_handle = pl_line
                    self.static_walls.append(pl_line)
            else:
                lw_line, = ax.plot(
                    track["left"][:, 0], track["left"][:, 1], "-",
                    color="#222222", lw=wall_lw, alpha=0.65, zorder=2,
                    label="True walls" if with_labels else None,
                )
                rw_line, = ax.plot(
                    track["right"][:, 0], track["right"][:, 1], "-",
                    color="#222222", lw=wall_lw, alpha=0.65, zorder=2,
                )
                self.wall_label_handle = lw_line
                self.static_walls.extend([lw_line, rw_line])
                if not periodic:
                    cap_line, = ax.plot(
                        [track["left"][-1, 0], track["right"][-1, 0]],
                        [track["left"][-1, 1], track["right"][-1, 1]],
                        "-", color="#222222", lw=cap_lw, alpha=0.75, zorder=2,
                    )
                    self.static_walls.append(cap_line)

            obstacles = track.get("obstacles", None)
            if obstacles is not None and len(obstacles) > 0:
                for idx, (ox, oy, orad) in enumerate(obstacles):
                    op = Circle(
                        (ox, oy), orad, fc="#444444", ec="#111111", lw=obs_lw, alpha=0.85, zorder=2.5,
                        label="Obstacles" if (with_labels and idx == 0) else None,
                    )
                    ax.add_patch(op)
                    self.static_walls.append(op)
                    if idx == 0:
                        self.obs_label_handle = op

        self.sfc_tail_polys = PolyCollection(
            [],
            facecolors=SFC_TAIL_FACE_COLOR,
            edgecolors=SFC_TAIL_EDGE_COLOR,
            linewidths=sfc_tail_lw,
            linestyle="--",
            zorder=3.1,
            label="SFC tail" if with_labels else None,
        )
        ax.add_collection(self.sfc_tail_polys)
        self.sfc_polys = PolyCollection(
            [],
            facecolors=SFC_FACE_COLOR,
            edgecolors=SFC_EDGE_COLOR,
            linewidths=sfc_lw,
            zorder=3.2,
            label="SFC corridors" if with_labels else None,
        )
        ax.add_collection(self.sfc_polys)

        self.center_line = None
        self.branch_center_lines = []
        if show_spline:
            (self.center_line,) = ax.plot(
                track["center"][:, 0], track["center"][:, 1], ":",
                color="#7b2cbf", lw=center_lw, alpha=center_alpha, zorder=center_zorder,
                label="Track centerline" if with_labels else None,
            )
            for b_pts in track.get("branch_centers") or []:
                (b_line,) = ax.plot(
                    b_pts[:, 0], b_pts[:, 1], "--",
                    color="#9d4edd", lw=center_lw * 0.9, alpha=center_alpha * 0.85, zorder=center_zorder,
                )
                self.branch_center_lines.append(b_line)

        (self.vis_grad,) = ax.plot(
            [], [], "-", color="#32cd32", lw=vis_grad_lw, zorder=3.6,
            label="Active vis grad" if with_labels else None,
        )
        (self.bspline_line,) = ax.plot(
            [], [], "--", color="#00b4d8", lw=bspline_lw, alpha=bspline_alpha, zorder=4.6,
            label="Local B-spline" if with_labels else None,
        )
        (self.proj_link,) = ax.plot(
            [], [], ":", color="magenta", lw=proj_lw, zorder=4.7,
            label="Spline projection" if with_labels else None,
        )
        (self.lidar_hits,) = ax.plot(
            [], [], ".", color="#ff1a1a", ms=lidar_ms, mew=0, zorder=7.5,
            label="LiDAR hits" if with_labels else None,
        )

        self.circle_patches = []
        if show_circles:
            for idx, (cx, cy) in enumerate(get_car_circles(*init_pose, cfg)):
                cp = Circle(
                    (cx, cy), cfg.circle_radius, fc="none", ec="#17becf", lw=circle_lw, ls="--", zorder=7.0,
                    label="3-circle footprint" if (with_labels and idx == 0) else None,
                )
                ax.add_patch(cp)
                self.circle_patches.append(cp)

    def update_overlays(
        self,
        data: dict,
        cfg: SimConfig,
        frame: int,
        u_bspline: np.ndarray,
        start_i: int = 0,
        update_circle_radius: bool = False,
    ) -> float:
        sfc_stride = 1 if cfg.sfc_expansion_mode == "polygon_decomp" else 2
        hz_keys: set = set()
        sfc_corners = data["sfc_corners"]
        if sfc_corners is not None and sfc_corners.shape[0] > frame:
            hz_verts, hz_keys = dedup_sfc_polygons(sfc_corners[frame], stride=sfc_stride)
            self.sfc_polys.set_verts(hz_verts)
        else:
            self.sfc_polys.set_verts([])

        sfc_tail = data["sfc_tail_corners"]
        if sfc_tail is not None and sfc_tail.shape[0] > frame:
            tl_verts, _ = dedup_sfc_polygons(sfc_tail[frame], exclude_keys=hz_keys, stride=1)
            self.sfc_tail_polys.set_verts(tl_verts)
        else:
            self.sfc_tail_polys.set_verts([])

        bspline_ctrl = data["bspline_ctrl"]
        if bspline_ctrl is not None and bspline_ctrl.shape[0] > frame:
            ctrl_f = bspline_ctrl[frame].astype(np.float64)
            if np.any(ctrl_f != 0.0):
                pos_b, _, _ = eval_uniform_cubic_bspline_2d(ctrl_f, u_bspline)
                self.bspline_line.set_data(pos_b[0], pos_b[1])
            else:
                self.bspline_line.set_data([], [])
        else:
            self.bspline_line.set_data([], [])

        vxs, vys, gv_norm = compute_vis_grad_segments(data, frame, start_i=start_i)
        self.vis_grad.set_data(vxs, vys)

        hit_mask = data["lidar_hits"][frame]
        if np.any(hit_mask):
            ox, oy = data["lidar_origins"][frame]
            ang_h = data["lidar_angles"][frame, hit_mask]
            rng_h = data["lidar_ranges"][frame, hit_mask]
            self.lidar_hits.set_data(ox + rng_h * np.cos(ang_h), oy + rng_h * np.sin(ang_h))
        else:
            self.lidar_hits.set_data([], [])

        xf, yf, psif = data["states"][frame, :3]
        xrf, yrf = data["ref_proj"][frame]
        self.proj_link.set_data([xf, xrf], [yf, yrf])
        for cp, (cx, cy) in zip(self.circle_patches, get_car_circles(xf, yf, psif, cfg)):
            cp.set_visible(True)
            cp.center = (cx, cy)
            if update_circle_radius:
                cp.set_radius(cfg.circle_radius)
        return gv_norm

    def clear_overlays(self) -> None:
        self.sfc_polys.set_verts([])
        self.sfc_tail_polys.set_verts([])
        self.bspline_line.set_data([], [])
        self.vis_grad.set_data([], [])
        self.lidar_hits.set_data([], [])
        self.proj_link.set_data([], [])
        for cp in self.circle_patches:
            cp.set_visible(False)

    @property
    def artists(self) -> list:
        out = [
            self.occ_img,
            *self.static_walls,
            self.sfc_tail_polys,
            self.sfc_polys,
            *([self.center_line] if self.center_line is not None else []),
            *self.branch_center_lines,
            self.vis_grad,
            self.bspline_line,
            self.proj_link,
            self.lidar_hits,
            *self.circle_patches,
        ]
        return out


class CarTrajectoryArtists:
    """Per-car dynamic map artists: trail, failsafe trail, MPC horizon, contingency tail, car patch."""

    def __init__(
        self,
        ax,
        init_pose: np.ndarray,
        *,
        trail_color: str,
        trail_lw: float,
        trail_ms: float,
        trail_label: str | None = None,
        fs_lw: float = 2.0,
        hz_dots_color: str = "black",
        hz_dots_ms: float = 3.0,
        hz_hue_color: str = "#1f77b4",
        hz_hue_lw: float = 1.6,
        hz_split_lw: float = 1.0,
        tail_color: str = "#9b59b6",
        tail_lw: float = 1.4,
        tail_ms: float = 3.2,
        car_fc: str = "#2ca02c",
        car_lw: float = 1.2,
        zorder_offset: float = 0.0,
        with_labels: bool = False,
        create_split_lines: bool = True,
    ):
        (self.trail,) = ax.plot(
            [], [], "-o", color=trail_color, lw=trail_lw, ms=trail_ms, mew=0,
            zorder=4.0 + zorder_offset, label=trail_label,
        )
        (self.hz_dots,) = ax.plot(
            [], [], "o", color=hz_dots_color, ms=hz_dots_ms, mew=0, zorder=4.8 + zorder_offset,
        )
        (self.hz_hue,) = ax.plot(
            [], [], "-", color=hz_hue_color, lw=hz_hue_lw, zorder=5.0 + zorder_offset,
            label="MPC: horizon (hue)" if with_labels else None,
        )
        if create_split_lines:
            (self.hz_other,) = ax.plot(
                [], [], "-", color="#ff7f0e", lw=hz_split_lw, zorder=5.0 + zorder_offset,
                label="MPC: other" if with_labels else None,
            )
            (self.hz_accel,) = ax.plot(
                [], [], "-", color="#ffd700", lw=hz_split_lw, zorder=5.0 + zorder_offset,
                label="MPC: fric+accel" if with_labels else None,
            )
            (self.hz_brake,) = ax.plot(
                [], [], "-", color="#d62728", lw=hz_split_lw, zorder=5.0 + zorder_offset,
                label="MPC: fric+brake" if with_labels else None,
            )
        else:
            self.hz_other = None
            self.hz_accel = None
            self.hz_brake = None

        (self.tail,) = ax.plot(
            [], [], "--o", color=tail_color, lw=tail_lw, ms=tail_ms, mew=0, alpha=0.9,
            zorder=5.1 + zorder_offset,
            label="Contingency braking tail" if with_labels else None,
        )
        (self.fs_trail,) = ax.plot(
            [], [], "-", color="#ff0040", lw=fs_lw, zorder=5.5 + zorder_offset,
            label="Driven: FAILSAFE_BRAKE" if with_labels else None,
        )
        self.car_patch = Polygon(
            car_polygon_points(*init_pose), closed=True, fc=car_fc, ec="black",
            lw=car_lw, zorder=6.0 + zorder_offset,
        )
        ax.add_patch(self.car_patch)

    def _resolve_split_lines(self, split_targets: tuple | None):
        if split_targets is not None:
            return split_targets
        if self.hz_brake is not None:
            return self.hz_brake, self.hz_accel, self.hz_other
        return None

    def update(
        self,
        data: dict,
        cfg: SimConfig,
        frame: int,
        start_i: int = 0,
        use_hue: bool = True,
        split_targets: tuple | None = None,
    ) -> None:
        xi, yi, psii = data["states"][frame, :3]
        self.car_patch.set_visible(True)
        self.car_patch.set_xy(car_polygon_points(xi, yi, psii))
        self.trail.set_data(
            data["states"][start_i : frame + 1, 0],
            data["states"][start_i : frame + 1, 1],
        )
        if frame > start_i:
            ebx, eby = build_masked_segments(
                data["states"][start_i : frame + 1, 0],
                data["states"][start_i : frame + 1, 1],
                data["failsafe_mode"][start_i:frame] == 2,
            )
            self.fs_trail.set_data(ebx, eby)
        else:
            self.fs_trail.set_data([], [])

        Xp = data["preds"][frame]
        self.hz_dots.set_data(Xp[0, :], Xp[1, :])
        splits = self._resolve_split_lines(split_targets)
        if use_hue:
            self.hz_hue.set_data(Xp[0, :], Xp[1, :])
            if splits is not None:
                splits[0].set_data([], [])
                splits[1].set_data([], [])
                splits[2].set_data([], [])
        else:
            self.hz_hue.set_data([], [])
            if splits is not None:
                (bx, by), (ax_s, ay_s), (ox_s, oy_s) = split_horizon_by_limit(Xp, cfg)
                splits[0].set_data(bx, by)
                splits[1].set_data(ax_s, ay_s)
                splits[2].set_data(ox_s, oy_s)

        cp_arr = data["contingency_preds"]
        if cp_arr is not None and cp_arr.shape[0] > frame and np.all(np.isfinite(cp_arr[frame, :2, :])):
            self.tail.set_data(cp_arr[frame, 0, :], cp_arr[frame, 1, :])
        else:
            self.tail.set_data([], [])

    def clear(self, split_targets: tuple | None = None) -> None:
        self.car_patch.set_visible(False)
        self.trail.set_data([], [])
        self.fs_trail.set_data([], [])
        self.hz_dots.set_data([], [])
        self.hz_hue.set_data([], [])
        self.tail.set_data([], [])
        splits = self._resolve_split_lines(split_targets)
        if splits is not None:
            splits[0].set_data([], [])
            splits[1].set_data([], [])
            splits[2].set_data([], [])


def setup_blitted_animation(
    fig,
    init_fn,
    update_fn,
    active_artists_fn,
    interval_ms: int,
) -> tuple[FuncAnimation, callable]:
    """Creates a blitted FuncAnimation with out-of-band `draw_event` cache-recovery."""
    in_update = {"flag": False}
    reblitting = {"flag": False}

    def wrapped_update(tick: int):
        in_update["flag"] = True
        try:
            return update_fn(tick)
        finally:
            in_update["flag"] = False

    anim = FuncAnimation(
        fig,
        wrapped_update,
        init_func=init_fn,
        frames=itertools.count(),
        interval=interval_ms,
        blit=True,
        cache_frame_data=False,
    )

    def _on_canvas_draw(_event):
        if hasattr(anim, "_blit_cache"):
            anim._blit_cache.clear()
        if in_update["flag"] or reblitting["flag"]:
            return
        reblitting["flag"] = True
        try:
            artists = anim._drawn_artists if getattr(anim, "_drawn_artists", None) else active_artists_fn()
            anim._blit_draw(artists)
        finally:
            reblitting["flag"] = False

    fig.canvas.mpl_connect("draw_event", _on_canvas_draw)
    return anim, wrapped_update


def show_with_sigint(fig, on_stop_fn, interrupted: dict) -> None:
    """Shows a Matplotlib figure while routing SIGINT and KeyboardInterrupt cleanly."""

    def on_sigint(_sig, _frame):
        interrupted["flag"] = True
        on_stop_fn()

    prev_sigint = None
    try:
        prev_sigint = signal.signal(signal.SIGINT, on_sigint)
    except ValueError:
        pass

    try:
        plt.show()
    except KeyboardInterrupt:
        on_stop_fn()
        plt.close(fig)
    finally:
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)

