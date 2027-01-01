"""
Matplotlib-specific visualization components for `visualize.py`:
- Resize-safe `_SafeTextBox` widget
- `stacked_bar_verts`, `TimelineScrubber`, `MapContextArtists`, `CarTrajectoryArtists`
- Blitted `FuncAnimation` setup with `draw_event` cache-recovery and `SIGINT` handling

Backend-agnostic logic (source adapters, color/identity resolution, geometry/segment
helpers, `OccupancyGridReplayer`, overlay/car-frame extraction, telemetry preparation,
HUD formatting, playback state, and CLI/session setup) lives in `viz_common.py` and is
re-exported here for backwards compatibility.
"""

import itertools
import signal
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.colors import same_color
from matplotlib.patches import Circle, Polygon
from matplotlib.widgets import TextBox

from config import SimConfig
from sim import get_car_circles
from world import OccupancyGrid
from viz_common import (  # noqa: F401 - re-exported for backwards compatibility
    FAILSAFE_LABELS,
    KAMM_TRAIL_STEPS,
    SFC_EDGE_COLOR,
    SFC_FACE_COLOR,
    SFC_TAIL_EDGE_COLOR,
    SFC_TAIL_FACE_COLOR,
    OccupancyGridReplayer,
    SourceMeta,
    build_masked_segments,
    car_hue_shades,
    car_polygon_points,
    checkpoint_to_source_dict,
    compute_optimal_grid,
    compute_vis_grad_segments,
    dedup_sfc_polygons,
    extract_car_frame,
    extract_map_overlays,
    extract_source_meta,
    read_source_arrays,
    resolve_car_identities,
    split_accel_by_limit,
    split_horizon_by_limit,
)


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


class TimelineScrubber:
    """Click and click-and-drag timeline scrubbing across stacked telemetry axes."""

    def __init__(self, fig, graph_axes, play, resolve_frame_fn, throttle_s: float = 0.04):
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
    """Matplotlib world/perception map artists backed by `viz_common.extract_map_overlays`."""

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
        ov = extract_map_overlays(
            data,
            cfg,
            frame,
            u_bspline,
            start_i=start_i,
            show_circles=bool(self.circle_patches),
        )
        self.sfc_polys.set_verts(ov.sfc_polys)
        self.sfc_tail_polys.set_verts(ov.sfc_tail_polys)
        self.bspline_line.set_data(ov.bspline_x, ov.bspline_y)
        self.vis_grad.set_data(ov.vis_grad_x, ov.vis_grad_y)
        self.lidar_hits.set_data(ov.lidar_x, ov.lidar_y)
        self.proj_link.set_data(ov.proj_x, ov.proj_y)
        for cp, (cx, cy, rad) in zip(self.circle_patches, ov.circles):
            cp.set_visible(True)
            cp.center = (cx, cy)
            if update_circle_radius:
                cp.set_radius(rad)
        return ov.gv_norm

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
        return [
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


class CarTrajectoryArtists:
    """Matplotlib per-car map artists backed by `viz_common.extract_car_frame`."""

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
        splits = self._resolve_split_lines(split_targets)
        cf = extract_car_frame(
            data,
            cfg,
            frame,
            start_i=start_i,
            use_hue=use_hue,
            include_splits=(splits is not None),
        )
        self.car_patch.set_visible(True)
        self.car_patch.set_xy(cf.car_poly)
        self.trail.set_data(cf.trail_x, cf.trail_y)
        self.fs_trail.set_data(cf.fs_x, cf.fs_y)
        self.hz_dots.set_data(cf.hz_x, cf.hz_y)
        if cf.use_hue:
            self.hz_hue.set_data(cf.hz_x, cf.hz_y)
        else:
            self.hz_hue.set_data([], [])
        if splits is not None:
            splits[0].set_data(*cf.hz_brake)
            splits[1].set_data(*cf.hz_accel)
            splits[2].set_data(*cf.hz_other)
        self.tail.set_data(cf.tail_x, cf.tail_y)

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
