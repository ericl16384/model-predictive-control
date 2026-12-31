"""
Stage 7 Visualization: Live-Streaming & Playback 2D Track + Pure-Greyscale Log-Odds
Occupancy Grid + Spline-Indexed Convex Polygon SFCs (horizon & fainter contingency tail) +
Local Min-Curvature B-Spline + Active Perception Visibility Gradient + Current LiDAR Hits +
3-Circle Footprint + Color-Coded MPCC Horizon, 4-Panel Telemetry (Velocity + v_cap(theta_0),
Color-Coded Acceleration, Steering, Compute-Time Profiler), optional Kamm's Circle, and
Multi-Car Side-by-Side Comparison (Overlay & deprecated Tiled modes).
Depends on `config.py`, `world.py`, `sim.py`, `save_load.py`, and `viz_components.py`.
"""

import argparse
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.widgets import Button

from config import (
    CarConfig,
    SimConfig,
    VisualConfig,
    WorldConfig,
    make_comparison_cars,
    parse_car_spec,
)
from save_load import LiveSimBuffer, load_checkpoint
from sim import start_live_simulation, start_multi_live_simulation
from world import track_wall_points
from viz_components import (
    FAILSAFE_LABELS,
    KAMM_TRAIL_STEPS,
    CarTrajectoryArtists,
    MapContextArtists,
    OccupancyGridReplayer,
    TimelineScrubber,
    _SafeTextBox,
    build_masked_segments as _build_masked_segments,
    car_hue_shades,
    car_polygon_points,
    checkpoint_to_source_dict as _checkpoint_to_source_dict,
    compute_optimal_grid as _compute_optimal_grid,
    dedup_sfc_polygons as _dedup_sfc_polygons,
    extract_source_meta,
    read_source_arrays as _read_source_arrays,
    resolve_car_identities,
    setup_blitted_animation,
    show_with_sigint,
    split_accel_by_limit as _split_accel_by_limit,
    split_horizon_by_limit as _split_horizon_by_limit,
    stacked_bar_verts as _stacked_bar_verts,
)


def _format_comparison_hud(
    datas: list[dict],
    readys: list[int],
    unready_flags: list[bool],
    car_names: list[str],
    track_lens: list[float],
    periodics: list[bool],
    t_now: float,
    foc: int,
    frame_view: int,
    all_done: bool,
    n_totals: list[int],
    paused: bool,
) -> str:
    n_cars = len(datas)
    gen_tag = "" if all_done else f" | LIVE {min(readys)}/{max(n_totals)}"
    if paused:
        gen_tag += " [PAUSED]"
    if readys[foc] > 0:
        df = datas[foc]
        v_f = float(df["states"][frame_view, 3])
        clr_f = float(df["min_clearance"][frame_view])
        fs_f = FAILSAFE_LABELS[int(df["failsafe_mode"][frame_view])]
        tot_f = float(
            df["solve_ms"][frame_view] + df["lidar_ms"][frame_view]
            + df["grid_ms"][frame_view] + df["planner_ms"][frame_view] + df["other_ms"][frame_view]
        )
        line1 = (
            f"t={t_now:4.1f}s | FOCUS [{foc + 1}/{n_cars}]: {car_names[foc]} | "
            f"v={v_f:4.1f} m/s | clr={clr_f:+5.2f} m | mode={fs_f} | "
            f"tick={tot_f:4.1f}ms (mpc {df['solve_ms'][frame_view]:4.1f}){gen_tag}"
        )
    else:
        line1 = f"t={t_now:4.1f}s | FOCUS [{foc + 1}/{n_cars}]: {car_names[foc]} (waiting...){gen_tag}"

    strip_parts = []
    for i in range(n_cars):
        if not unready_flags[i]:
            di = datas[i]
            lap_i = di["progress"][frame_view] / track_lens[i] if periodics[i] else di["progress"][frame_view]
            unit = "lap" if periodics[i] else "m"
            strip_parts.append(
                f"[{i + 1}] {car_names[i]}: v={di['states'][frame_view, 3]:4.1f} "
                f"{unit}={lap_i:4.2f} clr={di['min_clearance'][frame_view]:+4.2f} "
                f"mpc={di['solve_ms'][frame_view]:4.0f}ms"
            )
        else:
            strip_parts.append(f"[{i + 1}] {car_names[i]}: pending ({readys[i]}/{frame_view + 1})")
    car_rows = ["  |  ".join(strip_parts[j : j + 2]) for j in range(0, len(strip_parts), 2)]
    return "\n".join([line1, *car_rows])


def animate_results(
    source: dict | LiveSimBuffer,
    show_kamm_circle: bool | None = None,
    match_car_color: bool | None = None,
    visual: VisualConfig | None = None,
) -> FuncAnimation:
    meta = extract_source_meta(source)
    is_live = meta.is_live
    cfg = meta.cfg
    track = meta.track
    periodic = meta.periodic
    track_len = meta.track_length
    n_total = meta.n_total
    t_all = meta.time
    init_pose = meta.init_pose

    vis_cfg = visual if visual is not None else cfg.visual_config()
    show_kamm = vis_cfg.show_kamm_circle if show_kamm_circle is None else bool(show_kamm_circle)
    lw_scale = max(0.1, float(vis_cfg.graph_line_width))
    shades = car_hue_shades(cfg.car_color)
    hue_state = {"enabled": vis_cfg.match_path_color_to_car if match_car_color is None else bool(match_car_color)}

    a_fric = cfg.mu * cfg.g
    max_steer_deg = np.rad2deg(cfg.max_steer)
    u_bspline_plot = np.linspace(0.0, float(cfg.bspline_n_ctrl - 3), 120)

    replayer = OccupancyGridReplayer(cfg, track, init_pose)

    fig = plt.figure(figsize=(14.5, 8.6), layout="constrained")
    fig.canvas.manager.set_window_title(
        f"Stage 8: Zero-Rebuild MPCC + SFCs + Active Perception ({cfg.track_type})"
    )
    gs = GridSpec(1, 2, width_ratios=[1.65, 1.0], figure=fig)

    if show_kamm:
        gs_left = gs[0, 0].subgridspec(3, 1, height_ratios=[0.11, 1.0, 0.72])
        ax_hud = fig.add_subplot(gs_left[0])
        ax_map = fig.add_subplot(gs_left[1])
        ax_gg = fig.add_subplot(gs_left[2])
    else:
        gs_left = gs[0, 0].subgridspec(2, 1, height_ratios=[0.075, 1.0])
        ax_hud = fig.add_subplot(gs_left[0])
        ax_map = fig.add_subplot(gs_left[1])
        ax_gg = None

    ax_hud.axis("off")
    hud_text = ax_hud.text(
        0.0, 0.5, "", transform=ax_hud.transAxes, va="center", ha="left",
        family="monospace", fontsize=8.3,
    )

    map_ctx = MapContextArtists(
        ax_map,
        replayer.grid,
        track,
        periodic,
        init_pose,
        cfg,
        show_outline=bool(vis_cfg.show_track_outline),
        show_spline=bool(vis_cfg.show_track_spline),
        show_circles=bool(vis_cfg.show_footprint_circles),
        wall_lw=1.1,
        cap_lw=1.8,
        obs_lw=1.2,
        sfc_lw=0.7,
        sfc_tail_lw=0.6,
        center_lw=1.1,
        center_alpha=0.38,
        center_zorder=4.4,
        vis_grad_lw=1.5,
        bspline_lw=1.4,
        bspline_alpha=0.90,
        proj_lw=1.0,
        lidar_ms=3.2,
        circle_lw=1.2,
        with_labels=True,
    )
    car_art = CarTrajectoryArtists(
        ax_map,
        init_pose,
        trail_color="#1f77b4",
        trail_lw=1.0,
        trail_ms=2.0,
        trail_label="Driven",
        fs_lw=2.0,
        hz_dots_color="black",
        hz_dots_ms=3.0,
        hz_hue_color=shades["horizon"],
        hz_hue_lw=1.6,
        hz_split_lw=1.0,
        tail_color="#9b59b6",
        tail_lw=1.4,
        tail_ms=3.2,
        car_fc="#2ca02c",
        car_lw=1.2,
        zorder_offset=0.0,
        with_labels=True,
        create_split_lines=True,
    )

    all_walls = track_wall_points(track)
    margin = 3.5
    ax_map.set_xlim(all_walls[:, 0].min() - margin, all_walls[:, 0].max() + margin)
    ax_map.set_ylim(all_walls[:, 1].min() - margin, all_walls[:, 1].max() + margin)
    ax_map.set_aspect("equal", adjustable="box")
    if show_kamm:
        ax_map.set_anchor("N")
    ax_map.grid(True, alpha=0.25)
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")

    # Explicit handle ordering matches legacy single-car legend layout identically
    map_legend_handles = [
        *([map_ctx.wall_label_handle] if map_ctx.wall_label_handle is not None else []),
        *([map_ctx.obs_label_handle] if map_ctx.obs_label_handle is not None else []),
        map_ctx.sfc_tail_polys,
        map_ctx.sfc_polys,
        car_art.trail,
        *([map_ctx.center_line] if map_ctx.center_line is not None else []),
        map_ctx.bspline_line,
        map_ctx.proj_link,
        car_art.hz_hue,
        car_art.hz_other,
        car_art.hz_accel,
        car_art.hz_brake,
        car_art.tail,
        car_art.fs_trail,
        map_ctx.vis_grad,
        map_ctx.lidar_hits,
        *([map_ctx.circle_patches[0]] if map_ctx.circle_patches else []),
    ]
    map_legend = ax_map.legend(
        handles=map_legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=6.8,
        ncol=4,
        framealpha=0.90,
        columnspacing=0.9,
        handletextpad=0.45,
    )
    map_legend.set_zorder(9)

    # Right column: 4 stacked telemetry plots
    gs_right = gs[0, 1].subgridspec(4, 1, height_ratios=[1.0, 1.0, 0.9, 0.95])
    t_end = max(cfg.dt, n_total * cfg.dt)

    ax_v = fig.add_subplot(gs_right[0])
    (v_line,) = ax_v.plot([], [], color="#1f77b4", lw=0.75 * lw_scale, label="v")
    (vt_line,) = ax_v.plot([], [], color="#ff7f0e", ls="--", lw=0.6 * lw_scale, label="v_theta")
    (vcap_line,) = ax_v.plot([], [], color="#b22222", ls="-.", lw=0.65 * lw_scale, label="v_cap(0)")
    ax_v.axhline(cfg.max_speed, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_v = ax_v.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_v.set_xlim(0.0, t_end)
    ax_v.set_ylim(-0.5, cfg.max_speed * 1.10)
    ax_v.set_ylabel("Vel [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=7.2, ncol=3)

    ax_a = fig.add_subplot(gs_right[1], sharex=ax_v)
    (a_other_line,) = ax_a.plot([], [], color="#ff7f0e", lw=0.8 * lw_scale, zorder=3.0, label="a: other")
    (a_accel_line,) = ax_a.plot([], [], color="#ffd700", lw=0.8 * lw_scale, zorder=3.1, label="a: fric+accel")
    (a_brake_line,) = ax_a.plot([], [], color="#d62728", lw=0.8 * lw_scale, zorder=3.2, label="a: fric+brake")
    (power_line,) = ax_a.plot([], [], color="purple", ls="--", lw=0.5 * lw_scale, zorder=2.5, label="power limit")
    ax_a.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale, zorder=1.5)
    ax_a.axhline(cfg.max_brake, color="red", ls=":", lw=0.5 * lw_scale, zorder=1.5)
    cursor_a = ax_a.axvline(0, color="red", lw=0.6 * lw_scale, zorder=5.0)
    ax_a.set_ylim(cfg.max_brake * 1.15, cfg.max_accel * 1.15)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.tick_params(labelbottom=False)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=7.0, ncol=2, framealpha=0.85)

    ax_delta = fig.add_subplot(gs_right[2], sharex=ax_v)
    (steer_line,) = ax_delta.plot([], [], color="#2ca02c", lw=0.75 * lw_scale, label="delta")
    ax_delta.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(max_steer_deg, color="red", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(-max_steer_deg, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_delta = ax_delta.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_delta.set_ylim(-max_steer_deg * 1.15, max_steer_deg * 1.15)
    ax_delta.set_ylabel("Steer [deg]")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.grid(True, alpha=0.3)

    ax_prof = fig.add_subplot(gs_right[3], sharex=ax_v)
    dt_ms = cfg.dt * 1000.0
    bar_width = cfg.dt
    bar_solve = PolyCollection([], facecolors="#1f77b4", edgecolors="none", snap=False, zorder=2.0, label="MPC")
    bar_lidar = PolyCollection([], facecolors="#ff7f0e", edgecolors="none", snap=False, zorder=2.1, label="LiDAR")
    bar_grid = PolyCollection([], facecolors="#2ca02c", edgecolors="none", snap=False, zorder=2.2, label="Grid")
    bar_planner = PolyCollection([], facecolors="#9467bd", edgecolors="none", snap=False, zorder=2.25, label="Plan/SFC")
    bar_other = PolyCollection([], facecolors="#7f7f7f", edgecolors="none", snap=False, zorder=2.3, label="Other")
    for poly in (bar_solve, bar_lidar, bar_grid, bar_planner, bar_other):
        ax_prof.add_collection(poly)

    dt_cap_line = ax_prof.axhline(dt_ms, color="red", ls=":", lw=0.6 * lw_scale, zorder=4.0, label=f"dt ({dt_ms:.0f} ms)")
    cursor_prof = ax_prof.axvline(0, color="red", lw=0.6 * lw_scale, zorder=5.0)
    ax_prof.set_ylim(0.0, dt_ms * 1.15)
    ax_prof.set_ylabel("Compute [ms]")
    ax_prof.set_xlabel("Time [s]")
    ax_prof.grid(True, alpha=0.3)
    prof_legend = ax_prof.legend(loc="upper right", fontsize=6.6, ncol=3, framealpha=0.88)
    prof_legend.set_zorder(6.0)

    gg_all_line = None
    gg_trail = None
    gg_dot = None
    if show_kamm and ax_gg is not None:
        fric_circle = Circle((0, 0), a_fric, fill=False, ec="red", ls="--", lw=1.8, label=f"mu*g = {a_fric:.1f}")
        ax_gg.add_patch(fric_circle)
        (gg_all_line,) = ax_gg.plot([], [], color="lightgray", lw=0.8, alpha=0.7)
        (gg_trail,) = ax_gg.plot([], [], color="#1f77b4", lw=1.5)
        (gg_dot,) = ax_gg.plot([], [], "o", color="#d62728", ms=7, zorder=6)

        lim = a_fric * 1.25
        ax_gg.set_xlim(-lim, lim)
        ax_gg.set_ylim(-lim, lim)
        ax_gg.axhline(0, color="black", lw=0.6, alpha=0.4)
        ax_gg.axvline(0, color="black", lw=0.6, alpha=0.4)
        ax_gg.set_aspect("equal", adjustable="box")
        ax_gg.set_anchor("NE")
        ax_gg.grid(True, alpha=0.3)
        ax_gg.set_title("Kamm's Circle (G-G)")
        ax_gg.set_xlabel("a_lat [m/s²]")
        ax_gg.set_ylabel("a_long [m/s²]")
        ax_gg.legend(loc="upper right", fontsize=8)

    map_artists = [
        map_ctx.occ_img,
        *map_ctx.static_walls,
        map_ctx.sfc_tail_polys,
        map_ctx.sfc_polys,
        map_ctx.vis_grad,
        car_art.trail,
        *([map_ctx.center_line] if map_ctx.center_line is not None else []),
        *map_ctx.branch_center_lines,
        map_ctx.bspline_line,
        map_ctx.proj_link,
        car_art.hz_dots,
        car_art.hz_hue,
        car_art.hz_other,
        car_art.hz_accel,
        car_art.hz_brake,
        car_art.tail,
        car_art.fs_trail,
        car_art.car_patch,
        *map_ctx.circle_patches,
        map_ctx.lidar_hits,
    ]
    all_artists = [
        hud_text,
        *map_artists,
        v_line, vt_line, vcap_line, cursor_v,
        power_line, a_other_line, a_accel_line, a_brake_line, cursor_a,
        steer_line, cursor_delta,
        bar_solve, bar_lidar, bar_grid, bar_planner, bar_other, dt_cap_line, cursor_prof, prof_legend,
    ]
    if show_kamm:
        all_artists.extend([gg_all_line, gg_trail, gg_dot])
    all_artists_tuple = tuple(all_artists)

    for artist in all_artists_tuple:
        artist.set_animated(True)
    fig.canvas.draw()
    fig.set_layout_engine("none")

    play = {"frame": 0, "paused": False, "last_plotted": 0}
    interrupted = {"flag": False}

    def apply_single_color_mode():
        if hue_state["enabled"]:
            car_art.trail.set_color(shades["trail"])
            car_art.car_patch.set_facecolor(shades["body"])
            car_art.tail.set_color(shades["tail"])
            car_art.hz_hue.set_visible(True)
            car_art.hz_other.set_visible(False)
            car_art.hz_accel.set_visible(False)
            car_art.hz_brake.set_visible(False)
        else:
            car_art.trail.set_color("#1f77b4")
            car_art.car_patch.set_facecolor("#2ca02c")
            car_art.tail.set_color("#9b59b6")
            car_art.hz_hue.set_visible(False)
            car_art.hz_other.set_visible(True)
            car_art.hz_accel.set_visible(True)
            car_art.hz_brake.set_visible(True)

    apply_single_color_mode()

    def on_key(event):
        n_ready = source.status()[0] if is_live else n_total
        if event.key == " ":
            play["paused"] = not play["paused"]
        elif event.key == "right" and n_ready > 0:
            play["frame"] = min(play["frame"] + 10, n_ready - 1)
        elif event.key == "left" and n_ready > 0:
            play["frame"] = max(play["frame"] - 10, 0)
        elif event.key == "c":
            hue_state["enabled"] = not hue_state["enabled"]
            apply_single_color_mode()
            fig.canvas.draw()

    def on_close(_event):
        if is_live:
            source.request_stop()

    def _resolve_scrub_frame(xdata: float) -> int | None:
        n_ready = source.status()[0] if is_live else n_total
        if n_ready <= 0:
            return None
        return int(np.clip(round(float(xdata) / cfg.dt), 0, n_ready - 1))

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)
    scrubber = TimelineScrubber(fig, (ax_v, ax_a, ax_delta, ax_prof), play, _resolve_scrub_frame)

    def init():
        return all_artists_tuple

    def update(_tick: int):
        if interrupted["flag"]:
            plt.close(fig)
            return all_artists_tuple

        data = _read_source_arrays(source, cfg, n_total)
        n_ready, done, err = data["n_ready"], data["done"], data["err"]
        if n_ready == 0:
            hud_text.set_text(f"ERROR: {err}" if err else f"Generating step 0/{n_total}...")
            return all_artists_tuple

        states = data["states"]
        controls = data["controls"]
        a_lat = data["a_lat"]
        solve_ms = data["solve_ms"]
        lidar_ms = data["lidar_ms"]
        grid_ms = data["grid_ms"]
        planner_ms = data["planner_ms"]
        other_ms = data["other_ms"]
        vcap_0_arr = data["vcap_0"]

        if n_ready != play["last_plotted"]:
            ts = t_all[:n_ready]
            vs = states[:n_ready, 3]
            a_long_arr = controls[:n_ready, 0]
            a_lat_arr = a_lat[:n_ready]

            v_line.set_data(ts, vs)
            vt_line.set_data(ts, data["v_theta"][:n_ready])
            vcap_line.set_data(ts, vcap_0_arr[:n_ready])

            (ab_x, ab_y), (aa_x, aa_y), (ao_x, ao_y) = _split_accel_by_limit(ts, a_long_arr, a_lat_arr, cfg)
            a_brake_line.set_data(ab_x, ab_y)
            a_accel_line.set_data(aa_x, aa_y)
            a_other_line.set_data(ao_x, ao_y)
            power_line.set_data(ts, np.minimum(cfg.max_accel, cfg.power_to_mass / (vs + 0.1)))

            steer_line.set_data(ts, np.rad2deg(states[:n_ready, 4]))

            y0 = np.zeros(n_ready, dtype=np.float64)
            y1 = solve_ms[:n_ready]
            y2 = y1 + lidar_ms[:n_ready]
            y3 = y2 + grid_ms[:n_ready]
            y4 = y3 + planner_ms[:n_ready]
            y5 = y4 + other_ms[:n_ready]
            bar_solve.set_verts(_stacked_bar_verts(ts, y0, y1, bar_width))
            bar_lidar.set_verts(_stacked_bar_verts(ts, y1, y2, bar_width))
            bar_grid.set_verts(_stacked_bar_verts(ts, y2, y3, bar_width))
            bar_planner.set_verts(_stacked_bar_verts(ts, y3, y4, bar_width))
            bar_other.set_verts(_stacked_bar_verts(ts, y4, y5, bar_width))

            peak_ms = float(np.max(y5)) if n_ready > 0 else 0.0
            cur_ymax = ax_prof.get_ylim()[1]
            if peak_ms > 0.95 * cur_ymax:
                ax_prof.set_ylim(0.0, max(dt_ms * 1.15, peak_ms * 1.15))
                fig.canvas.draw()

            if show_kamm:
                gg_all_line.set_data(a_lat_arr, a_long_arr)
            play["last_plotted"] = n_ready

        frame = min(play["frame"], n_ready - 1)
        if replayer.sync(frame, data):
            map_ctx.occ_img.set_data(replayer.grid.to_rgb())

        gv_norm = map_ctx.update_overlays(data, cfg, frame, u_bspline_plot, start_i=0)
        car_art.update(data, cfg, frame, start_i=0, use_hue=hue_state["enabled"])

        t_now = t_all[frame]
        for cur in (cursor_v, cursor_a, cursor_delta, cursor_prof):
            cur.set_xdata([t_now, t_now])

        a_long_f = controls[frame, 0]
        if show_kamm:
            start_idx = max(0, frame - KAMM_TRAIL_STEPS)
            gg_trail.set_data(a_lat[start_idx : frame + 1], controls[start_idx : frame + 1, 0])
            gg_dot.set_data([a_lat[frame]], [a_long_f])

        v = states[frame, 3]
        a_tot = np.hypot(a_long_f, a_lat[frame])
        fs_label = FAILSAFE_LABELS[int(data["failsafe_mode"][frame])]
        dist_str = (
            f"dist = {data['progress'][frame]:5.1f} m (lap {data['progress'][frame] / track_len:.2f})"
            if periodic
            else f"dist = {data['progress'][frame]:4.1f}/{track_len:.1f} m"
        )
        gen_tag = "" if done else f" | LIVE {n_ready}/{n_total}"
        if play["paused"]:
            gen_tag += " [PAUSED]"
        tot_ms_f = solve_ms[frame] + lidar_ms[frame] + grid_ms[frame] + planner_ms[frame] + other_ms[frame]
        hud_text.set_text(
            f"t = {t_now:4.1f} s | v/vcap = {v:4.1f}/{vcap_0_arr[frame]:4.1f} m/s | {dist_str} | "
            f"front = {data['d_visible'][frame]:4.1f} m | |g_vis| = {gv_norm:4.1f}{gen_tag}\n"
            f"|a| = {a_tot:4.2f}/{a_fric:.2f} | clr = {data['min_clearance'][frame]:+5.2f} m | "
            f"free = {data['mapped_free_area'][frame]:5.0f} m² | mode = {fs_label} | "
            f"tick = {tot_ms_f:4.1f} ms (mpc {solve_ms[frame]:4.1f}, sfc {planner_ms[frame]:3.1f})"
        )

        if not play["paused"]:
            if frame < n_ready - 1:
                play["frame"] = frame + 1
            elif done:
                play["frame"] = 0

        return all_artists_tuple

    anim, _ = setup_blitted_animation(
        fig, init, update, lambda: all_artists_tuple, interval_ms=int(cfg.dt * 1000)
    )
    show_with_sigint(fig, source.request_stop if is_live else (lambda: None), interrupted)
    return anim


def animate_comparison(
    sources: list[dict | LiveSimBuffer],
    *,
    view_mode: str = "overlay",
    match_car_color: bool = True,
    enable_tiled_view: bool | None = None,
    visual: VisualConfig | None = None,
) -> FuncAnimation:
    """
    Side-by-side multi-car comparison dashboard:
    - "overlay": shared map with focused car's occupancy grid/SFCs/LiDAR and all cars overlaid
      using per-car hue-matched trail/horizon shades (toggleable via 'c').
    - "tiled" (deprecated, disabled by default): separate world per car laid out in English
      reading order inside a dynamic grid maximizing equal-aspect viewing scale.
    """
    if len(sources) < 2:
        raise ValueError("animate_comparison requires at least 2 simulation sources.")
    if view_mode not in ("overlay", "tiled"):
        raise ValueError(f"Invalid view_mode '{view_mode}'; expected 'overlay' or 'tiled'.")

    n_cars = len(sources)
    metas = [extract_source_meta(s) for s in sources]
    is_live_list = [m.is_live for m in metas]
    cfgs = [m.cfg for m in metas]
    tracks = [m.track for m in metas]
    periodics = [m.periodic for m in metas]
    track_lens = [m.track_length for m in metas]
    n_totals = [m.n_total for m in metas]
    t_alls = [m.time for m in metas]
    init_poses = [m.init_pose for m in metas]

    vis_cfg = visual if visual is not None else cfgs[0].visual_config()
    lw_scale = max(0.1, float(vis_cfg.graph_line_width))
    tiled_enabled = bool(vis_cfg.enable_tiled_view) if enable_tiled_view is None else bool(enable_tiled_view)
    if not tiled_enabled:
        view_mode = "overlay"

    car_colors, shades_list, car_names = resolve_car_identities(cfgs)

    all_walls = np.vstack([track_wall_points(tr) for tr in tracks])
    margin = 3.5
    xlim = (float(all_walls[:, 0].min() - margin), float(all_walls[:, 0].max() + margin))
    ylim = (float(all_walls[:, 1].min() - margin), float(all_walls[:, 1].max() + margin))
    track_w = xlim[1] - xlim[0]
    track_h = ylim[1] - ylim[0]

    replayers = [OccupancyGridReplayer(cfgs[i], tracks[i], init_poses[i]) for i in range(n_cars)]
    u_bspline_lists = [np.linspace(0.0, float(cfgs[i].bspline_n_ctrl - 3), 120) for i in range(n_cars)]

    fig_w, fig_h = 15.2, 9.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.canvas.manager.set_window_title(
        f"Stage 8 Multi-Car Comparison: {' vs '.join(car_names)} ({cfgs[0].track_type})"
    )

    n_hud_rows = 1 + math.ceil(n_cars / 2)
    hud_ratio = 0.044 * n_hud_rows
    left_frac = 0.985 - 0.045
    map_h_frac = (0.965 - 0.055) * (1.0 / (1.0 + hud_ratio + 0.062))
    avail_w = fig_w * left_frac * (1.65 / 2.65)
    avail_h = fig_h * map_h_frac
    nrows, ncols = _compute_optimal_grid(n_cars, avail_w, avail_h, track_w, track_h)

    gs = GridSpec(
        1, 2, width_ratios=[1.65, 1.0],
        left=0.045, right=0.985, top=0.965, bottom=0.055, wspace=0.14, figure=fig,
    )
    gs_left = gs[0, 0].subgridspec(3, 1, height_ratios=[hud_ratio, 1.0, 0.062], hspace=0.08)

    ax_hud = fig.add_subplot(gs_left[0])
    ax_hud.axis("off")
    hud_text = ax_hud.text(
        0.0, 0.5, "", transform=ax_hud.transAxes, va="center", ha="left",
        family="monospace", fontsize=7.8, linespacing=1.35,
    )

    # --- Overlay Map Axes ---
    ax_map_overlay = fig.add_subplot(gs_left[1])
    ov_ctx = MapContextArtists(
        ax_map_overlay,
        replayers[0].grid,
        tracks[0],
        periodics[0],
        init_poses[0],
        cfgs[0],
        show_outline=bool(vis_cfg.show_track_outline),
        show_spline=bool(vis_cfg.show_track_spline),
        show_circles=bool(vis_cfg.show_footprint_circles),
        wall_lw=1.1,
        cap_lw=1.8,
        obs_lw=1.2,
        sfc_lw=0.7,
        sfc_tail_lw=0.6,
        center_lw=1.0,
        center_alpha=0.35,
        center_zorder=3.4,
        vis_grad_lw=1.4,
        bspline_lw=1.3,
        bspline_alpha=0.85,
        proj_lw=1.0,
        lidar_ms=3.0,
        circle_lw=1.1,
        with_labels=False,
    )
    if ov_ctx.wall_label_handle is not None:
        ov_ctx.wall_label_handle.set_label("True walls")

    # Shared optional friction/accel limit horizon lines for focused car (when 'c' toggles hue mode off)
    (ov_hz_other,) = ax_map_overlay.plot([], [], "-", color="#ff7f0e", lw=1.3, zorder=5.2)
    (ov_hz_accel,) = ax_map_overlay.plot([], [], "-", color="#ffd700", lw=1.3, zorder=5.2)
    (ov_hz_brake,) = ax_map_overlay.plot([], [], "-", color="#d62728", lw=1.3, zorder=5.2)
    ov_split_targets = (ov_hz_brake, ov_hz_accel, ov_hz_other)

    ov_cars = [
        CarTrajectoryArtists(
            ax_map_overlay,
            init_poses[i],
            trail_color=shades_list[i]["trail"],
            trail_lw=1.2,
            trail_ms=1.8,
            trail_label=car_names[i],
            fs_lw=2.0,
            hz_dots_color=shades_list[i]["horizon"],
            hz_dots_ms=2.6,
            hz_hue_color=shades_list[i]["horizon"],
            hz_hue_lw=1.6,
            tail_color=shades_list[i]["tail"],
            tail_lw=1.2,
            tail_ms=2.5,
            car_fc=shades_list[i]["body"],
            car_lw=1.1,
            zorder_offset=0.01 * i,
            with_labels=False,
            create_split_lines=False,
        )
        for i in range(n_cars)
    ]

    ax_map_overlay.set_xlim(*xlim)
    ax_map_overlay.set_ylim(*ylim)
    ax_map_overlay.set_aspect("equal", adjustable="box")
    ax_map_overlay.grid(True, alpha=0.25)
    ax_map_overlay.set_xlabel("x [m]")
    ax_map_overlay.set_ylabel("y [m]")
    ov_legend = ax_map_overlay.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=7.2,
        ncol=min(n_cars + 1, 4),
        framealpha=0.90,
    )
    ov_legend.set_zorder(9)

    # --- Tiled Separate-Worlds Axes (Deprecated: constructed only when enable_tiled_view=True) ---
    ax_tiles = []
    tile_entries = []
    tile_bundle = []
    tile_dynamic_artists = []
    if tiled_enabled:
        gs_tiles = gs_left[1].subgridspec(nrows, ncols, wspace=0.08, hspace=0.16)
        for i in range(n_cars):
            r, c = divmod(i, ncols)
            ax_t = fig.add_subplot(gs_tiles[r, c])
            sh = shades_list[i]
            t_ctx = MapContextArtists(
                ax_t,
                replayers[i].grid,
                tracks[i],
                periodics[i],
                init_poses[i],
                cfgs[i],
                show_outline=bool(vis_cfg.show_track_outline),
                show_spline=bool(vis_cfg.show_track_spline),
                show_circles=bool(vis_cfg.show_footprint_circles),
                wall_lw=0.9,
                cap_lw=1.4,
                obs_lw=1.0,
                sfc_lw=0.6,
                sfc_tail_lw=0.5,
                center_lw=0.9,
                center_alpha=0.35,
                center_zorder=3.4,
                vis_grad_lw=1.2,
                bspline_lw=1.1,
                bspline_alpha=0.85,
                proj_lw=0.9,
                lidar_ms=2.4,
                circle_lw=0.9,
                with_labels=False,
            )
            t_car_art = CarTrajectoryArtists(
                ax_t,
                init_poses[i],
                trail_color=sh["trail"],
                trail_lw=1.0,
                trail_ms=1.6,
                trail_label=None,
                fs_lw=1.8,
                hz_dots_color="black",
                hz_dots_ms=2.2,
                hz_hue_color=sh["horizon"],
                hz_hue_lw=1.4,
                hz_split_lw=1.0,
                tail_color=sh["tail"],
                tail_lw=1.1,
                tail_ms=2.2,
                car_fc=sh["body"],
                car_lw=1.0,
                zorder_offset=0.0,
                with_labels=False,
                create_split_lines=True,
            )
            t_unready_hatch = Rectangle(
                (xlim[0], ylim[0]), track_w, track_h,
                facecolor=(0.88, 0.88, 0.88, 0.45), edgecolor="#777777",
                hatch="///", linewidth=0.0, zorder=8.5, visible=False,
            )
            ax_t.add_patch(t_unready_hatch)

            ax_t.set_xlim(*xlim)
            ax_t.set_ylim(*ylim)
            ax_t.set_aspect("equal", adjustable="box")
            ax_t.grid(True, alpha=0.22)
            ax_t.set_title(f"[{i + 1}] {car_names[i]}", fontsize=8.8, fontweight="bold", color=car_colors[i], pad=3)
            ax_t.tick_params(labelsize=6.5)

            t_artists = [
                t_ctx.occ_img, *t_ctx.static_walls, t_ctx.sfc_tail_polys, t_ctx.sfc_polys,
                *([t_ctx.center_line] if t_ctx.center_line is not None else []),
                t_ctx.vis_grad, t_car_art.trail, t_ctx.bspline_line, t_ctx.proj_link,
                t_car_art.hz_dots, t_car_art.hz_hue, t_car_art.hz_other, t_car_art.hz_accel, t_car_art.hz_brake,
                t_car_art.tail, t_car_art.fs_trail,
                t_car_art.car_patch, *t_ctx.circle_patches, t_ctx.lidar_hits, t_unready_hatch,
            ]
            tile_entries.append((t_ctx, t_car_art, t_unready_hatch))
            tile_bundle.append({
                "occ": t_ctx.occ_img, "sfc_tail": t_ctx.sfc_tail_polys, "sfc": t_ctx.sfc_polys,
                "vis_grad": t_ctx.vis_grad, "trail": t_car_art.trail,
                "bspline": t_ctx.bspline_line, "proj": t_ctx.proj_link,
                "hz_dots": t_car_art.hz_dots, "hz_hue": t_car_art.hz_hue,
                "hz_other": t_car_art.hz_other, "hz_accel": t_car_art.hz_accel, "hz_brake": t_car_art.hz_brake,
                "tail": t_car_art.tail, "fs_trail": t_car_art.fs_trail,
                "car": t_car_art.car_patch, "circles": t_ctx.circle_patches,
                "lidar": t_ctx.lidar_hits, "unready_hatch": t_unready_hatch,
            })
            tile_dynamic_artists.extend(t_artists)
            ax_tiles.append(ax_t)

    # --- Bottom Control Bar: Mode Button + Color-Coded Car Buttons + Trail-Length TextBox ---
    gs_btns = gs_left[2].subgridspec(1, 2 + n_cars, width_ratios=[0.62, *[1.0] * n_cars, 0.95], wspace=0.05)
    ax_mode_btn = fig.add_subplot(gs_btns[0])
    mode_btn = Button(
        ax_mode_btn,
        "",
        color="#e9ecef" if tiled_enabled else "#f1f3f5",
        hovercolor="#dee2e6" if tiled_enabled else "#f1f3f5",
    )
    mode_btn.label.set_fontsize(7.6)
    mode_btn.label.set_fontweight("bold" if tiled_enabled else "normal")
    mode_btn.label.set_color("#222222" if tiled_enabled else "#777777")

    focus_btns = []
    focus_btn_axes = []
    focus_btn_hatches = []
    for i in range(n_cars):
        ax_fb = fig.add_subplot(gs_btns[1 + i])
        tint = shades_list[i]["tint"]
        btn = Button(ax_fb, f"{i + 1}: {car_names[i]}", color=tint, hovercolor=tint)
        btn.label.set_fontsize(7.6)
        btn.label.set_zorder(5)
        hatch_rect = Rectangle(
            (0.0, 0.0), 1.0, 1.0, transform=ax_fb.transAxes,
            facecolor="none", edgecolor="#222222", hatch="////",
            linewidth=0.0, alpha=0.65, zorder=2, visible=False,
        )
        ax_fb.add_patch(hatch_rect)
        focus_btns.append(btn)
        focus_btn_axes.append(ax_fb)
        focus_btn_hatches.append(hatch_rect)

    ax_trail_box = fig.add_subplot(gs_btns[1 + n_cars])
    trail_box = _SafeTextBox(
        ax_trail_box,
        "",
        initial="",
        color="#ffffff",
        hovercolor="#eef2f6",
        activecolor="#d6e0ec",
    )
    trail_box.text_disp.set_fontsize(7.8)
    trail_ghost = ax_trail_box.text(
        0.06, 0.5, "Trail: all (∞)", transform=ax_trail_box.transAxes,
        va="center", ha="left", fontsize=7.5, color="#888888", style="italic", zorder=3,
    )
    fig._widgets = [mode_btn, *focus_btns, trail_box]

    # --- Right Column: Consolidated Car Legend + 4 Stacked Telemetry Plots ---
    gs_right = gs[0, 1].subgridspec(5, 1, height_ratios=[0.18, 1.0, 1.0, 0.9, 0.95], hspace=0.14)
    ax_car_legend = fig.add_subplot(gs_right[0])
    ax_car_legend.axis("off")
    car_legend_handles = [
        Line2D([0], [0], color=car_colors[i], lw=1.8, label=car_names[i])
        for i in range(n_cars)
    ]
    ax_car_legend.legend(
        handles=car_legend_handles,
        loc="center",
        ncol=min(n_cars, 4),
        fontsize=7.4,
        frameon=True,
        framealpha=0.9,
    )

    max_t_end = max(max(cfgs[i].dt, n_totals[i] * cfgs[i].dt) for i in range(n_cars))
    max_speed_all = max(cfgs[i].max_speed for i in range(n_cars))
    max_accel_all = max(cfgs[i].max_accel for i in range(n_cars))
    min_brake_all = min(cfgs[i].max_brake for i in range(n_cars))
    max_steer_deg_all = max(np.rad2deg(cfgs[i].max_steer) for i in range(n_cars))
    dt_ms_ref = cfgs[0].dt * 1000.0

    ax_v = fig.add_subplot(gs_right[1])
    v_lines = [ax_v.plot([], [], color=car_colors[i], lw=0.7 * lw_scale)[0] for i in range(n_cars)]
    (vt_focus_line,) = ax_v.plot([], [], color="#555555", ls="--", lw=0.5 * lw_scale, alpha=0.8, label="v_theta (focus)")
    ax_v.axhline(max_speed_all, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_v = ax_v.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_v.set_xlim(0.0, max_t_end)
    ax_v.set_ylim(-0.5, max_speed_all * 1.10)
    ax_v.set_ylabel("Vel [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=6.8)

    ax_a = fig.add_subplot(gs_right[2], sharex=ax_v)
    a_lines = [ax_a.plot([], [], color=car_colors[i], lw=0.7 * lw_scale)[0] for i in range(n_cars)]
    (power_focus_line,) = ax_a.plot([], [], color="purple", ls="--", lw=0.45 * lw_scale, alpha=0.8, label="power (focus)")
    ax_a.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale)
    ax_a.axhline(min_brake_all, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_a = ax_a.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_a.set_ylim(min_brake_all * 1.15, max_accel_all * 1.15)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.tick_params(labelbottom=False)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=6.6)

    ax_delta = fig.add_subplot(gs_right[3], sharex=ax_v)
    steer_lines = [ax_delta.plot([], [], color=car_colors[i], lw=0.7 * lw_scale)[0] for i in range(n_cars)]
    ax_delta.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(max_steer_deg_all, color="red", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(-max_steer_deg_all, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_delta = ax_delta.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_delta.set_ylim(-max_steer_deg_all * 1.15, max_steer_deg_all * 1.15)
    ax_delta.set_ylabel("Steer [deg]")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.grid(True, alpha=0.3)

    ax_prof = fig.add_subplot(gs_right[4], sharex=ax_v)
    solve_lines = [ax_prof.plot([], [], color=car_colors[i], lw=0.7 * lw_scale, zorder=3.0)[0] for i in range(n_cars)]
    dt_cap_line = ax_prof.axhline(dt_ms_ref, color="red", ls=":", lw=0.6 * lw_scale, zorder=4.0, label=f"dt ({dt_ms_ref:.0f} ms)")
    cursor_prof = ax_prof.axvline(0, color="red", lw=0.6 * lw_scale, zorder=5.0)
    ax_prof.set_ylim(0.0, dt_ms_ref * 1.15)
    ax_prof.set_ylabel("Compute [ms]")
    ax_prof.set_xlabel("Time [s]")
    ax_prof.grid(True, alpha=0.3)
    prof_legend = ax_prof.legend(loc="upper right", fontsize=6.5, framealpha=0.88)
    prof_legend.set_zorder(6.0)

    overlay_artists = [
        *ov_ctx.artists,
        *ov_split_targets,
        *[c.trail for c in ov_cars],
        *[c.fs_trail for c in ov_cars],
        *[c.hz_dots for c in ov_cars],
        *[c.hz_hue for c in ov_cars],
        *[c.tail for c in ov_cars],
        *[c.car_patch for c in ov_cars],
    ]
    common_artists = [
        hud_text,
        *v_lines, vt_focus_line, cursor_v,
        *a_lines, power_focus_line, cursor_a,
        *steer_lines, cursor_delta,
        *solve_lines, dt_cap_line, cursor_prof, prof_legend,
    ]
    for artist in [*common_artists, *overlay_artists, *tile_dynamic_artists]:
        artist.set_animated(True)

    play = {
        "frame": 0,
        "paused": False,
        "focus": 0,
        "mode": view_mode,
        "hue_mode": bool(match_car_color),
        "trail_steps": None,
        "last_ready": [-1] * n_cars,
        "last_focus_plotted": -1,
        "btn_unready": None,
        "ov_grid_car": -1,
        "ov_grid_frame": -1,
    }
    interrupted = {"flag": False}

    def apply_button_unready_styles(unready_flags: list[bool]):
        for i, is_unready in enumerate(unready_flags):
            focus_btn_hatches[i].set_visible(is_unready)
            focus_btns[i].label.set_bbox(
                {"facecolor": shades_list[i]["tint"], "edgecolor": "none", "pad": 1.8} if is_unready else None
            )

    def style_buttons():
        mode_btn.label.set_text("Overlay" if play["mode"] == "overlay" else "Separate")
        for i, (btn, ax_fb) in enumerate(zip(focus_btns, focus_btn_axes)):
            is_foc = i == play["focus"]
            col = shades_list[i]["tint"]
            btn.color = col
            btn.hovercolor = col
            ax_fb.set_facecolor(col)
            btn.label.set_fontweight("bold" if is_foc else "normal")
            btn.label.set_color(car_colors[i] if is_foc else shades_list[i]["trail"])
            for spine in ax_fb.spines.values():
                spine.set_edgecolor(car_colors[i] if is_foc else "#adb5bd")
                spine.set_linewidth(2.4 if is_foc else 0.8)
        if play["btn_unready"] is not None:
            apply_button_unready_styles(play["btn_unready"])

    def apply_view_state(redraw: bool = True):
        is_ov = play["mode"] == "overlay"
        ax_map_overlay.set_visible(is_ov)
        ov_legend.set_visible(is_ov)
        for art in overlay_artists:
            art.set_visible(is_ov)
        if tiled_enabled:
            for ax_t in ax_tiles:
                ax_t.set_visible(not is_ov)
            for art in tile_dynamic_artists:
                art.set_visible(not is_ov)

        if is_ov:
            for i in range(n_cars):
                ov_cars[i].hz_hue.set_visible(True if i != play["focus"] else play["hue_mode"])
            for ln in ov_split_targets:
                ln.set_visible(not play["hue_mode"])
        elif tiled_enabled:
            for _, t_car_art, _ in tile_entries:
                t_car_art.hz_hue.set_visible(play["hue_mode"])
                t_car_art.hz_other.set_visible(not play["hue_mode"])
                t_car_art.hz_accel.set_visible(not play["hue_mode"])
                t_car_art.hz_brake.set_visible(not play["hue_mode"])

        style_buttons()
        play["last_focus_plotted"] = -1
        play["ov_grid_car"] = -1
        play["btn_unready"] = None
        if redraw:
            fig.canvas.draw()

    def set_focus(idx: int, redraw: bool = True):
        play["focus"] = idx % n_cars
        apply_view_state(redraw=redraw)

    def set_mode(new_mode: str, redraw: bool = True):
        if tiled_enabled and new_mode in ("overlay", "tiled"):
            play["mode"] = new_mode
            apply_view_state(redraw=redraw)

    def toggle_mode(_event=None):
        if tiled_enabled:
            set_mode("tiled" if play["mode"] == "overlay" else "overlay", redraw=True)

    def toggle_hue(_event=None):
        play["hue_mode"] = not play["hue_mode"]
        apply_view_state(redraw=True)

    def on_trail_text_change(text: str):
        trail_ghost.set_visible(len(text.strip()) == 0)

    def on_trail_submit(text: str):
        stripped = text.strip()
        trail_ghost.set_visible(len(stripped) == 0)
        if not stripped:
            play["trail_steps"] = None
            return
        try:
            val = int(stripped)
            if val >= 0:
                play["trail_steps"] = val
        except ValueError:
            pass

    if tiled_enabled:
        mode_btn.on_clicked(toggle_mode)
    for i, btn in enumerate(focus_btns):
        btn.on_clicked(lambda _ev, idx=i: set_focus(idx, redraw=True))
    trail_box.on_text_change(on_trail_text_change)
    trail_box.on_submit(on_trail_submit)

    def request_stop_all():
        for s, lv in zip(sources, is_live_list):
            if lv:
                s.request_stop()

    def on_key(event):
        if getattr(trail_box, "capturekeystrokes", False):
            return
        foc = play["focus"]
        n_ready_foc = sources[foc].status()[0] if is_live_list[foc] else n_totals[foc]
        if event.key == " ":
            play["paused"] = not play["paused"]
        elif event.key == "right" and n_ready_foc > 0:
            play["frame"] = min(play["frame"] + 10, n_ready_foc - 1)
        elif event.key == "left" and n_ready_foc > 0:
            play["frame"] = max(play["frame"] - 10, 0)
        elif event.key == "tab":
            set_focus(play["focus"] + 1, redraw=True)
        elif event.key == "m":
            toggle_mode()
        elif event.key == "c":
            toggle_hue()
        elif event.key and event.key.isdigit():
            idx = int(event.key) - 1
            if 0 <= idx < n_cars:
                set_focus(idx, redraw=True)

    def on_close(_event):
        request_stop_all()

    def _resolve_scrub_frame(xdata: float) -> int | None:
        foc = play["focus"]
        n_ready_foc = sources[foc].status()[0] if is_live_list[foc] else n_totals[foc]
        if n_ready_foc <= 0:
            return None
        return int(np.clip(round(float(xdata) / cfgs[foc].dt), 0, n_ready_foc - 1))

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)
    scrubber = TimelineScrubber(fig, (ax_v, ax_a, ax_delta, ax_prof), play, _resolve_scrub_frame)

    def _active_artists():
        if play["mode"] == "overlay":
            return tuple([*common_artists, *overlay_artists])
        return tuple([*common_artists, *tile_dynamic_artists])

    apply_view_state(redraw=False)
    fig.canvas.draw()

    def init():
        return _active_artists()

    def _update_inner(_tick: int):
        if interrupted["flag"]:
            plt.close(fig)
            return _active_artists()

        datas = [_read_source_arrays(sources[i], cfgs[i], n_totals[i]) for i in range(n_cars)]
        readys = [d["n_ready"] for d in datas]
        all_done = all(d["done"] for d in datas)
        foc = play["focus"]

        if max(readys) == 0:
            errs = [d["err"] for d in datas if d["err"] is not None]
            hud_text.set_text(f"ERROR: {errs[0]}" if errs else f"Generating step 0/{max(n_totals)}...")
            return _active_artists()

        if (readys != play["last_ready"]) or (foc != play["last_focus_plotted"]):
            peak_ms = 0.0
            for i in range(n_cars):
                nr = readys[i]
                is_foc = i == foc
                lw = (1.0 if is_foc else 0.55) * lw_scale
                alpha = 1.0 if is_foc else 0.72
                if nr > 0:
                    ts = t_alls[i][:nr]
                    d = datas[i]
                    v_lines[i].set_data(ts, d["states"][:nr, 3])
                    a_lines[i].set_data(ts, d["controls"][:nr, 0])
                    steer_lines[i].set_data(ts, np.rad2deg(d["states"][:nr, 4]))
                    solve_lines[i].set_data(ts, d["solve_ms"][:nr])
                    peak_ms = max(peak_ms, float(np.max(d["solve_ms"][:nr])))
                for ln in (v_lines[i], a_lines[i], steer_lines[i], solve_lines[i]):
                    ln.set_linewidth(lw)
                    ln.set_alpha(alpha)

            nr_f = readys[foc]
            if nr_f > 0:
                df = datas[foc]
                ts_f = t_alls[foc][:nr_f]
                vt_focus_line.set_data(ts_f, df["v_theta"][:nr_f])
                vs_f = df["states"][:nr_f, 3]
                power_focus_line.set_data(ts_f, np.minimum(cfgs[foc].max_accel, cfgs[foc].power_to_mass / (vs_f + 0.1)))
            else:
                vt_focus_line.set_data([], [])
                power_focus_line.set_data([], [])

            cur_ymax = ax_prof.get_ylim()[1]
            if peak_ms > 0.95 * cur_ymax:
                ax_prof.set_ylim(0.0, max(dt_ms_ref * 1.15, peak_ms * 1.15))
                fig.canvas.draw()

            play["last_ready"] = list(readys)
            play["last_focus_plotted"] = foc

        foc_ready = readys[foc]
        frame_view = min(play["frame"], max(0, foc_ready - 1))
        trail_steps = play["trail_steps"]
        t_start = 0 if trail_steps is None else max(0, frame_view - trail_steps)

        unready_flags = [not (foc_ready > 0 and frame_view < readys[i]) for i in range(n_cars)]
        if unready_flags != play["btn_unready"]:
            apply_button_unready_styles(unready_flags)
            play["btn_unready"] = list(unready_flags)
            fig.canvas.draw()

        if play["mode"] == "overlay":
            if foc_ready > 0:
                df = datas[foc]
                changed = replayers[foc].sync(frame_view, df)
                if changed or play["ov_grid_car"] != foc or play["ov_grid_frame"] != frame_view:
                    ov_ctx.occ_img.set_data(replayers[foc].grid.to_rgb())
                    play["ov_grid_car"] = foc
                    play["ov_grid_frame"] = frame_view
                ov_ctx.update_overlays(
                    df, cfgs[foc], frame_view, u_bspline_lists[foc],
                    start_i=t_start, update_circle_radius=True,
                )
            else:
                ov_ctx.clear_overlays()

            for i in range(n_cars):
                splits = ov_split_targets if i == foc else None
                if unready_flags[i]:
                    ov_cars[i].clear(split_targets=splits)
                    continue
                use_hue = True if i != foc else play["hue_mode"]
                ov_cars[i].update(
                    datas[i], cfgs[i], frame_view, start_i=t_start,
                    use_hue=use_hue, split_targets=splits,
                )
        elif tiled_enabled:
            for i in range(n_cars):
                t_ctx, t_car_art, t_unready_hatch = tile_entries[i]
                if unready_flags[i]:
                    t_ctx.clear_overlays()
                    t_car_art.clear()
                    t_unready_hatch.set_visible(True)
                    continue
                d = datas[i]
                t_unready_hatch.set_visible(False)
                if replayers[i].sync(frame_view, d):
                    t_ctx.occ_img.set_data(replayers[i].grid.to_rgb())
                t_ctx.update_overlays(d, cfgs[i], frame_view, u_bspline_lists[i], start_i=t_start)
                t_car_art.update(d, cfgs[i], frame_view, start_i=t_start, use_hue=play["hue_mode"])

        t_now = t_alls[foc][frame_view] if foc_ready > 0 else 0.0
        for cur in (cursor_v, cursor_a, cursor_delta, cursor_prof):
            cur.set_xdata([t_now, t_now])

        hud_text.set_text(
            _format_comparison_hud(
                datas, readys, unready_flags, car_names, track_lens, periodics,
                t_now, foc, frame_view, all_done, n_totals, play["paused"],
            )
        )

        if not play["paused"]:
            if frame_view < foc_ready - 1:
                play["frame"] = frame_view + 1
            elif datas[foc]["done"] and foc_ready > 0:
                play["frame"] = 0

        return _active_artists()

    anim, wrapped_update = setup_blitted_animation(
        fig, init, _update_inner, _active_artists, interval_ms=int(cfgs[0].dt * 1000)
    )

    fig._compare_ctrl = {
        "set_mode": set_mode,
        "set_focus": set_focus,
        "toggle_mode": toggle_mode,
        "toggle_hue": toggle_hue,
        "on_trail_text_change": on_trail_text_change,
        "on_trail_submit": on_trail_submit,
        "on_trail_change": on_trail_submit,
        "on_mouse_press": scrubber.on_mouse_press,
        "on_mouse_move": scrubber.on_mouse_move,
        "on_mouse_release": scrubber.on_mouse_release,
        "init": init,
        "update": wrapped_update,
        "play": play,
        "hud_text": hud_text,
        "focus_btn_hatches": focus_btn_hatches,
        "focus_btns": focus_btns,
        "trail_box": trail_box,
        "trail_ghost": trail_ghost,
        "ov_car_patches": [c.car_patch for c in ov_cars],
        "ov_trails": [c.trail for c in ov_cars],
        "ov_vis_grad": ov_ctx.vis_grad,
        "ov_static_walls": ov_ctx.static_walls,
        "ov_center_line": ov_ctx.center_line,
        "ax_car_legend": ax_car_legend,
        "ax_v": ax_v,
        "ax_a": ax_a,
        "ax_delta": ax_delta,
        "ax_prof": ax_prof,
        "v_lines": v_lines,
        "a_lines": a_lines,
        "steer_lines": steer_lines,
        "solve_lines": solve_lines,
        "tile_bundle": tile_bundle,
        "tiled_enabled": tiled_enabled,
        "anim": anim,
    }

    show_with_sigint(fig, request_stop_all, interrupted)
    return anim


def _print_comparison_summary(results: list[dict]) -> None:
    print("\n--- Side-by-Side Comparison Summary ---")
    for res in results:
        if len(res["time"]) == 0:
            continue
        cfg = res["cfg"]
        laps = res["progress"][-1] / res["track_length"]
        n_col = int(np.sum(res["collisions"]))
        n_fs = int(np.sum(res["failsafe_mode"] > 0))
        print(
            f"  [{cfg.car_name}] dist={res['progress'][-1]:.1f}m ({laps:.2f} laps) | "
            f"min_clr={np.min(res['min_clearance']):+.3f}m (col={n_col}, fs={n_fs}) | "
            f"v_max={np.max(res['states'][:, 3]):.2f}m/s | "
            f"mpc_mean={np.mean(res['solve_times_ms']):.1f}ms | "
            f"sfc_mean={np.mean(res['planner_times_ms']):.1f}ms"
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 8 Live & Resumable Zero-Rebuild MPCC Visualizer")
    parser.add_argument("--load", type=str, default=None, help="Load & resume simulation from .npz file")
    parser.add_argument("--save", type=str, default=None, help="Save checkpoints to .npz path (default: sim_save.npz or --load path)")
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint saving")
    parser.add_argument("--no-resume", action="store_true", help="View a loaded file without generating more steps")
    parser.add_argument("--track", type=str, default=None, help="Track type: wide_circuit, forked_track, simple_forked_track, blind_loop, dead_end, rectangle, figure8")
    parser.add_argument("--obstacles", action="store_true", help="Enable interior circular obstacles on wide_circuit / forked_track")
    parser.add_argument("--duration", type=float, default=None, help="Target simulation duration [s] (can extend a loaded run)")
    parser.add_argument("--save-every", type=int, default=10, help="Checkpoint interval in simulation steps")
    parser.add_argument("--event-log", type=str, default=None, help="Path for simulation event text log")
    parser.add_argument("--no-event-log", action="store_true", help="Disable simulation event text log")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare 2+ saved .npz checkpoints side-by-side")
    parser.add_argument("--compare-preset", choices=["sfc", "sfc_poly", "sfc_algo", "smooth", "wall", "vis", "tail", "cubic_cushion"], default=None, help="Run a live multi-car A/B comparison preset")
    parser.add_argument("--car", action="append", default=None, help="Repeatable car override for live comparison, e.g. 'name=With SFC,use_sfcs=true'")
    parser.add_argument("--view-mode", choices=["overlay", "tiled"], default="overlay", help="Initial comparison view mode")
    parser.add_argument("--enable-tiled-view", action="store_true", help="Enable deprecated separate-world tiled comparison view")
    parser.add_argument("--show-track-outline", action="store_true", help="Show ground-truth track walls on the map")
    parser.add_argument("--show-track-spline", action="store_true", help="Show ground-truth track centerline spline on the map")
    parser.add_argument("--show-footprint-circles", action="store_true", help="Show 3-circle collision footprint overlay on the map")
    parser.add_argument("--match-car-color", action="store_true", help="Match driven trail and MPC horizon hue to each car's color")
    parser.add_argument("--kamm", action="store_true", help="Show Kamm's circle panel (single-car mode)")
    parser.add_argument("--graph-line-width", type=float, default=None, help="Base telemetry graph line width in pt (default from VisualConfig)")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    visual = VisualConfig()
    if args.enable_tiled_view:
        visual.enable_tiled_view = True
    if args.show_track_outline:
        visual.show_track_outline = True
    if args.show_track_spline:
        visual.show_track_spline = True
    if args.show_footprint_circles:
        visual.show_footprint_circles = True
    if args.match_car_color:
        visual.match_path_color_to_car = True
    if args.kamm:
        visual.show_kamm_circle = True
    if args.graph_line_width is not None:
        visual.graph_line_width = args.graph_line_width

    if args.compare:
        if len(args.compare) < 2:
            parser.error("--compare requires at least 2 .npz checkpoint paths.")
        comp_sources = [_checkpoint_to_source_dict(load_checkpoint(p)) for p in args.compare]
        animate_comparison(
            comp_sources,
            view_mode=args.view_mode,
            match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
            enable_tiled_view=visual.enable_tiled_view,
            visual=visual,
        )
        _print_comparison_summary(comp_sources)
        return

    if args.compare_preset or args.car:
        world = WorldConfig()
        if args.track is not None:
            world.track_type = args.track
        if args.obstacles:
            world.add_obstacles = True
        if args.duration is not None:
            world.sim_duration = args.duration

        base_car = CarConfig()
        if args.no_event_log:
            base_car.enable_event_log = False

        if args.compare_preset:
            cars = make_comparison_cars(args.compare_preset, base_car=base_car)
        else:
            cars = [parse_car_spec(spec, idx, base_car=base_car) for idx, spec in enumerate(args.car)]
        if len(cars) < 2:
            parser.error("Live comparison requires at least 2 cars (use --compare-preset or 2+ --car flags).")

        save_prefix = None if args.no_save else (args.save or "sim_compare")
        bufs, workers = start_multi_live_simulation(
            world,
            cars,
            visual=visual,
            save_prefix=save_prefix,
            save_every=args.save_every,
            event_log_prefix=args.event_log,
        )
        try:
            animate_comparison(
                bufs,
                view_mode=args.view_mode,
                match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
                enable_tiled_view=visual.enable_tiled_view,
                visual=visual,
            )
        except KeyboardInterrupt:
            print("\nInterrupted by user; saving checkpoints...")
        finally:
            for b in bufs:
                b.request_stop()
            for w in workers:
                w.join(timeout=5.0)
        _print_comparison_summary([b.to_dict() for b in bufs])
        return

    cfg = SimConfig()
    if args.track is not None:
        cfg.track_type = args.track
    if args.obstacles:
        cfg.add_obstacles = True
    if args.no_event_log:
        cfg.enable_event_log = False
    cfg = SimConfig.from_parts(cfg.world_config(), cfg.car_config(), visual)

    save_path = None if args.no_save else (args.save or args.load or "sim_save.npz")
    buf, worker = start_live_simulation(
        cfg=cfg,
        save_path=save_path,
        resume_from=args.load,
        target_duration=args.duration,
        save_every=args.save_every,
        generate=not args.no_resume,
        event_log_path=args.event_log,
    )

    try:
        animate_results(
            buf,
            show_kamm_circle=visual.show_kamm_circle,
            match_car_color=True if args.match_car_color else None,
            visual=visual,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving checkpoint...")
    finally:
        if worker is not None:
            buf.request_stop()
            worker.join(timeout=5.0)

    res = buf.to_dict()
    if len(res["time"]) > 0:
        a_tot = np.hypot(res["controls"][:, 0], res["a_lat"])
        laps = res["progress"][-1] / res["track_length"]
        n_col = int(np.sum(res["collisions"]))
        print(
            f"Stopped/Done ({res['cfg'].track_type}, {len(res['time'])}/{buf.n_steps} steps). "
            f"Dist: {res['progress'][-1]:.1f} m ({laps:.2f} laps) | "
            f"Mapped free: {res['mapped_free_area'][-1]:.1f} m^2 | "
            f"Min 3-circle clr: {np.min(res['min_clearance']):+.3f} m (col={n_col}) | "
            f"Peak |a|: {np.max(a_tot):.2f}/{res['cfg'].mu * res['cfg'].g:.2f} m/s^2 | "
            f"Mean solve: {np.mean(res['solve_times_ms']):.2f} ms | "
            f"Mean plan/SFC: {np.mean(res['planner_times_ms']):.2f} ms"
        )


if __name__ == "__main__":
    main()
