# Stage 8 — Forked Tracks & Multi-Branch Wall Union

This document consolidates the final implementation of `stage_8_forked_track/` at stage closure, capturing both the active architecture/defaults and every upgrade introduced since Stage 7 (`stage_7_blind_cornering`).

---

## Overview

Stage 8 introduces multi-branch forked track topologies to prepare the stack for **Stage 9 (Dual D\* Lite online exploration)** without breaking Stage 7's zero-rebuild MPCC pipeline or adding third-party geometry libraries. Rather than representing a track solely as a single `(left, right)` boundary ribbon, Stage 8 generalizes track authoring to sets of spline branches compiled into unified closed wall polylines (`wall_polylines`) via signed-distance-field (SDF) union and Ramer–Douglas–Peucker (RDP) simplification.

Two selectable forked tracks are added alongside `"wide_circuit"` (which remains the default for regression comparisons):
- **`simple_forked_track`** *(Phase 1, renamed from `deceptive_fork`)*: Uniform `12.0 m` road width, evenly spaced horizontal legs, uniform `R = 12.0 m` circular arcs, and unobstructed roads.
- **`forked_track`** *(Phase 2)*: Smooth $C^2$ cubic B-spline variant with a strictly horizontal bottom starting straight, non-horizontal/non-vertical remaining paths, smooth width variation, visible interior island walls ($\ge 1.0\text{ m}$), and 5 toggleable interior circular obstacles.

Both tracks place **Branch 1 (the longer 3-hairpin switchback loop)** as the primary reference spline and **Branch 2 (the shorter East shortcut)** as a secondary non-reference branch, creating a benchmark where a static-spline controller follows the long loop while an online exploring planner (Stage 9) can discover and exploit the shortcut.

---

## Upgrades Since Stage 7

### Multi-Spline Wall Union Architecture (`world.py`)
- **SDF Ribbon Union & Simplification:** Added `_rdp_simplify_open()`, `_rdp_simplify_closed()`, and `compile_multi_branch_walls(branches, grid_res=0.20, simplify_tol=0.03)`. Each spline branch is evaluated as a signed distance field (supporting both uniform and asymmetric `hw_left`/`hw_right` profiles), combined via $\text{sdf} = \min_b \text{sdf}_b$, extracted at the zero-level contour using `matplotlib`'s bundled `contourpy`, and simplified into closed `wall_polylines` (outer perimeter + interior islands).
- **Unified Downstream Wall Consumers:** Added `track_wall_points(track)` and updated `build_wall_segments(track)` and `OccupancyGrid.from_track()` to consume `wall_polylines` when present while preserving the `left`/`right` fallback for single-ribbon tracks (`wide_circuit`, `blind_loop`, `dead_end`, `rectangle`, `figure8`).

### New Forked Track Generators (`world.py`)
- **Phase 1 — `generate_simple_forked_track()` (`"simple_forked_track"`):**
  - Uniform `12.0 m` path width (`hw_left = hw_right = 6.0 m`), four evenly spaced horizontal legs (`y = 0, 24, 48, 72 m`), uniform `R = 12.0 m` turns/hairpins, and `12.0 m` edge-to-edge island gaps everywhere (including between both East hairpins' outer walls at `x = 138` and the East shortcut's West wall at `x = 150`).
  - Compiles into 3 closed, finite `wall_polylines` (`290` wall segments, bbox `x ∈ [-6.00, 162.00]`, `y ∈ [-6.00, 78.00]`), unobstructed (`obstacles` empty).
  - **Branch 1 (primary reference spline, periodic):** Long 3-hairpin switchback loop = `582.79 m` (start at `(48.0, 0.0)` heading East).
  - **Branch 2 (East shortcut, open):** `133.70 m` fork-to-merge along `x = 156` (`435.40 m` implied full shortcut lap).
- **Phase 2 — `generate_forked_track()` (`"forked_track"`):**
  - Smooth $C^2$ uniform cubic B-spline realization of the same two-branch topology; compiles into 3 closed, finite `wall_polylines` (`535` wall segments, bbox `x ∈ [-8.67, 172.85]`, `y ∈ [-6.68, 86.80]`).
  - **Strictly horizontal bottom starting straight:** Collinear control points along `y = 0.0` (`max |y| = 0.000e+00 m` across `x ∈ [35, 95]`); start at `(64.00, 0.00)`, `psi = 0.000 deg` (`4.47 m` 3-circle clearance with obstacles enabled).
  - **Non-horizontal / non-vertical remaining paths:** Lower-infield `y_ptp = 3.35 m`, upper-infield `y_ptp = 3.62 m`, top `y_ptp = 2.26 m`, West return `x_ptp = 3.03 m`, East shortcut `x_ptp = 3.21 m`.
  - **Branch lengths & exact junction matching:** Branch 1 (primary reference spline) = `586.20 m` (fork-to-merge `305.69 m`); Branch 2 (East shortcut) evaluates on `u2 ∈ [0, M2 - 3]` with `±12 m` tangent control arms at `p_fork`/`p_merge` and blends `hw_left`/`hw_right` linearly between Branch 1's exact junction half-widths (`167.76 m` connector / `448.27 m` implied full shortcut lap; zero outer-wall notch).
  - **Smooth width variation:** Branch 1 `10.79–13.71 m` (`hw_left ∈ [4.90, 7.10] m`, `hw_right ∈ [5.01, 6.93] m`); Branch 2 `11.05–11.75 m` (`hw_left ∈ [5.34, 6.70] m`, `hw_right ∈ [4.97, 6.15] m`).
  - **Visible interior island walls:** Minimum thickness (skipping `8 m` along perimeter) = `5.88 m` (Island A) and `4.81 m` (Island B); minimum gap between islands = `10.79 m`; minimum distance near Y-junction tips (skipping `2 m`) = `1.99 m` / `1.45 m` (exceeding the `1.0 m` requirement everywhere).
  - **Circular obstacles (`add_obstacles = True`):** 5 off-center obstacles (`r = 1.70–1.90 m`) placed along Branch 1 and Branch 2 via spline-normal offsets (`edge-to-nearest-wall = 0.89–1.21 m`; centerline 3-circle wall clearance: Branch 1 = `3.725 m`, Branch 2 = `3.932 m`).
  - **Verified headless simulation (`12 s`, `add_obstacles = True`):** `60` ticks, `105.8 m` driven, `min_clr = +1.922 m`, `0` collisions, `59/60` converged (1 `Maximum_Iterations_Exceeded` at `k = 56` entering the East hairpin, cleanly recovered on `k = 57` after 1 `SHIFTED` tick).

### Pipeline, Persistence & Visualization Upgrades
- **Simulation Plumbing (`sim.py`):** Extended `_unpack_track_spec()` and `_sample_track_from_spline()` to forward `wall_polylines` and secondary `branch_centers` (`branches[1:]`) into the sampled `track` dict. `LidarSensor` and `compute_min_wall_clearance()` automatically operate on the compiled `(wall_P, wall_Q)` segments without multi-branch special cases.
- **Pickle-Free Multi-Polyline Checkpointing (`save_load.py`):** Added `_pack_polylines()` / `_unpack_polylines()` to serialize optional `track_wall_polylines_{pts,lens}` and `track_branch_centers_{pts,lens}` into `.npz` checkpoints with `allow_pickle=False`, preserving full backward compatibility with Stage 7 checkpoints.
- **Multi-Branch & Legend Rendering (`viz_components.py`, `visualize.py`):**
  - `MapContextArtists` renders all compiled `wall_polylines` when `show_track_outline = True` (falling back to `left`/`right`) and dashed secondary `branch_center_lines` when `show_track_spline = True` (included in blitted artist lists).
  - Map axis limits (`xlim`/`ylim`) in both single-car and comparison dashboards now use `track_wall_points()` so secondary branches and islands are always framed cleanly.
  - Repositioned the map legend **vertically above the topmost rendered map cells** in both `animate_results()` (`loc="lower center"`, `bbox_to_anchor=(0.5, 1.02)`, `ncol=4`, `fontsize=6.8`) and `animate_comparison()` (`loc="lower center"`, `bbox_to_anchor=(0.5, 1.01)`, `ncol=min(n_cars + 1, 4)`, `fontsize=7.2`), keeping both legends **non-animated** (outside blitted `FuncAnimation` artist lists) so legends are never clipped outside the axes bbox, and syncing `ov_legend.set_visible(is_ov)` when toggling Overlay vs. Tiled view.
- **Shared Visualization Core (`viz_common.py`) & Localhost Web Visualizer (`visualize_web.py`):**
  - Consolidated shared backend-agnostic visualization logic (`VizSession`, `PlaybackState`, CLI parser/session runner, HUD formatting, summary printers, telemetry/Kamm data preparation, overlay & car-frame extraction, and `OccupancyGridReplayer`) into `viz_common.py`, keeping `visualize.py` (+ `viz_components.py`) and `visualize_web.py` as thin display backends.
  - Added a second visualization frontend (`serve_results()` / `serve_comparison()`) that serves the identical Stage 8 dashboard to a local webpage (`http://127.0.0.1:8080` by default) using Python's built-in `ThreadingHTTPServer` and HTML5 Canvas 2D (zero third-party web framework or Matplotlib dependencies), with occupancy-grid PNG preloading and last-ready per-slot image fallback to prevent white flashes between frames.
  - Mirrors `visualize.py` across single-car live/playback mode (2D map, pure-greyscale occupancy grid, walls/obstacles, SFC polygons, local B-spline, active-perception sticks, horizon, contingency tail, LiDAR hits, 3-circle footprint, 4 stacked telemetry panels, optional Kamm's Circle) and multi-car comparison mode (Overlay & optional Tiled views, focus buttons, trail-length filter, consolidated car legend strip, click/drag timeline scrubbing, and full keyboard shortcut parity).
  - Supports all `visualize.py` CLI flags plus `--host`, `--port`, `--no-open`, `--start-frame`, and `--paused`, and was visually verified against `visualize.py` via side-by-side screenshots on saved `forked_track` runs.
- **CLI & Config Updates (`config.py`, `viz_common.py`, `visualize.py`, `visualize_web.py`):** Updated `WorldConfig.track_type` documentation and `--track` / `--obstacles` CLI help strings for `"forked_track"` and `"simple_forked_track"` (`"deceptive_fork"` is rejected as unknown).

---

## Core Stack Carried Forward from Stage 7

The Stage 7 control, safety, perception, and benchmarking stack carries forward unchanged:
- **Zero-Rebuild Algebraic B-Spline MPCC (`mpc.py`):** 5-state kinematic bicycle (`[px, py, psi, v, delta]`), Kamm's circle slack, power curve, steering rate limit (`50 deg/s`), native parametric `ca.bspline` driven by `opti.parameter(2, M)` (`bspline_n_ctrl = 75`, `bspline_ctrl_ds = 3.0 m`, `bspline_n_back = 3`, `bspline_smooth_iters = 0`).
- **Convex Polygon SFCs (`world.py`, `mpc.py`):** Spline-indexed tangent half-space clipping (`use_sfcs = True`, `sfc_expansion_mode = "polygon_decomp"`, `sfc_k_max = 8`, `sfc_station_ds = 5.0 m`), shared across racing horizon and contingency tail knots, with $C^2$-smooth speed-dependent wall cushion (`w_wall = 40.0`).
- **Anti-ICS Contingency Braking Tail & Failsafe Ladder (`mpc.py`, `sim.py`):** Embedded coarse braking tail (`use_contingency_tail = True`, `contingency_knots = 10`, `contingency_dt = 0.6 s`, 2-substep RK4), horizon-scaled exact-penalty slacks across `total_horizon_knots`, terminal heading alignment (`e_psi_term_max`), deceleration-seeded `FAILSAFE_BRAKE` fallback, and delayed-shift physics-coupled active perception (`vis_shift_gamma = 0.5`, `vis_shift_k_safe = 2`, `vis_shift_max = 15.0 m`).
- **2D LiDAR & Raw Occupancy Grid (`world.py`):** 270 rays / `270 deg` FOV, `50.0 m` range, angular ray jitter, and geometric wedge rasterization into a raw `0.25 m` clamped log-odds `OccupancyGrid`.
- **Diagnostics & Multi-Car Benchmarking (`save_load.py`, `sim.py`, `viz_common.py`, `viz_components.py`, `visualize.py`, `visualize_web.py`):** Split `WorldConfig`/`CarConfig`/`VisualConfig` (with `SimConfig` facade), immediate-flush `SimEventLogger`, pure-greyscale occupancy rendering, 4-panel telemetry with `TimelineScrubber`, and single-world Overlay multi-car comparison (`--compare-preset`, `--car`, `--compare`).

---

## Module Structure

```text
config.py          -> WorldConfig, VisualConfig, CarConfig, SimConfig facade, presets/parser
world.py           -> Multi-branch track generators, contourpy SDF wall union, LidarSensor,
                      OccupancyGrid (wedges), local B-spline, polygon SFCs, LOS probes
save_load.py       -> Atomic .npz save/resume (pickle-free polyline packing), LiveSimBuffer, SimEventLogger
mpc.py             -> Zero-rebuild CasADi/IPOPT KinematicMPCC + contingency braking tail + failsafe controller
sim.py             -> Single-car and multi-car live/offline simulation loops & event logging
viz_common.py      -> Shared backend-agnostic viz core: CLI/session setup, PlaybackState, HUD/summaries,
                      telemetry/Kamm prep, overlay/car extraction, OccupancyGridReplayer
viz_components.py  -> Matplotlib-specific artists (multi-polyline walls & secondary branches), TimelineScrubber
visualize.py       -> Thin Matplotlib single-car and Overlay comparison backend, CLI entry point
visualize_web.py   -> Thin localhost HTML5 Canvas single-car and Overlay comparison backend, CLI entry point
```

Dependency flow: `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `sim.py` $\rightarrow$ `viz_common.py` $\rightarrow$ `viz_components.py` / `visualize.py` / `visualize_web.py`.

---

## Selectable Tracks & Key Defaults (`config.py`)

Selectable `WorldConfig.track_type` values: `"wide_circuit"` *(default)*, `"forked_track"`, `"simple_forked_track"`, `"blind_loop"`, `"dead_end"`, `"rectangle"`, `"figure8"`.

| Category | Setting | Default |
|---|---|---|
| World | `track_type` / `add_obstacles` | `"wide_circuit"` / `True` |
| Clock & Grid | `dt` / `sim_duration` / `grid_res` | `0.2 s` / `120.0 s` / `0.25 m` |
| Vehicle | `wheelbase` / `max_steer` / `max_steer_rate` | `2.5 m` / `35 deg` / `50 deg/s` |
| Limits | `max_accel` / `max_brake` / `power_to_mass` / `mu` | `4.5 m/s^2` / `-6.0 m/s^2` / `44.0 W/kg` / `0.80` |
| Footprint | `circle_offsets` / `circle_radius` / `wall_hard_pad` | `(0.1333, 1.2, 2.2667) m` / `0.962 m` / `0.05 m` |
| Horizon & Tail | `horizon` / `use_contingency_tail` / `contingency_knots` / `contingency_dt` | `20` / `True` / `10` / `0.6 s` |
| B-Spline | `bspline_n_ctrl` / `bspline_ctrl_ds` / `bspline_n_back` / `bspline_smooth_iters` | `75` / `3.0 m` / `3` / `0` |
| SFCs | `use_sfcs` / `sfc_expansion_mode` / `sfc_k_max` / `sfc_station_ds` | `True` / `"polygon_decomp"` / `8` / `5.0 m` |
| Wall Cushion | `w_wall` / `wall_margin_base` / `wall_margin_tau` | `40.0` / `0.15 m` / `0.08 s` |
| Active Perception | `vis_shift_gamma` / `vis_shift_k_safe` / `vis_shift_max` | `0.5` / `2` / `15.0 m` |
| LiDAR | `lidar_n_rays` / `lidar_fov_deg` / `lidar_range` | `270` / `270 deg` / `50.0 m` |
| Visuals | `enable_tiled_view` / `show_track_outline` / `show_track_spline` / `show_footprint_circles` | `False` / `False` / `False` / `False` |
| Visuals | `match_path_color_to_car` / `show_kamm_circle` / `graph_line_width` | `False` / `False` / `1.5 pt` |

---

## CLI Usage

```bash
# Phase 2 varied forked track with circular obstacles and ground-truth overlays (Matplotlib)
python stage_8_forked_track/visualize.py --track forked_track --obstacles --show-track-outline --show-track-spline

# Same dashboard rendered to a localhost webpage (http://127.0.0.1:8080)
python stage_8_forked_track/visualize_web.py --track forked_track --obstacles --show-track-outline --show-track-spline

# Phase 1 uniform 12 m baseline forked track
python stage_8_forked_track/visualize.py --track simple_forked_track --show-track-outline --show-track-spline

# Stage 7 regression track (default)
python stage_8_forked_track/visualize.py --track wide_circuit --show-track-outline --show-track-spline

# Multi-car A/B comparison on forked_track (Matplotlib or Web)
python stage_8_forked_track/visualize.py --track forked_track --compare-preset tail
python stage_8_forked_track/visualize_web.py --compare run_a.npz run_b.npz --show-track-outline --show-track-spline --port 8080

# Load and inspect a saved checkpoint without resuming (Matplotlib or Web)
python stage_8_forked_track/visualize.py --load sim_save.npz --no-resume
python stage_8_forked_track/visualize_web.py --load sim_save.npz --no-resume --port 8080
```

---

## Known Limitations & Stage 9 Handoff

- **Static Reference Spline Only:** `sim.py` still drives off Branch 1's static ground-truth `ReferenceSpline` (`build_local_bspline()`, `compute_spline_frontier()`, `estimate_visibility_gradient()` in `world.py`), so the car does not yet branch onto the shorter East shortcut on `simple_forked_track` or `forked_track`. Replacing this bridge with an online Dual D\* Lite planner (`planner.py`) is the focus of **Stage 9 (`stage_9_d_star/`)**.
- **Hairpin Solver Sensitivity:** In the `12 s` headless `forked_track` check, tick `k = 56` entering the East hairpin hit `Maximum_Iterations_Exceeded` (`iter = 150`) and recovered in 1 `SHIFTED` tick; monitor hairpin/obstacle SFC stiffness once D\* Lite routes through dynamic branches.
- **Stage 9 Planning Context & Backlog:** See [`handoff.md`](handoff.md) for the full Stage 8 $\rightarrow$ Stage 9 interface contract and design questions, and the root [`README.md`](../README.md) `## TODO` section for open cross-stage engineering items.
