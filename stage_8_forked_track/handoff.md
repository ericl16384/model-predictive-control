# Stage 8 → Stage 9 Planning & Context Handoff (Dual D* Lite Planner & Dynamic Corridors)

> **Purpose:** Load this file alongside root [`README.md`](../README.md) and the `stage_8_forked_track/` codebase (`config.py`, `world.py`, `mpc.py`, `save_load.py`, `sim.py`, `viz_components.py`, `visualize.py`) to plan **Stage 9 (`planner.py`)** in a fresh chat.

*(Note: Stage 8's folder was renamed from `stage_8_deceptive_fork/` to `stage_8_forked_track/`.)*

---

## 1. Current Baseline (End of Stage 8 — `stage_8_forked_track/`)

### Module Structure & Dependency Chain
```
config.py          -> WorldConfig, VisualConfig, CarConfig, SimConfig facade, presets/parser
world.py           -> Multi-branch track generators, contourpy SDF wall union, LidarSensor,
                      OccupancyGrid (wedge rasterization), Stage 7/8 pre-planner bridge helpers
mpc.py             -> Zero-rebuild CasADi/IPOPT KinematicMPCC + contingency braking tail + failsafe
[planner.py]       -> PLANNED in Stage 9 (Dual D* Lite, inflated mask, spline fit, SFCs)
sim.py             -> Single-car and multi-car live/offline simulation loops & event logging
viz_common.py      -> Shared backend-agnostic viz core (CLI/session, PlaybackState, HUD/summaries, telemetry/overlays)
viz_components.py  -> Matplotlib-specific artists (multi-polyline walls & branches), TimelineScrubber
visualize.py       -> Thin Matplotlib single-car and Overlay comparison backend, CLI entry point
visualize_web.py   -> Thin localhost HTML5 Canvas single-car and Overlay comparison backend, CLI entry point
```

Active chain: `config.py` → `world.py` / `save_load.py` / `mpc.py` → `sim.py` → `viz_common.py` → `viz_components.py` / `visualize.py` / `visualize_web.py`.  
Stage 9 inserts `planner.py` between `world.py` / `save_load.py` / `mpc.py` and `sim.py`.

### Stage 8 Upgrades Since Stage 7
- **Multi-Spline SDF Wall Union (`world.py`):**
  - Added iterative Ramer-Douglas-Peucker simplification (`_rdp_simplify_open`, `_rdp_simplify_closed`) and `compile_multi_branch_walls(branches, grid_res=0.20, simplify_tol=0.03)` using `contourpy` zero-level contour extraction on `sdf = min_b sdf_b` (supports uniform and asymmetric `hw_left`/`hw_right`).
  - Added `track_wall_points(track)` and updated `build_wall_segments(track)` and `OccupancyGrid.from_track()` to consume `wall_polylines` when present while preserving `left`/`right` fallback for single-ribbon tracks.
- **`simple_forked_track` (Phase 1 baseline, renamed from `deceptive_fork`):**
  - Uniform `12.0 m` road width (`hw_left = hw_right = 6.0 m`), four evenly spaced horizontal legs (`y = 0, 24, 48, 72 m`), uniform `R = 12.0 m` hairpins/turns, and `12.0 m` edge-to-edge island gaps everywhere (including between both East hairpins' outer walls at `x = 138` and the East shortcut's West wall at `x = 150`).
  - Compiles into 3 closed, finite `wall_polylines` (`290` segments, bbox `x ∈ [-6.00, 162.00]`, `y ∈ [-6.00, 78.00]`), unobstructed (`obstacles` empty).
  - **Branch 1 (primary reference spline, periodic):** long 3-hairpin switchback loop = `582.79 m` (start at `(48.0, 0.0)`).
  - **Branch 2 (non-reference East shortcut, open):** `133.70 m` fork-to-merge at `x = 156` (`435.40 m` implied full shortcut lap).
- **`forked_track` (Phase 2 varied layout):**
  - Smooth $C^2$ uniform cubic B-spline version of the same two-branch topology; compiles into 3 closed, finite `wall_polylines` (`535` segments, bbox `x ∈ [-8.67, 172.85]`, `y ∈ [-6.68, 86.80]`).
  - **Strictly horizontal bottom starting straight** (`y = 0.0`, collinear control points; `max |y| = 0.000e+00 m` across `x ∈ [35, 95]`), start at `(64.00, 0.00)`, `psi = 0.000 deg` (`4.47 m` 3-circle clearance with obstacles).
  - **Non-horizontal / non-vertical remaining paths:** `lower_in y_ptp = 3.35 m`, `upper_in y_ptp = 3.62 m`, `top y_ptp = 2.26 m`, `west x_ptp = 3.03 m`, `shortcut x_ptp = 3.21 m`.
  - **Branch lengths & exact junction matching:** Branch 1 (primary reference spline) = `586.20 m` (fork-to-merge `305.69 m`); Branch 2 (East shortcut) evaluates on `u2 ∈ [0, M2 - 3]` with `±12 m` tangent control arms at `p_fork`/`p_merge` and blends `hw_left`/`hw_right` linearly between Branch 1's exact junction half-widths (`167.76 m` connector / `448.27 m` implied full shortcut lap; zero outer-wall notch).
  - **Smooth width variation:** Branch 1 `10.79–13.71 m` (`hw_left ∈ [4.90, 7.10]`, `hw_right ∈ [5.01, 6.93]`); Branch 2 `11.05–11.75 m` (`hw_left ∈ [5.34, 6.70]`, `hw_right ∈ [4.97, 6.15]`).
  - **Visible interior islands:** min thickness (skip `8 m` along perimeter) = `5.88 m` (Island A) and `4.81 m` (Island B); min gap between islands = `10.79 m`; min dist near Y-junction tips (skip `2 m`) = `1.99 m` / `1.45 m` (all well above the `1.0 m` requirement).
  - **Circular obstacles (`add_obstacles = True`):** 5 off-center obstacles (`r = 1.70–1.90 m`) placed along Branch 1 and Branch 2 via spline-normal offsets (`edge-to-nearest-wall = 0.89–1.21 m`).
  - Centerline 3-circle wall clearance: Branch 1 = `3.725 m`, Branch 2 = `3.932 m`.
  - Verified headless 12 s simulation (`add_obstacles = True`): `60` ticks, `105.8 m`, `min_clr = +1.922 m`, `0` collisions, `59/60` converged (1 `Maximum_Iterations_Exceeded` at `k=56`, recovered on `k=57` after 1 `SHIFTED` tick).
- **Track Selection & Downstream Integration:**
  - `WorldConfig.track_type` default remains `"wide_circuit"`; selectable tracks are `"wide_circuit"`, `"forked_track"`, `"simple_forked_track"`, `"blind_loop"`, `"dead_end"`, `"rectangle"`, `"figure8"`. (`"deceptive_fork"` is rejected as unknown.)
  - `sim.py` passes `wall_polylines` and secondary `branch_centers` through `_unpack_track_spec()` and `_sample_track_from_spline()`; `LidarSensor` and `compute_min_wall_clearance()` operate directly on compiled `(wall_P, wall_Q)`.
  - `save_load.py` serializes `wall_polylines` and `branch_centers` pickle-free via `_pack_polylines()` / `_unpack_polylines()` (backward-compatible with Stage 7 checkpoints).
  - `viz_components.py` renders all `wall_polylines` (`show_track_outline = True`) and secondary dashed `branch_centers` (`show_track_spline = True`).
  - `visualize.py` computes map `xlim`/`ylim` via `track_wall_points()`, moves the map legend **vertically above the topmost rendered cells** in both `animate_results()` (`loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=6.8`) and `animate_comparison()` (`loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(n_cars + 1, 4), fontsize=7.2`), and keeps both legends **non-animated** so blitted `FuncAnimation` never clips them. Also added `*map_ctx.branch_center_lines` to single-car blitted `map_artists`.

### Core Stage 7 Stack Carried Forward Intact
- Zero-rebuild algebraic uniform cubic B-spline MPCC (`opti.parameter(2, M)`, `bspline_n_ctrl = 75`, `bspline_ctrl_ds = 3.0 m`, `bspline_n_back = 3`, `bspline_smooth_iters = 0`).
- Spline-indexed convex polygon SFCs (`use_sfcs = True`, `sfc_expansion_mode = "polygon_decomp"`, `sfc_k_max = 8`, `sfc_station_ds = 5.0 m`).
- Embedded coarse contingency braking tail (`use_contingency_tail = True`, `contingency_knots = 10`, `contingency_dt = 0.6 s`, 2-substep RK4; `use_vcap = False`).
- Delayed-shift physics-coupled active perception (`vis_shift_gamma = 0.5`, `vis_shift_k_safe = 2`, `vis_shift_max = 15.0 m`).
- `LidarSensor` (270 rays / `270 deg`, `50.0 m` range, ray jitter) + raw uninflated `0.25 m` clamped log-odds `OccupancyGrid` with geometric wedge rasterization.
- `SimEventLogger` immediate-flush event log + `WorldConfig` / `CarConfig` / `VisualConfig` split + multi-car Overlay benchmarking.

---

## 2. Pre-Stage-9 Bridge Code to Replace or Migrate into `planner.py`

Currently `sim.py` still drives off the static ground-truth **Branch 1** `ReferenceSpline` (so the car never chooses the East shortcut on `forked_track` or `simple_forked_track`). The temporary bridge functions live in `world.py` and are called from `_run_loop()` in `sim.py`:
- `ReferenceSpline` (`mpc.py`) — currently supplies global track projection, `theta_frontier`, and local B-spline seeding.
- `build_local_bspline()` (`world.py`) — slices the `M = 75` control-point window from `ReferenceSpline` (+ optional disabled biharmonic smoothing pass).
- `extract_spline_indexed_polygon_sfcs()` / `assign_knots_to_sfcs()` (`world.py`) — polygon SFCs built around `ctrl_pts`.
- `OccupancyGrid.compute_spline_frontier()` (`world.py`) — footprint-wide `FREE`-band walk along `ReferenceSpline`.
- `estimate_visibility_gradient()` (`world.py`) — lateral virtual LOS probes along `ReferenceSpline`.

**Zero-rebuild contract with `mpc.py`:** `KinematicMPCC.solve()` already consumes `P_ctrl` `(2, M)`, per-knot SFC arrays `(P_sfc_Ax, P_sfc_Ay, P_sfc_b)` and tail SFC arrays, `P_g_vis`, `P_s_start`, and `P_theta_frontier_loc`. Stage 9 should keep this solver interface intact so no CasADi rebuilds are required on replans.

---

## 3. Stage 9 Scope (`planner.py` — Dual D* Lite & Dynamic Corridors)

From the root roadmap and project architecture:
1. **On-Demand Inflated Obstacle Mask:** Derive a planning-time inflated `OCCUPIED` mask from the raw `OccupancyGrid` without modifying or eroding the raw log-odds grid.
2. **Dual D* Lite Search:**
   - **Optimistic planner:** plans through `FREE ∪ UNKNOWN` (discovering promising unmapped branches such as the East shortcut on `simple_forked_track` / `forked_track`!).
   - **Pessimistic planner:** plans strictly through confirmed `FREE` cells (guaranteed safe path).
   - **Exploration / Exploitation Switch:** $\beta$ suboptimality-ratio trigger ($C_{\text{opt}} < \beta \cdot C_{\text{safe}}$) with hysteresis so the car avoids oscillating between branches at forks.
3. **Replanning Cadence:** 2 Hz nominal replanning + hard validity-interrupt replanning when newly mapped `OCCUPIED` cells invalidate the active path (structured cleanly to support asynchronous/interruptible execution).
4. **Path → Zero-Rebuild MPCC Interface:**
   - Fit/resample the active D* Lite polyline into the $M$-point uniform cubic B-spline `ctrl_pts` `(2, M)`.
   - Extract forward polygon SFCs every tick around the active spline (handling interior obstacles cleanly, including the 5 obstacles on `forked_track`).
   - Evaluate frontier and `g_vis` against the active planned spline (no longer tied to Branch 1 ground truth!).
5. **Revisit Unknown-Region Spline Smoothing:** Evaluate reactivating frontier-frozen minimum-curvature smoothing (`bspline_smooth_iters > 0`) strictly inside confirmed `FREE` space and decide how to handle smoothing in/near `UNKNOWN` regions.
6. **1D Kamm-Aware $v_{\text{cap}}(\theta)$:** Retain/verify compatibility where applicable, though the embedded contingency braking tail (`use_contingency_tail = True`) is the current default.

### Relevant Carry-Over `TODO` Items from Root `README.md`
- **Lap-closure `FAILSAFE_BRAKE` non-convergence** (`x ≈ 15–27 m` on `wide_circuit`).
- **Initial solver step SFC seeding** (no prior plan yet).
- **SFC kinematics & lateral-first expansion** (grounding `sfc_long_fwd_margin` in kinematics vs. fixed `20.0 m`, validating around interior obstacles).
- **Active perception mathematical grounding** (`g_vis · (p_k - p_0)` world-frame vs. spline-local lateral offset on curving blind corners).
- **Programmatic 3-circle footprint derivation** and **centralized CLI parser choices** from `config.py`.
- **Note on forked-track benchmark:** `simple_forked_track` and `forked_track` intentionally have a *shorter* East shortcut (`~435–448 m` lap vs. `~583–586 m` long loop) that branches off cleanly along the bottom straightaway and merges back onto the top return.

---

## 4. Key Design Decisions to Resolve When Planning Stage 9

1. **Cyclic-Track Goal & Lap-Progression Representation:** How should Dual D* Lite pick its goal / rolling forward anchor on a closed, initially unmapped forked loop so it progresses counter-clockwise without backward short-circuiting or getting trapped when the fork is first discovered?
2. **`UNKNOWN`-Cell Cost & $\beta$ / Hysteresis:** What traversal cost should `UNKNOWN` cells carry relative to `FREE` cells in the optimistic search (so unmapped shortcuts look attractive without blindly preferring walls/detours), and what $\beta$ ratio + hysteresis window prevents fork flicker?
3. **Inflation Radius vs. Tight Passages:** Should the D* Lite grid mask inflate by `circle_radius + wall_hard_pad` (~`1.01 m`, 4 cells at `0.25 m`), or a slightly tighter/softer cost gradient so the `4.8 m` bottleneck on `wide_circuit` and the obstacle-adjacent gaps on `forked_track` remain cleanly traversable while SFCs enforce exact 3-circle clearance?
4. **Decoupling from `ReferenceSpline`:** How should `sim.py` track lap progress, frontier distance, and `g_vis` once the car follows a dynamically replanned path (potentially switching from Branch 1 onto Branch 2)?
5. **Planner Telemetry & Visualization:** What minimal D* Lite overlays should Stage 9 log/render right away vs. deferring to Stage 10 (e.g., active optimistic/pessimistic polyline paths, planner status/trigger flag, and `planner_times_ms` breakdown)?
6. **Subtle Existing Observation to Keep in Mind:** On `forked_track` (`12 s` headless run), `k=56` entering the East hairpin hit `Maximum_Iterations_Exceeded` (`iter=150`, recovered in 1 `SHIFTED` tick); watch for hairpin/obstacle SFC stiffness when D* Lite routes around Branch 2's curved East shortcut and obstacle.

---

## 5. Quick CLI Reference (`stage_8_forked_track/visualize.py`)

```powershell
# Phase 2 varied forked track with circular obstacles and ground-truth overlays
python stage_8_forked_track/visualize.py --track forked_track --obstacles --show-track-outline --show-track-spline

# Phase 1 uniform 12 m baseline forked track
python stage_8_forked_track/visualize.py --track simple_forked_track --show-track-outline --show-track-spline

# Stage 7 regression track (default)
python stage_8_forked_track/visualize.py --track wide_circuit --show-track-outline --show-track-spline
```

