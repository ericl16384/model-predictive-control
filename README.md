# ericl16384/model-predictive-control

## Challenge Statement

Build an autonomous driving stack capable of exploring and racing through unknown road networks at the limits of handling—without ever crashing or entering an **Inevitable Collision State (ICS)**.

Using only line-of-sight 2D LiDAR perception and onboard state estimation (fusing vehicle sensors with ICP-based SLAM via Kalman filtering), the vehicle must map its surroundings online and plan physically feasible, time-optimal trajectories with Model Predictive Contouring Control (MPCC). Because the road ahead is initially unmapped, the controller cannot blindly commit to racing speeds into blind corners; it must continuously guarantee a collision-free stopping path within confirmed free space while actively favoring lines that reveal more of the track ahead. Once a route is mapped, the same unified stack transitions seamlessly from safe exploration to friction-limited racing—developed in simulation with a direct path to real-time hardware.

---

## Architecture & Implementation Notes

This section documents the active, currently implemented autonomous driving stack—spanning vehicle dynamics, MPCC formulation, lateral and longitudinal safety layers, onboard perception, and numerical failsafes.

### Core Formulation
- **Dynamics:** 5-state kinematic bicycle `[px, py, psi, v, delta]` with controls `[a, delta_dot]` (isolated from virtual planning variables for hardware parity).
- **Physics Limits:**
  - **Kamm's Circle (softened with slack $S \ge 0$):** $a_{\text{long}}^2 + a_{\text{lat}}^2 \le (\mu g)^2 + S$, where $a_{\text{lat}} = \frac{v^2 \tan(\delta)}{L}$.
  - **Power Curve (hard):** $a_{\text{long}} (v + 0.1) \le P_{\max} / m$.
  - **Steering Rate (hard):** $|\dot{\delta}| \le \dot{\delta}_{\max}$ (`max_steer_rate = 50 deg/s`), with smoothness penalties on $\dot{\delta}^2$, $\Delta a^2$, $\Delta v_\theta^2$.
- **Cartesian MPCC (No Frenet):**
  - Progress reward $-w_{\text{prog}} v_\theta$, heavy lag error $e_l$, tiny contouring tie-breaker $e_c$ so racing lines are wall/corridor-driven.
  - Asymmetric variable-width track splines (`hw_left(s)`, `hw_right(s)`).
  - **Zero-Rebuild Algebraic B-Spline:** Evaluates a local uniform cubic B-spline directly from `opti.parameter(2, M)` control points (`bspline_n_ctrl = 75`, `bspline_ctrl_ds = 3.0 m`, `bspline_n_back = 3`), eliminating solver rebuilds and keeping the NLP `acados`-ready.
  - **Frontier-Frozen Minimum-Curvature Smoothing (Implemented, Currently Disabled):** An online biharmonic relaxation pass exists to smooth control points strictly *before* $\theta_{\text{frontier}}$ (clamped inside confirmed `FREE` space with a post-pass curve clearance check) while freezing control points at/beyond $\theta_{\text{frontier}}$ for exact $C^2$ continuity and zero cheating (`bspline_smooth_iters = 0` pending reactivation and verification).

### Lateral & Collision Safety
- **3-Circle Footprint:** Encloses the $3.2\text{ m} \times 1.6\text{ m}$ chassis (`circle_offsets = (0.1333, 1.2, 2.2667) m`, `circle_radius = 0.962 m`, `wall_hard_pad = 0.05 m`), enforced in MPC and verified in `sim.py` against both walls and circular obstacles. *(Limitation: inflates flat-flank half-width by $\sim 0.16\text{ m}$ per side.)*
- **Strictly `FREE`-Only Convex Polygon Safe Flight Corridors (SFCs):** Active (`sfc_expansion_mode = "polygon_decomp"`). Per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ are passed as fixed-size `opti.parameter` arrays `(K_max, 2)` and `(K_max,)` (`sfc_k_max = 8`, unused faces padded with $0\cdot p_x + 0\cdot p_y \le 100$). The polygon sequence is built via iterative tangent half-space clipping (DecompUtil / Liu et al. style) seeded on consecutive spline segments spaced by `sfc_station_ds` (with strict lateral `FREE`-space nudging around obstacles and inner-subset vertex pruning to $\le K_{\max}$ faces). Every SFC treats both `OCCUPIED` and `UNKNOWN` cells as blocking (`log_odds > log_odds_free_thresh`); station segments with no confirmed `FREE` segment are skipped/stopped (guaranteeing at least 1 `FREE` polygon around the vehicle pose), and `assign_knots_to_sfcs()` clamps knots seeded beyond the `FREE` boundary to the forward end of the valid `FREE` polygon sequence.
- **Dynamic Soft Cushion:** Active (`w_wall = 40.0`). $C^2$-smooth normalized cubic penalty on per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$ inside speed-dependent buffer $d_{\text{margin}}(v) = d_0 + \tau_{\text{lat}} v$ (`wall_margin_base = 0.15 m`, `wall_margin_tau = 0.08 s`, placeholders awaiting hardware/noise calibration).

### Longitudinal Safety (Anti-ICS) & Active Perception
- **Embedded Coarse Contingency Braking Tail (SFC-Native `t_delay`):** Active (`use_contingency_tail = True`). Branches directly inside the NLP from `(X[:, N], Theta[N])` with an initial **coasting/reaction step** of duration $t_{\text{delay}} = N_{\text{failsafe}}\,\Delta t$ (`0.4 s`, holding $a = 0$, $\dot{\delta} = 0$, 1 RK4 step) constrained inside a `FREE`-only SFC using the 3-circle footprint, followed by `contingency_knots = 10` coarse braking knots at `contingency_dt = 0.6 s` (2-substep RK4 integration). Enforces braking-only controls (`[-a_brake_safe, 0]`), conservative Kamm's circle (`a_fric_safe = 0.7 * mu * g`), 3-circle `FREE`-only SFC constraints with zero progress reward, and terminal stop `v_end <= S_b_stop`, all softened with horizon-scaled exact-penalty slacks (`S_b_wall`, `S_b_stop`, weighted by `w_wall_lin`, `w_ics_lin`).
- **Active Perception / Blind-Corner Look-Around (`g_vis`):** Derives the frontier arc-length (and HUD `front` telemetry) from the `FREE`-only SFC reach (last confirmed `FREE` station forward extent) rather than a 1D centerline band, then runs lateral virtual line-of-sight probes against already-mapped `OCCUPIED` cells to estimate $\mathbf{g}_{\text{vis}}$. Applies `compute_vis_shift()` (smooth `tanh`-saturated shift capped at `vis_shift_max = 15.0 m` with conservatism `vis_shift_gamma = 0.5`) as a gentle direct visibility-gain reward (`-w_vis * compute_vis_shift`, `w_vis = 0.5`) on future knots (`k > vis_shift_k_safe`, `vis_shift_k_safe = 2`) so the car widens on blind corners **without ever relaxing `FREE`-only SFC safety**—automatically vanishing once the track is mapped.

### Unified Solver, Exact-Penalty Guarantee & Failsafe Ladder
- **Always-Feasible Solver:** Single `KinematicMPCC` solver every tick: physical/actuator constraints are hard; environmental/safety constraints (`FREE`-only SFCs, terminal stop `S_b_stop`, terminal heading alignment `e_psi_term_max`, Kamm's circle) are softened with non-negative slacks.
- **Crash Mitigation:** $J_{\text{col}} = \sum_{k=1}^N (w_{\text{wall,lin}} s_{\text{wall},k} + w_{\text{imp}} s_{\text{wall},k} v_k^2)$.
- **Exact-Penalty Rule:** Never hardcode fixed linear slack weights; derive them dynamically in `SimConfig` from total horizon-scaled progress reward (`margin * (N + N_b + 1) * w_prog * max_speed`, via `total_horizon_knots` including the contingency coasting step).
- **Numerical Failsafe Ladder:** Never command `opti.debug.value`. Tick $n+1$: shifted control from tick $n$; Tick $n+2+$: **`FAILSAFE_BRAKE`** — Kamm-limited braking + arc-length-tracked pure-pursuit steering (`compute_failsafe_brake_control`), with deceleration-seeded SFC fallback. Retry nominal MPC every tick. *(Terminology: **Emergency Braking** / `EMERGENCY_BRAKE_ICS` is reserved for ICS situations where a converged MPC solution minimizes impact kinetic energy / crash damage.)*

### Perception & World (`world.py`)
- **Tracks & Obstacles:** Consolidated generators for `wide_circuit` (default, ~15 m width, 130 m straight with 1/3-down start, narrow spot, hairpin), `simple_forked_track` (Stage 8 Phase 1, renamed from `deceptive_fork`: uniform 12.0 m width/spacing, 3-hairpin switchback primary reference loop + East vertical shortcut at `x = 156` with 12.0 m island gaps, compiled via `contourpy` SDF ribbon union into unified `wall_polylines`), `forked_track` (Stage 8 Phase 2: varied $C^2$ cubic B-spline variant with strictly horizontal bottom starting straight, non-horizontal/non-vertical remaining paths, smooth width variation, interior circular obstacles, and visible ≥ 1.0 m island walls), `blind_loop`, `dead_end`, `rectangle`, and `figure8`. Interior circular obstacles are enabled by default (`add_obstacles = True`; `simple_forked_track` omits obstacles).
- **Multi-Spline Wall Union (`world.py`, `save_load.py`, `viz_components.py`, `visualize.py`):** Supports tracks returning compiled closed `wall_polylines` (outer perimeter + interior islands) alongside secondary `branch_centers`, consumed directly by `build_wall_segments()`, `OccupancyGrid.from_track()`, `.npz` checkpointing (pickle-free `(pts, lens)` packing with Stage 7 backward compatibility), and ground-truth/map-bounds visualization while preserving `left`/`right` fallback for single-ribbon tracks.
- **2D LiDAR (`LidarSensor`):** 270 rays / $270^\circ$ FOV, `lidar_range = 50.0 m`, per-ray uniform angular phase jitter, vectorized ray-segment + ray-circle intersection.
- **Occupancy Grid (`OccupancyGrid`):** Raw (uninflated) `0.25 m` clamped log-odds grid (`[-5, +5]`, updates `+0.85`/`-0.40`, thresholds `-0.35`/`+0.40`) using geometric LiDAR wedge rasterization between adjacent rays capped by $\min(r_i - \text{pad}, r_{i+1} - \text{pad}, d_{\min}/\Delta\alpha_i)$ to eliminate sparse long-range `UNKNOWN` slivers without morphological closing or wall erosion.

### Config Hygiene
- Keep tunable and geometric constants in `config.py` (or derive them programmatically from vehicle/track geometry) rather than hardcoding numeric limits in solver, world, or visualization code.

---

## Deprecated & Removed Features

These features were superseded by newer designs; deprecated modes remain selectable only for A/B benchmarking or backward compatibility, while conflicting legacy modes have been removed from Stage 8.

- **Removed (Stage 8) — Multi-Knot Safe Speed Envelope (`use_vcap = True` / $v_{\text{cap}}(\theta)$):** Dropped `use_vcap`, `vcap_n_knots`, `P_vcap`, `S_ics`, `apply_vcap_constraint`, `build_bspline1d_fn`, `eval_uniform_cubic_bspline_1d`, and `compute_kamm_vcap`; superseded by the embedded contingency braking tail inside `FREE`-only SFCs (older `.npz` checkpoints containing `vcap_0` or removed config fields still load cleanly).
- **Removed (Stage 8) — Spline-Corridor Wall Bounds (`use_sfcs = False`):** Dropped `use_sfcs` toggle and Stage 6 spline-corridor wall fallback from `CarConfig`, `KinematicMPCC`, and `sim.py`; all runs now enforce strictly `FREE`-only SFCs.
- **Removed (Stage 8) — Unknown-Space SFC Fallback & 1D Centerline Frontier (`use_free_only = False`, `compute_spline_frontier()`, `S_b_front`):** Removed `sub >= occ_thresh` SFC fallback and the 1D centerline frontier inequality; Anti-ICS now relies directly on 2D `FREE`-only SFCs and the SFC-native `t_delay` coasting step.
- **Deprecated — Oriented-Rectangle SFC Modes (`"three_phase"`, `"alternating"`):** Selectable via `sfc_expansion_mode` (now also strictly `FREE`-only) for benchmarking (`--compare-preset sfc_poly` / `sfc_algo`); superseded as default by `"polygon_decomp"`.
- **Deprecated — Separate-World Tiled Comparison View (`Separate` mode):** Disabled by default (`enable_tiled_view = False`, re-enable with `--enable-tiled-view`) due to render lag; superseded by single-world **Overlay** comparison mode and may be removed in a future update.

---

## Tech Stack & Profiling

This section summarizes module dependencies and the supporting tooling used to run, inspect, log, and benchmark simulations.

- **Dependencies:** `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `planner.py` *(planned)* $\rightarrow$ `sim.py` $\rightarrow$ `viz_components.py` / `visualize.py` / `visualize_web.py`.
- **Configuration Split (`config.py`):** `SimConfig` is split into `WorldConfig` (track, obstacles, `dt`, duration, grid bounds), `CarConfig` (identity/color, vehicle physics, sensors, B-spline, SFC, MPCC weights, logging), and `VisualConfig` (display toggles, HUD/overlay options, `graph_line_width`), with `SimConfig(CarConfig, WorldConfig, VisualConfig)` retained as a backwards-compatible facade (`from_parts`, `world_config`, `car_config`, `visual_config`).
- **Visualization (`matplotlib` blitted & Localhost Web Canvas):** Two interchangeable display frontends share the same CLI flags, layouts, overlays, keyboard controls, and timeline scrubbing: `visualize.py` (`matplotlib` blitted) and `visualize_web.py` (zero-external-dependency Python `ThreadingHTTPServer` + HTML5 Canvas 2D served at `http://127.0.0.1:8080`, with `--host`, `--port`, `--no-open`, `--start-frame`, and `--paused`). Visual settings live in `VisualConfig` (`enable_tiled_view`, `show_track_outline`, `show_track_spline`, `show_footprint_circles`, `match_path_color_to_car`, `show_kamm_circle`, and `graph_line_width`, default `1.5 pt`; override via `--graph-line-width`). Both dashboards render:
  - Pure-greyscale occupancy grid with perceptually spaced luminance discontinuities between confirmed `OCCUPIED` (dark charcoal → pure black), `UNKNOWN` (medium grey), and confirmed `FREE` (light grey → near-white).
  - Optional ground-truth track outline and obstacles (`show_track_outline = False`), centerline spline (`show_track_spline = False`), and 3-circle footprint (`show_footprint_circles = False`), enabled via `--show-track-outline`, `--show-track-spline`, and `--show-footprint-circles`.
  - Current-tick LiDAR hits, color-coded MPC horizon (Red = friction+brake, Yellow = friction+accel, Orange = other), deduplicated horizon + fainter contingency-tail SFC polygons, historical `g_vis` sticks, and `FAILSAFE_BRAKE` overlays, with the map legend placed vertically above the topmost rendered map cells (`loc="lower center"`, above the axes) so it does not obscure the occupancy grid or walls.
  - 4 stacked telemetry plots (Velocity, color-coded Acceleration, Steering, and Compute Time profiler) with click and click-and-drag timeline scrubbing (throttled redraws, restoring the previous pause state on release).
- **Simulation Event Text Log (`SimEventLogger` in `save_load.py`):** Immediate-flush plain-text log (default `<save_stem>_events.log`, or `sim_events.log` when `--no-save`; toggle via `cfg.enable_event_log` / `--no-event-log`, override path via `--event-log`). Logs `COLLISION`, `SOLVER_FAIL` and `SOLVER_ACCEPTABLE` (with exact IPOPT `return_status`, `iter_count`, and final `inf_pr` / `inf_du` residuals), `FAILSAFE_TRANSITION` (with episode tick count), `EMERGENCY_BRAKE_ICS` (converged slack above `event_log_slack_thresh`), `SLOW_TICK` (ticks $\ge$ `event_log_slow_tick_ms`), `SIM_EXCEPTION`, and a `RUN_SUMMARY` footer.
- **Multi-Car Side-by-Side Benchmarking (`sim.py`, `viz_components.py`, `visualize.py`, `visualize_web.py`):**
  - Live multi-car runs via `start_multi_live_simulation()` / `run_multi_simulation()` or CLI flags `--compare-preset {sfc_poly,sfc_algo,smooth,wall,vis,cubic_cushion}` (centralized via `COMPARISON_PRESETS` in `config.py`) / repeatable `--car 'name=...,w_wall=0'`, and offline comparison via `--compare runA.npz runB.npz`.
  - Comparison viewer (`animate_comparison()` / `serve_comparison()`) in **Overlay** mode: shared map showing the focused car's occupancy grid/SFCs/LiDAR with all cars overlaid using matching car color for each car's body, driven trail, and MPC horizon (distinguished by car placement and line thickness) plus a lighter dashed contingency tail; synchronized to the focused car's simulated tick with lagging cars hidden on the map and marked by dark crosshatching on their color-coded selector buttons; switch focus via `1`–`9` / `Tab` or bottom focus buttons; includes a historical trail-length text box (applies on Enter or focus release, clipping both driven trails and active-perception `g_vis` sticks), wrapped 2-cars-per-row HUD, `graph_line_width`-scaled graph lines, clean compute lines without shaded bars, consolidated car-color legend strip above the telemetry column, and click/drag timeline scrubbing. Press `c` (or `--match-car-color`) to toggle hue-matched vs. friction/accel limit horizon coloring.

---

## Staged Roadmap

This section tracks completed milestones and outlines upcoming development stages.

1. **Core NMPC *(Done)*:** Kinematic bicycle tracking fixed path in CasADi/IPOPT.
2. **Physics & Limits *(Done)*:** `delta` state, steering rate limits, Kamm's circle slack, power curve.
3. **Cartesian MPCC *(Done)*:** Periodic cubic B-spline, progress maximization, footprint-offset corridor, speed-dependent cubic wall cushion.
4. **Anti-ICS *(Done — Stress Tests Deferred to Stage 10)*:** Unified always-feasible solver, horizon-scaled exact-penalty slacks, 3-circle footprint, failsafe ladder, live blitted viz, atomic `.npz` save/resume.
5. **LiDAR *(Done)*:** 270-ray LiDAR + raw clamped log-odds `OccupancyGrid`, footprint-wide frontier extraction, per-step scan checkpointing.
6. **Wide Circuit, Asymmetric Splines, World Abstraction & Profiling *(Done)*:** Consolidated world/track/obstacle generation into `world.py`, asymmetric `hw_left`/`hw_right` splines, `wide_circuit` (~15 m width, 130 m straight with 1/3-down start, narrow spot, hairpin, optional circular obstacles), 4-panel telemetry with color-coded MPC/accel limits and stacked compute-time profiler.
7. **Zero-Rebuild MPCC, Coarse Contingency Braking Tail, SFCs & Active Perception *(Done)*:** Geometric LiDAR wedge rasterization, native parametric `ca.bspline` (`opti.parameter(2, M)`, `M = 75`), embedded coarse contingency braking tail (`use_contingency_tail = True`, 10 knots at `0.6 s`), spline-indexed convex polygon SFCs via iterative tangent half-space clipping (`sfc_expansion_mode = "polygon_decomp"`, `K_max = 8`), deceleration-seeded `FAILSAFE_BRAKE` SFC fallback, terminal heading alignment bound (`e_psi_term_max`), physics-coupled delayed-shift active perception, immediate-flush simulation event text log (`SimEventLogger`), `WorldConfig`/`CarConfig`/`VisualConfig` split, multi-car Overlay benchmarking (`--compare-preset`, `--car`, `--compare`), consolidated `viz_components.py` architecture, clickable timeline scrubbing, and greyscale occupancy grid rendering.
8. **Forked Tracks & Cleaner `FREE`-Only SFC Stack (`stage_8_forked_track/`, [README](stage_8_forked_track/README.md), [plan](stage_8_forked_track/plan.md), [handoff](stage_8_forked_track/handoff.md)) *(Done)*:**
   - **Phase 1 — `simple_forked_track` *(renamed from `deceptive_fork`)*:** Uniform `12.0 m` path width (`hw = 6.0 m`), four evenly spaced horizontal legs (`y = 0, 24, 48, 72 m`), and uniform `R = 12.0 m` turns/hairpins. Two spline branches—Branch 1 (primary reference spline, long 3-hairpin switchback loop `582.79 m`, start at `(48, 0)`) and Branch 2 (East vertical shortcut at `x = 156`, `133.70 m` fork-to-merge / `435.40 m` full lap, `12.0 m` island gaps)—compiled via `contourpy` SDF union (`compile_multi_branch_walls`) + iterative RDP simplification into 3 closed `wall_polylines` (290 segments). Integrated across `build_wall_segments()`, `OccupancyGrid.from_track()`, pickle-free `.npz` checkpointing, `MapContextArtists`, and `visualize.py` map bounds.
   - **Phase 2 — `forked_track`, Legend Layout & Localhost Web Visualizer:** Smooth $C^2$ cubic B-spline variant (3 closed `wall_polylines`, 535 segments, bbox `x ∈ [-8.67, 172.85]`, `y ∈ [-6.68, 86.80]`) with a strictly horizontal bottom starting straight (`y = 0.0`, start `(64.0, 0.0)`), non-horizontal/non-vertical remaining paths (`ptp = 2.26–3.62 m`), smooth width variation (`10.79–13.71 m` on Branch 1, `11.05–11.75 m` on Branch 2) matched seamlessly at both fork/merge junctions (`Branch 1 = 586.20 m`, `Branch 2 = 167.76 m` / `448.27 m` implied full shortcut lap), visible interior island walls (`5.88 m` / `4.81 m` min thickness, well above `1.0 m`), and 5 optional off-center circular obstacles (`r = 1.70–1.90 m`). Moved the map legend vertically above the topmost rendered cells in both single-car (`animate_results`) and multi-car Overlay (`animate_comparison`) dashboards, and added `visualize_web.py` as a localhost HTML5 Canvas counterpart with visual and interactive parity across single-car and multi-car comparison modes.
   - **Phase 3 — Cleaner `spline -> FREE-only SFCs -> solver` Stack:** Removed redundant 1D centerline `compute_spline_frontier()` / `S_b_front`, unknown-space SFC fallback (`use_free_only = False`), `use_sfcs = False`, and `use_vcap = True` ($v_{\text{cap}}$), resolving the off-center obstacle deadlock (Obs 2 on `forked_track`). Added an SFC-native `t_delay` coasting/reaction step (`a = 0`, $\dot{\delta} = 0$) ahead of the `N_b` contingency braking knots (`a ∈ [-a_brake_safe, 0]`, `v_end <= S_b_stop`), derived frontier telemetry for `g_vis` from the `FREE`-only SFC reach, and applied `compute_vis_shift()` as a gentle direct objective reward (`w_vis = 0.5`) on future knots (`k > vis_shift_k_safe`) without relaxing `FREE`-only SFC safety.
9. **Dual D\* Lite Planner & Dynamic Corridors (`stage_9_d_star/`, [plan](stage_9_d_star/plan.md)):** Tightly scoped, incrementally verifiable implementation of `planner.py`: one-way directional start/finish goal line slightly wider than the track placed ahead of the start pose (forcing full-lap exploration beyond the line to return from the valid direction), on-demand **hybrid obstacle inflation mask** (hard lethal core at `circle_radius + wall_hard_pad` + soft proximity cost gradient), **16-connected** incremental Dual D\* Lite (cardinal + diagonal + Xiangqi-horse moves with intermediate-cell collision checks; optimistic `FREE` $\cup$ `UNKNOWN` vs. pessimistic `FREE`-only) running the same $\beta$ suboptimality-ratio ($C_{\text{opt}} < \beta \cdot C_{\text{safe}}$) + hysteresis logic across Lap 1 and subsequent partially known laps, background worker thread for 2 Hz + hard validity-interrupt replanning, **line-of-sight string-pulling + uniform arc-length resampling** into $M$-point B-spline `ctrl_pts`, every-tick forward SFC extraction around the active planned spline (replacing `ReferenceSpline`-based frontier/`g_vis` and switching HUD lap/distance metrics to driven arc-length + start-line crossing), minimal Stage 9 HUD/map visualization of optimistic & pessimistic polylines and active planner mode, and 1D Kamm-aware $v_{\text{cap}}(\theta)$ where applicable. *(Frontier-frozen minimum-curvature spline smoothing is last priority in Stage 9 and likely deferred to a later stage.)*
10. **Forked Track-Maze, Planner Viz & Deferred Stress Tests:** Forked track-maze with promising dead ends, `matplotlib` rendering of D\* path + SFCs + $v_{\text{cap}}$, plus deferred failsafe ladder and exact-penalty horizon-scaling tests.
11. **Hybrid A\* and/or RRT\*:** Kinematically exact paths, 3-point turns, tight recovery maneuvers.
12. **Reverse Mode:** Cusp-splitting reverse mode (`[-v_rev, 0]`) for dead-end recovery.
13. **Sim-to-Real Prep:** F1TENTH Gym, EKF/UKF state estimation, noisy LiDAR, traction-loss detection/handling, actuation latency calibration, non-uniform time steps (plus optional free-variable $\Delta t_k$ benchmark), and `acados` SQP-RTI port.

---

## Open Theoretical Question

This section records unresolved theoretical proofs governing the safety guarantees of the control architecture.

- Formal proof eliminating ICS possibility under the embedded contingency braking tail (with SFC-native `t_delay` coasting step) + terminal alignment bounds assuming accurate kinematics.

---

## TODO

Open engineering tasks, investigations, and upgrades organized by implementation topic—ready to be prioritized and folded into upcoming roadmap stages.

### Trajectory Optimization, Braking Tail & Solver
- **Replace Contingency Tail With Regular Knots (Unified Horizon & Non-Uniform Timesteps Experiment):** Experiment with replacing the separate contingency braking tail knots with regular horizon knots (unified racing + braking line) and measure how both racing performance and solver compute time change. Also test fewer solver timesteps and keeping `0.2 s` initial spacing for early knots before switching to longer spacing for later knots.
- Investigate: why does the braking tail prefer to curve inwards instead of staying straight? Maybe it needs a tiny tiebreaker along the spline—or is curving in actually a more optimal solution than intuition suggests?
- Investigate: now that the racing horizon includes a braking tail, how do we determine mathematically (and from MPC solutions) whether speed is limited by vehicle kinematics, racing horizon length, or braking horizon length?
- **Lap-Closure `FAILSAFE_BRAKE` Non-Convergence Investigation:** Using `SimEventLogger`, investigate non-convergence / `FAILSAFE_BRAKE` events right before closing the mapped loop (`x ≈ 15–27 m`), checking for hard-constraint conflicts or non-convexity around the unmapped gap.
- **Solver Upgrade — Port to `acados`:** Upgrade from CasADi/IPOPT to `acados` (SQP-RTI) for real-time performance, especially with the added contingency braking knots.

### Reference Spline, SFCs & Active Perception
- **Sync Stage 8 `FREE`-Only SFC Stack & Legacy Removals Into `stage_9_d_star/`:** Port the Stage 8 strictly `FREE`-only SFCs, SFC-native `t_delay` coasting step, `w_vis` active-perception objective reward, and removal of legacy `use_sfcs = False`, `use_vcap = True`, `use_free_only = False`, and 1D `compute_spline_frontier()` / `S_b_front` into `stage_9_d_star/`.
- **Frontier-Frozen Minimum-Curvature Spline Smoothing (Stage 9 Last Priority / Testing):** Reactivate `bspline_smooth_iters > 0` strictly inside known `FREE` space, test it on dynamically planned D\* Lite paths, and verify that the smoothing behavior is mathematically and geometrically correct (untested; last priority in Stage 9 and likely deferred to a later stage).
- **Active Perception Mathematical Grounding:** Investigate the mathematical grounding of `g_vis · (p_k - p_0)` (world-frame displacement vs. spline-local lateral offset) on curving blind corners.
- **Bug Fix — Remove Startup 3-Circle `mark_footprint_free()` Marking:** On simulation startup, `occ_grid.mark_footprint_free()` marks the area inside the car's 3 footprint circles as `FREE`. This is unnecessary and can erode walls placed immediately behind the car on startup; remove or restrict it so startup never overwrites/erodes real walls.
- **Initial Solver Step SFC Seeding:** Decide how SFC seeds should be placed on the initial solver step when no prior path has been generated yet.
- **SFC Kinematics & Lateral-First Expansion:** Ground `sfc_long_fwd_margin` in vehicle kinematics (replacing the `20.0 m` margin), prioritize lateral expansion over the tight chassis core on tight curves, and validate behavior near interior obstacles (`add_obstacles = True`).

### Configuration, Visualization & Testing
- **Bug Fix — `visualize_web.py` Map Flashes White on New Frames:** Fix the localhost web map flashing to white on every new frame (likely caused by clearing/filling white while the new base64 occupancy-grid PNG decodes asynchronously before `img.onload` fires; keep drawing the previous decoded occupancy image until the new frame's image is ready).
- **Consolidate Visualization Logic & Display Backends:** Combine common logic across `visualize.py` and `visualize_web.py` (CLI/session setup, HUD formatting, comparison summary printing, frame/telemetry data preparation, playback state, and overlay extraction) into a single shared Python module that both `visualize.py` and `visualize_web.py` depend on, keeping the Matplotlib renderer and localhost Web renderer as thin display backends.
- **Programmatic 3-Circle Footprint:** Derive `circle_offsets` and `circle_radius` programmatically in `config.py` from chassis dimensions (length, width, rear overhang, circle count) instead of hardcoded numeric literals.
- **Centralize Remaining CLI Parser Choices:** Derive remaining `argparse` allowed `choices` (e.g., `--track`) directly from centralized config definitions (`--compare-preset` is now centralized via `COMPARISON_PRESETS` in `config.py`).
- **Visualization Render Speed:** Investigate ways to improve dashboard render speed.
- **Automated `pytest` Suite & Determinism:** Install `pytest` in the active Python 3.14 environment and expand the automated `pytest` suite across visuals, user interaction with visuals, and core algorithm verification (building on `stage_8_forked_track/test_visualize_web.py`, which already runs via `unittest` and is `pytest`-discoverable). Investigate whether simulations and the IPOPT solver are fully deterministic.

### Theory & Learning Primers
- **Learning Primer — Smooth Analytical Gradients in IPOPT:** Create a short learning primer explaining why IPOPT requires smooth analytical gradients (and why discrete polygon switching or non-differentiable outer-loop checks break interior-point convergence).

---

## Documentation Conventions

This section defines where current implementation notes, future ideas, and stage handoff summaries belong.

- Keep actual current implementation details in `README.md`.
- Keep future ideas and brainstorming in [`brainstorming.md`](brainstorming.md).
- When completing a stage and handing off to the next, suggest writing a local `README.md` inside the finished stage folder to consolidate an accurate representation of that stage's implementation, including both implementation details and the updates/upgrades implemented since the previous stage.