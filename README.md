# ericl16384/model-predictive-control

## Challenge Statement

Build an autonomous driving stack capable of exploring and racing through unknown road networks at the limits of handling—without ever crashing or entering an **Inevitable Collision State (ICS)**.

Using only line-of-sight 2D LiDAR perception and onboard state estimation (fusing vehicle sensors with ICP-based SLAM via Kalman filtering), the vehicle must map its surroundings online and plan physically feasible, time-optimal trajectories with Model Predictive Contouring Control (MPCC). Because the road ahead is initially unmapped, the controller cannot blindly commit to racing speeds into blind corners; it must continuously guarantee a collision-free stopping path within confirmed free space while actively favoring lines that reveal more of the track ahead. Once a route is mapped, the same unified stack transitions seamlessly from safe exploration to friction-limited racing—developed in simulation with a direct path to real-time hardware.

---

## Architecture & Implementation Notes

### Core Formulation
- **Dynamics:** 5-state kinematic bicycle `[px, py, psi, v, delta]` with controls `[a, delta_dot]` (isolated from virtual planning variables for hardware parity).
- **Physics Limits:**
  - **Kamm's Circle (softened with slack $S \ge 0$):** $a_{\text{long}}^2 + a_{\text{lat}}^2 \le (\mu g)^2 + S$, where $a_{\text{lat}} = \frac{v^2 \tan(\delta)}{L}$.
  - **Power Curve (hard):** $a_{\text{long}} (v + 0.1) \le P_{\max} / m$.
  - **Steering Rate (hard):** $|\dot{\delta}| \le \dot{\delta}_{\max}$, with smoothness penalties on $\dot{\delta}^2$, $\Delta a^2$, $\Delta v_\theta^2$.
- **Cartesian MPCC (No Frenet):**
  - Progress reward $-w_{\text{prog}} v_\theta$, heavy lag error $e_l$, tiny contouring tie-breaker $e_c$ so racing lines are wall/corridor-driven.
  - **Stage 6 (Done):** Asymmetric variable-width track splines (`hw_left(s)`, `hw_right(s)`).
  - **Stage 7 (Next):** Replace static `ca.interpolant` with an algebraic uniform cubic B-spline evaluated directly from `opti.parameter(2, M)` control points (zero solver rebuilds, `acados`-ready). Apply a cheap online minimum-curvature smoothing pass on control points strictly *before* $\theta_{\text{frontier}}$ (clamped inside confirmed `FREE` space with a post-pass curve clearance check) while freezing control points at/beyond $\theta_{\text{frontier}}$ for exact $C^2$ continuity and zero cheating. *(Revisit smoothing in unknown/optimistic regions once Stage 8 Dual D\* Lite is in place.)*
- **Lateral & Collision Safety:**
  - **3-Circle Footprint:** Encloses the $3.2\text{ m} \times 1.6\text{ m}$ chassis ($r \approx 0.962\text{ m}$, `wall_hard_pad = 0.05 m`), enforced in MPC and verified in `sim.py` against both walls and circular obstacles. *(Limitation: inflates flat-flank half-width by $\sim 0.16\text{ m}$ per side.)*
  - **Safe Flight Corridors (Stages 7–8):** Per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ passed as fixed-size `opti.parameter` arrays `(K_max, 2)` and `(K_max,)` (default `K_max = 8`, unused faces padded with $0\cdot p_x + 0\cdot p_y \le 100$). Stage 7 defaults to `sfc_expansion_mode = "polygon_decomp"`: a **spline-indexed sequence of convex polygons** built via iterative tangent half-space clipping (DecompUtil / Liu et al. style) seeded on consecutive spline segments spaced by `sfc_station_ds` (with strict lateral `FREE`-space nudging around obstacles and inner-subset vertex pruning to `<= K_max` faces), where both racing horizon and contingency tail knots are assigned to their best-fitting shared polygon before `mpc.solve()`. Legacy oriented-rectangle modes (`"three_phase"` and `"alternating"`) remain selectable and benchmarkable via `--compare-preset sfc_poly` / `sfc_algo`.
  - **Dynamic Soft Cushion:** $C^2$-smooth normalized cubic penalty on per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$ inside speed-dependent buffer $d_{\text{margin}}(v) = d_0 + \tau_{\text{lat}} v$ (calibrate $d_0, \tau_{\text{lat}}$ in Stage 12).
- **Longitudinal Safety (Anti-ICS) & Active Perception (Stage 7):**
  - **Embedded Coarse Contingency Braking Tail (Active, `use_contingency_tail = True`):** Replaces centerline-curvature `v_cap(theta)` by branching a coarse braking trajectory directly inside the NLP from `(X[:, N], Theta[N])` over `contingency_knots = 10` knots at `contingency_dt = 0.6 s` (2-substep RK4 integration for accuracy without extra variables). Enforces braking-only controls (`[-a_brake_safe, 0]`), conservative Kamm's circle (`a_fric_safe = 0.7 * mu * g`), 3-circle wall/SFC constraints with zero progress reward, terminal stop `v_end <= S_b_stop`, and confirmed-`FREE` frontier reach (`Theta_b[-1] + front_reach + v_N * t_delay <= theta_frontier_loc + d_theta_vis_N + S_b_front`), all softened with horizon-scaled exact-penalty slacks (`w_ics_lin`).
  - **Multi-Knot Safe Speed Envelope $v_{\text{cap}}(\theta)$ (Superseded, `use_vcap = False`):** Previously computed a 1D backward-integrated profile over centerline curvature; kept behind `use_vcap = False` while the contingency tail serves as the active Anti-ICS mechanism.
  - **Active Perception / Viewable-Road Gain (Stage 7):** Physics-coupled linearized frontier shift $\Delta\theta_{\text{vis}}(\mathbf{p}_k) = \gamma \, \nabla\theta_{\text{frontier}} \cdot (\mathbf{p}_k - \mathbf{p}_0)$ (clamped) estimated via lateral virtual line-of-sight probes against the current `OccupancyGrid`. **Delayed-Shift Rule:** enforce strict unshifted $v_{\text{cap}}(\theta_k)$ on immediate knots ($k = 1 \dots k_{\text{safe}}$) and apply the shift on future knots ($k > k_{\text{safe}}$) so the car widens on blind corners without ever violating Anti-ICS if the corner is blocked—automatically vanishing once mapped.
- **Unified Always-Feasible Solver & Exact-Penalty Guarantee:**
  - Single `KinematicMPCC` solver every tick: physical/actuator constraints are hard; environmental/safety constraints (walls/SFCs, Anti-ICS/$v_{\text{cap}}$, Kamm's circle) are softened with non-negative slacks.
  - Crash mitigation: $J_{\text{col}} = \sum_{k=1}^N (w_{\text{wall,lin}} s_{\text{wall},k} + w_{\text{imp}} s_{\text{wall},k} v_k^2)$.
  - **Exact-Penalty Rule:** Never hardcode fixed linear slack weights; derive them dynamically in `SimConfig` from total horizon-scaled progress reward (`margin * (N + N_b) * w_prog * max_speed`, via `total_horizon_knots` when the contingency braking tail is active).
- **Numerical Failsafe Ladder:** Never command `opti.debug.value`. Tick $n+1$: shifted control from tick $n$; Tick $n+2+$: **Failsafe Braking** — Kamm-limited braking + arc-length-tracked pure-pursuit steering (`compute_failsafe_brake_control`). Retry nominal MPC every tick. *(Terminology: **Emergency Braking** is reserved for ICS situations where MPC minimizes impact kinetic energy / crash damage.)*
- **Perception & World (`world.py` — Done through Stage 6, upgraded in Stage 7):**
  - Consolidated track/wall/obstacle generators (`wide_circuit`, `blind_loop`, `dead_end`, `rectangle`, `figure8`). Expose `add_obstacles: bool` in `SimConfig`.
  - `LidarSensor`: 270 rays / $270^\circ$ FOV, `lidar_range = 100 m`, per-ray uniform angular phase jitter, vectorized ray-segment + ray-circle intersection.
  - `OccupancyGrid`: Raw (uninflated) `0.25 m` clamped log-odds grid (`[-5, +5]`, updates `+0.85`/`-0.40`, thresholds `-0.35`/`+0.40`). **Stage 7 upgrade:** Geometric LiDAR wedge rasterization between adjacent rays capped by $\min(r_i - \text{pad}, r_{i+1} - \text{pad}, d_{\min}/\Delta\alpha_i)$ to eliminate sparse long-range `UNKNOWN` slivers without morphological closing or wall erosion. Inflated masks derived on demand in Stage 8.
- **Global Planning Architecture (Stage 8 — Dual D\* Lite + $\beta$):**
  - Clean separation: **Global Planner** picks branches via **Dual D\* Lite** (optimistic `FREE` $\cup$ `UNKNOWN` vs. pessimistic `FREE`-only) and suboptimality-ratio trigger $C_{\text{opt}} < \beta \cdot C_{\text{safe}}$ (anchored at a one-way start/finish choke point on circuits, or fixed goal on mazes). **MPC** optimizes the racing line and blind-corner widening inside the SFCs.
  - **Cadence:** Global D\* Lite + B-spline replanning at **2 Hz + hard validity interrupts** (newly obstructed path, large off-path deviation, lap rollover). Forward-only **SFCs + $v_{\text{cap}}(\theta)$ rebuilt every MPC tick**.
  - **Real-Time / Parallelism Note:** All global planning and map-processing tasks must eventually be interruptible and run asynchronously in parallel (with continuous incremental maintenance / optimistic-heuristic reuse for the pessimistic D\* Lite to avoid Lap-1-closure latency spikes).
- **Stage 12 Upgrades (Sim-to-Real):** F1TENTH Gym, noisy LiDAR, EKF/UKF state estimation, traction-loss detection/handling, actuation latency calibration, fixed non-uniform time steps (plus optional free-variable $\Delta t_k$ benchmark), and `acados` SQP-RTI port.
- **Config Hygiene:** Keep tunable and geometric constants in `config.py` (or derive them programmatically from vehicle/track geometry) rather than hardcoding numeric limits in solver or world code.

---

## Tech Stack & Profiling
- **Dependencies:** `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `planner.py` *(Stage 8)* $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py`.
- **Visualization (`matplotlib` blitted):** Staying on `matplotlib` until FPS becomes limiting (fallback: Rerun or PyQtGraph). Current dashboard includes a pure-greyscale occupancy grid with perceptually-spaced luminance discontinuities between confirmed `OCCUPIED` (dark charcoal → pure black), `UNKNOWN` (medium grey), and confirmed `FREE` (light grey → near-white), optional ground-truth track outline and centerline spline overlays (`show_track_outline = False`, `show_track_spline = False` in `WorldConfig`; enable with `--show-track-outline` / `--show-track-spline`), current-tick LiDAR hits, color-coded MPC horizon (Red = friction+brake, Yellow = friction+accel, Orange = other), and 4 stacked telemetry plots (Velocity, color-coded Acceleration, Steering, and Compute Time profiler) with click and click-and-drag timeline scrubbing (throttled redraws, restoring the previous pause state on release).
- **Simulation Event Text Log (`SimEventLogger` in `save_load.py`):** Immediate-flush plain-text log (default `<save_stem>_events.log`, or `sim_events.log` when `--no-save`; toggle via `cfg.enable_event_log` / `--no-event-log`, override path via `--event-log`). Logs `COLLISION`, `SOLVER_FAIL` and `SOLVER_ACCEPTABLE` (with exact IPOPT `return_status`, `iter_count`, and final `inf_pr` / `inf_du` residuals), `FAILSAFE_TRANSITION` (with episode tick count), `EMERGENCY_BRAKE_ICS` (converged slack above `event_log_slack_thresh`), `SLOW_TICK` (ticks >= `event_log_slow_tick_ms`), `SIM_EXCEPTION`, and a `RUN_SUMMARY` footer.
- **Multi-Car Side-by-Side Benchmarking & Config Split (`config.py`, `sim.py`, `visualize.py`):**
  - `SimConfig` is split into `WorldConfig` (track, obstacles, `dt`, duration, grid bounds) and `CarConfig` (identity/color, vehicle physics, sensors, B-spline, SFC, MPCC weights, logging), with `SimConfig(CarConfig, WorldConfig)` retained as a backwards-compatible facade (`from_parts`, `world_config`, `car_config`).
  - Live multi-car runs via `start_multi_live_simulation()` / `run_multi_simulation()` or CLI flags `--compare-preset {sfc,sfc_poly,sfc_algo,smooth,wall,vis,tail}` / repeatable `--car 'name=...,use_sfcs=true'`, and offline comparison via `--compare runA.npz runB.npz`.
  - Multi-car comparison viewer (`animate_comparison()`) in **Overlay** mode (shared map showing the focused car's occupancy grid/SFCs/LiDAR with all cars overlaid using per-car hue-matched value-differentiated trail/horizon/tail shades; synchronized to the focused car's simulated tick with lagging cars hidden on the map and marked by dark crosshatching on their color-coded selector buttons; switch focus via `1`–`9` / `Tab` or bottom **focus buttons**; includes a configurable historical trail-length text box, wrapped 2-cars-per-row HUD, halved graph line weights, clean compute lines without shaded bars, a consolidated horizontal car-color legend strip above the right-hand telemetry column so each graph's legend shows only its own plot-specific references, and click/drag time scrubbing on the telemetry graphs that throttles redraws and restores the previous pause state on release). Press `c` (or `--match-car-color`) to toggle hue-matched vs. friction/accel limit horizon coloring.
  - **Deprecation Notice:** The separate-world **tiled (`Separate`) comparison view** is **deprecated** and disabled by default (`enable_tiled_view = False` in `WorldConfig`, re-enable with `--enable-tiled-view`) due to render lag, and may be removed in a future update.

---

## Staged Roadmap
1. **Core NMPC *(Done)*:** Kinematic bicycle tracking fixed path in CasADi/IPOPT.
2. **Physics & Limits *(Done)*:** `delta` state, steering rate limits, Kamm's circle slack, power curve.
3. **Cartesian MPCC *(Done)*:** Periodic cubic B-spline, progress maximization, footprint-offset corridor, speed-dependent cubic wall cushion.
4. **Anti-ICS *(Done — Stress Tests Deferred to Stage 9)*:** Unified always-feasible solver, horizon-scaled exact-penalty slacks, 3-circle footprint, failsafe ladder, live blitted viz, atomic `.npz` save/resume.
5. **LiDAR *(Done)*:** 270-ray LiDAR + raw clamped log-odds `OccupancyGrid`, footprint-wide frontier extraction, per-step scan checkpointing.
6. **Wide Circuit, Asymmetric Splines, World Abstraction & Profiling *(Done)*:** Consolidated world/track/obstacle generation into `world.py`, asymmetric `hw_left`/`hw_right` splines, `wide_circuit` (~15 m width, 130 m straight with 1/3-down start, narrow spot, hairpin, optional circular obstacles), 4-panel telemetry with color-coded MPC/accel limits and stacked compute-time profiler.
7. **Zero-Rebuild MPCC, Coarse Contingency Braking Tail, SFCs & Active Perception *(In Progress — Contingency Tail, Polygon SFCs, Event Log & Multi-Car Benchmarking Implemented)*:** Geometric LiDAR wedge rasterization, native parametric `ca.bspline` (`opti.parameter(2, M)`, `M = 75`), embedded coarse contingency braking tail (`use_contingency_tail = True`, 10 knots at `0.6 s`), spline-indexed convex polygon SFCs via iterative tangent half-space clipping (`sfc_expansion_mode = "polygon_decomp"`, `K_max = 8`, deduplicated horizon + fainter contingency-tail visualization; legacy `"three_phase"` and `"alternating"` rectangle modes retained), deceleration-seeded `FAILSAFE_BRAKE` SFC fallback, terminal heading alignment bound (`e_psi_term_max`; hardcoded `e_c_term_max` removed), physics-coupled delayed-shift active perception, immediate-flush simulation event text log (`SimEventLogger` with exact IPOPT diagnostics), `WorldConfig`/`CarConfig` split with two-mode multi-car benchmarking (`--compare-preset`, `--car`, `--compare`), and `FAILSAFE_BRAKE` / historical `g_vis` dashboard overlays.
   - **Feature Reactivation Checklist (Currently Disabled):**
     - [ ] `use_sfcs` (`False`) — reactivate after grounding `sfc_long_fwd_margin` in kinematics and prioritizing lateral expansion.
     - [ ] `bspline_smooth_iters` (`0`) — reactivate frontier-frozen minimum-curvature spline smoothing.
     - [ ] `w_wall` (`0.0`) — reactivate speed-dependent cubic wall cushion.
     - [ ] `add_obstacles` (`False`) — enable interior circular obstacles to verify SFC avoidance.
8. **Dual D\* Lite Planner & Dynamic Corridors (`planner.py`):** On-demand inflated obstacle mask, Dual D\* Lite (optimistic/pessimistic) with $\beta$ suboptimality-ratio trigger and hysteresis, 2 Hz + validity-interrupt replanning, $M$-point B-spline fitting, every-tick forward SFC extraction (handling interior obstacles), and 1D Kamm-aware $v_{\text{cap}}(\theta)$. *(Revisit unknown-region spline smoothing here.)*
9. **Forked Track-Maze, Planner Viz & Deferred Stress Tests:** Forked track-maze with promising dead ends, `matplotlib` rendering of D\* path + SFCs + $v_{\text{cap}}$, plus deferred Stage 4 failsafe ladder and exact-penalty horizon-scaling tests.
10. **Hybrid A\* and/or RRT\*:** Kinematically exact paths, 3-point turns, tight recovery maneuvers.
11. **Reverse Mode:** Cusp-splitting reverse mode (`[-v_rev, 0]`) for dead-end recovery.
12. **Sim-to-Real Prep:** F1TENTH Gym, EKF/UKF, sensor noise, actuation latency, traction loss, non-uniform time steps, `acados` port.

## Open Theoretical Question
- Formal proof eliminating ICS possibility under $v_{\text{cap}}(\theta)$ + terminal alignment bounds assuming accurate kinematics.

## Documentation Conventions
- Keep actual current implementation details in `README.md`.
- Keep future ideas and brainstorming in [`brainstorming.md`](brainstorming.md).
- When completing a stage and handing off to the next, suggest writing a local `README.md` inside the finished stage folder to consolidate an accurate representation of that stage's implementation, including both implementation details and the updates/upgrades implemented since the previous stage.

## TODO
- Next up:
  - apply smoothing the reference spline (but only in regions that are already known to the car)
  - reactivate obstacles
- Investigate: why does the braking part of the spline prefer to curve inwards instead of staying straight? Maybe it needs a tiebreaker to incentivize path along the spline just a little? But that seems like a bad solution. Is it actually limiting itself by curving in, or is it a more optimal solution than I am imagining?
- Investigate: now that the racing horizon has been extended to include a braking horizon, for a given MPC solution how do we know if the car's racing speed is limited by the car's kinematics or by the length of the racing horizon or by the length of the braking horizon? How can we approach this mathematically, and how can we determine what is the limiting factor by analyzing the solutions?
- **Solver Upgrade — Port to `acados`:** Upgrade from CasADi/IPOPT to `acados` (SQP-RTI) for real-time performance, especially with the added contingency braking knots.
- **Learning Primer — Smooth Analytical Gradients in IPOPT:** Create a short learning primer explaining why IPOPT requires smooth analytical gradients (and why discrete polygon switching or non-differentiable outer-loop checks break interior-point convergence).
- **Stage 7 — Active Perception Mathematical Grounding:** Investigate the mathematical grounding of `g_vis · (p_k - p_0)` (world-frame displacement vs. spline-local lateral offset) on curving blind corners.
- **Stage 7 — SFC Kinematics & Lateral-First Expansion:** Ground `sfc_long_fwd_margin` in vehicle kinematics (replacing the `20.0 m` margin), prioritize lateral expansion over the tight chassis core on tight curves, and validate near interior obstacles (`add_obstacles = True`).
- **Stage 7 — Programmatic 3-Circle Footprint:** Derive `circle_offsets` and `circle_radius` programmatically in `config.py` from chassis dimensions (length, width, rear overhang, circle count) instead of hardcoded numeric literals.
- **Stage 7 — Initial Solver Step SFC Seeding:** Decide how SFC seeds should be placed on the initial solver step when no prior path has been generated yet.
- **Stage 7 — Feature Reactivation Checklist:** Once the SFC fixes land, reactivate and verify each disabled toggle listed under Stage 7 above (`use_sfcs`, `bspline_smooth_iters`, `w_wall`, `add_obstacles`).
- **Stage 7 — Lap-Closure `FAILSAFE_BRAKE` Non-Convergence Investigation (Post-SFC):** Event logging is now implemented; after reactivating SFCs (`use_sfcs = True`), investigate the non-convergence / `FAILSAFE_BRAKE` event right before closing the mapped loop (`x ≈ 15–27 m`), checking for hard-constraint conflicts or non-convexity around the unmapped gap.