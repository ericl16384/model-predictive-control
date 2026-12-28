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
  - **Safe Flight Corridors (Stages 7–8):** Per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ passed as fixed-size `opti.parameter` arrays `(K_max, 2)` and `(K_max,)` (padded with $0\cdot p_x + 0\cdot p_y \le 1$). Start with path-aligned **oriented rectangles (`K_max = 4`)** in Stage 7; upgrading the extractor to arbitrary convex quadrilaterals or 6–8 face polygons is a **future improvement** requiring zero solver changes.
  - **Dynamic Soft Cushion:** $C^2$-smooth normalized cubic penalty on per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$ inside speed-dependent buffer $d_{\text{margin}}(v) = d_0 + \tau_{\text{lat}} v$ (calibrate $d_0, \tau_{\text{lat}}$ in Stage 12).
- **Longitudinal Safety (Anti-ICS) & Active Perception (Stage 7):**
  - **Multi-Knot Safe Speed Envelope $v_{\text{cap}}(\theta)$:** Replaces the Stage 4/5 terminal-only scalar braking bound (which allowed $k=0$ conservative stopping distance to overshoot $\theta_{\text{frontier}}$ and ignored curvature/Kamm limits). Computed outside the NLP: anchor $v_{\text{cap}}(\theta_{\text{frontier}}) = 0$, cap by curvature $\sqrt{a_{\text{fric,safe}}/|\kappa(\theta)|}$, and backward-integrate Kamm-limited $a_{\text{brake,avail}}$ (scaled by `a_brake_safe_ratio = 0.7`, accounting for $t_{\text{delay}}$). Passed as a smooth parameterized 1D profile `P_vcap` and enforced via $v_k \le v_{\text{cap}}(\theta_k) + s_{\text{ics}, k}$ across **all knots $k = 1 \dots N$** plus tighter terminal alignment bounds ($e_{c,N}, e_{\psi,N}$).
  - **Active Perception / Viewable-Road Gain (Stage 7):** Physics-coupled linearized frontier shift $\Delta\theta_{\text{vis}}(\mathbf{p}_k) = \gamma \, \nabla\theta_{\text{frontier}} \cdot (\mathbf{p}_k - \mathbf{p}_0)$ (clamped) estimated via lateral virtual line-of-sight probes against the current `OccupancyGrid`. **Delayed-Shift Rule:** enforce strict unshifted $v_{\text{cap}}(\theta_k)$ on immediate knots ($k = 1 \dots k_{\text{safe}}$) and apply the shift on future knots ($k > k_{\text{safe}}$) so the car widens on blind corners without ever violating Anti-ICS if the corner is blocked—automatically vanishing once mapped.
- **Unified Always-Feasible Solver & Exact-Penalty Guarantee:**
  - Single `KinematicMPCC` solver every tick: physical/actuator constraints are hard; environmental/safety constraints (walls/SFCs, Anti-ICS/$v_{\text{cap}}$, Kamm's circle) are softened with non-negative slacks.
  - Crash mitigation: $J_{\text{col}} = \sum_{k=1}^N (w_{\text{wall,lin}} s_{\text{wall},k} + w_{\text{imp}} s_{\text{wall},k} v_k^2)$.
  - **Exact-Penalty Rule:** Never hardcode fixed linear slack weights; derive them dynamically in `SimConfig` from horizon-scaled progress reward (`margin * N * w_prog * max_speed`).
- **Numerical Failsafe Ladder:** Never command `opti.debug.value`. Tick $n+1$: shifted control from tick $n$; Tick $n+2+$: Kamm-limited e-brake + arc-length-tracked pure-pursuit steering (`compute_ebrake_control`). Retry nominal MPC every tick.
- **Perception & World (`world.py` — Done through Stage 6, upgraded in Stage 7):**
  - Consolidated track/wall/obstacle generators (`wide_circuit`, `blind_loop`, `dead_end`, `rectangle`, `figure8`). Expose `add_obstacles: bool` in `SimConfig`.
  - `LidarSensor`: 270 rays / $270^\circ$ FOV, `lidar_range = 100 m`, per-ray uniform angular phase jitter, vectorized ray-segment + ray-circle intersection.
  - `OccupancyGrid`: Raw (uninflated) `0.25 m` clamped log-odds grid (`[-5, +5]`, updates `+0.85`/`-0.40`, thresholds `-0.35`/`+0.40`). **Stage 7 upgrade:** Geometric LiDAR wedge rasterization between adjacent rays capped by $\min(r_i - \text{pad}, r_{i+1} - \text{pad}, d_{\min}/\Delta\alpha_i)$ to eliminate sparse long-range `UNKNOWN` slivers without morphological closing or wall erosion. Inflated masks derived on demand in Stage 8.
- **Global Planning Architecture (Stage 8 — Dual D\* Lite + $\beta$):**
  - Clean separation: **Global Planner** picks branches via **Dual D\* Lite** (optimistic `FREE` $\cup$ `UNKNOWN` vs. pessimistic `FREE`-only) and suboptimality-ratio trigger $C_{\text{opt}} < \beta \cdot C_{\text{safe}}$ (anchored at a one-way start/finish choke point on circuits, or fixed goal on mazes). **MPC** optimizes the racing line and blind-corner widening inside the SFCs.
  - **Cadence:** Global D\* Lite + B-spline replanning at **2 Hz + hard validity interrupts** (newly obstructed path, large off-path deviation, lap rollover). Forward-only **SFCs + $v_{\text{cap}}(\theta)$ rebuilt every MPC tick**.
  - **Real-Time / Parallelism Note:** All global planning and map-processing tasks must eventually be interruptible and run asynchronously in parallel (with continuous incremental maintenance / optimistic-heuristic reuse for the pessimistic D\* Lite to avoid Lap-1-closure latency spikes).
- **Stage 12 Upgrades (Sim-to-Real):** F1TENTH Gym, noisy LiDAR, EKF/UKF state estimation, traction-loss detection/handling, actuation latency calibration, fixed non-uniform time steps (plus optional free-variable $\Delta t_k$ benchmark), and `acados` SQP-RTI port.

---

## Tech Stack & Profiling
- **Dependencies:** `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `planner.py` *(Stage 8)* $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py`.
- **Visualization (`matplotlib` blitted):** Staying on `matplotlib` until FPS becomes limiting (fallback: Rerun or PyQtGraph). Current dashboard includes grayscale+green/red occupancy grid, current-tick LiDAR hits, color-coded MPC horizon (Red = friction+brake, Yellow = friction+accel, Orange = other), and 4 stacked telemetry plots (Velocity, color-coded Acceleration, Steering, and dynamic-y stacked Compute Time profiler).

---

## Staged Roadmap
1. **Core NMPC *(Done)*:** Kinematic bicycle tracking fixed path in CasADi/IPOPT.
2. **Physics & Limits *(Done)*:** `delta` state, steering rate limits, Kamm's circle slack, power curve.
3. **Cartesian MPCC *(Done)*:** Periodic cubic B-spline, progress maximization, footprint-offset corridor, speed-dependent cubic wall cushion.
4. **Anti-ICS *(Done — Stress Tests Deferred to Stage 9)*:** Unified always-feasible solver, horizon-scaled exact-penalty slacks, 3-circle footprint, failsafe ladder, live blitted viz, atomic `.npz` save/resume.
5. **LiDAR *(Done)*:** 270-ray LiDAR + raw clamped log-odds `OccupancyGrid`, footprint-wide frontier extraction, per-step scan checkpointing.
6. **Wide Circuit, Asymmetric Splines, World Abstraction & Profiling *(Done)*:** Consolidated world/track/obstacle generation into `world.py`, asymmetric `hw_left`/`hw_right` splines, `wide_circuit` (~15 m width, 130 m straight with 1/3-down start, narrow spot, hairpin, optional circular obstacles), 4-panel telemetry with color-coded MPC/accel limits and stacked compute-time profiler.
7. **Zero-Rebuild MPCC, Multi-Knot $v_{\text{cap}}(\theta)$, SFCs & Active Perception *(Next)*:** Geometric LiDAR wedge rasterization, algebraic uniform cubic B-spline (`opti.parameter(2, M)`) with frontier-frozen minimum-curvature smoothing, path-aligned oriented-rectangle SFCs (`K_max = 4` padded), multi-knot backward-integrated $v_{\text{cap}}(\theta_k)$ across $k = 1 \dots N$ + terminal alignment bounds ($e_{c,N}, e_{\psi,N}$), and physics-coupled delayed-shift active perception.
8. **Dual D\* Lite Planner & Dynamic Corridors (`planner.py`):** On-demand inflated obstacle mask, Dual D\* Lite (optimistic/pessimistic) with $\beta$ suboptimality-ratio trigger and hysteresis, 2 Hz + validity-interrupt replanning, $M$-point B-spline fitting, every-tick forward SFC extraction (handling interior obstacles), and 1D Kamm-aware $v_{\text{cap}}(\theta)$. *(Revisit unknown-region spline smoothing here.)*
9. **Forked Track-Maze, Planner Viz & Deferred Stress Tests:** Forked track-maze with promising dead ends, `matplotlib` rendering of D\* path + SFCs + $v_{\text{cap}}$, plus deferred Stage 4 failsafe ladder and exact-penalty horizon-scaling tests.
10. **Hybrid A\* and/or RRT\*:** Kinematically exact paths, 3-point turns, tight recovery maneuvers.
11. **Reverse Mode:** Cusp-splitting reverse mode (`[-v_rev, 0]`) for dead-end recovery.
12. **Sim-to-Real Prep:** F1TENTH Gym, EKF/UKF, sensor noise, actuation latency, traction loss, non-uniform time steps, `acados` port.

## Open Theoretical Question
- Formal proof eliminating ICS possibility under $v_{\text{cap}}(\theta)$ + terminal alignment bounds assuming accurate kinematics.

## TODO
- **Stage 7 — SFC Expansion Order & Curves:** Review iterative alternating SFC expansion (`du_step`, `dv_step`) vs. lateral-first/longitudinal-first expansion on tight curves and near interior obstacles (`add_obstacles=True`).
- TODO (Stage 7 review): Review SFC expansion order (lateral-first vs. longitudinal-first) and how it trades off cornering width vs. longitudinal pinching on curves.
- TODO (Stage 7 review): Review iterative alternating SFC expansion (du_step=1.0, dv_step=0.5) on tight curves and near interior obstacles.
- Visualize emergency braking: on steps when EBRAKE is activated, render the path the car has followed in bright red (not the red used for regular braking) instead of in blue, with twice the line weight as normal path. Also make the zlevel such that it displays on top of the path, and also on top of the remaining mpc solution.
- Visualize active vis grad: render the green perpendicular line on every step the car has already driven, and render it underneath the existing blue path line.
- How should the SFC seeds be placed on the initial solver step (when no path has been generated)?
- In stage 7, why does the car like to take turns so slow and tight (even with SFCs disabled)?