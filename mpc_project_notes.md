# Learning MPC in simulation to be applied later to hardware

## Challenge statement

High level challenge: Model predictive control (MPC) of a kinematic bicycle model will allow a car explore an unknown system of roads using line-of-sight mapping. Since the environment is unknown, we can't plan to drive around corners fast, since we don't know that the road extends around the bend in the road, and we need to use SLAM with an iterative closest point solver (ICP) to maintain current knowledge of the state. To fuse the lidar-derived location with the vehicle sensors, we will use a Kalman filter. The goal is to safely and efficiently explore in both new and known environments. The vehicle must never crash, nor enter a state where there is insufficient information to select a non-crashing path.

## Simplifications, constraints, for easier problem

However, since this a complicated problem to tackle, I will make some initial simplifications for initial work:
- The map is known *(lifted in Stage 5 via live 2D LiDAR + log-odds occupancy grid)*
- The current vehicle state (position, velocity, heading, etc.) is known
- The vehicle dynamics are known and true

So how do we find the fastest path around a corner in a car? This depends on the forces in the wheels, so we will need a wheel friction estimation function, with which we will constrain the MPC to trajectories that don't cause wheel slip.

How do we make a plan to drive forward when the road ahead is largely unknown? Assume that wherever there is no data for road conditions is an obstacle. This adds another constraint for the MPC.

Also, the wheel in the kinematic bicycle model must be constrained to a minimum and maximum angle. The acceleration from the back wheel must also be constrained to its power curve and the corresponding braking must also be constrained. The acceleration, braking, and turning must all be limited by the friction estimation function.

## AI feedback

### MPC Architecture & Implementation Notes

#### Core Formulation Refinements
- **Dynamics:** Start with a **kinematic bicycle model** (avoids low-speed singularities of dynamic tire models). Keep the plant strictly 5-state `[px, py, psi, v, delta]` and isolate virtual planning variables inside the solver for hardware parity.
- **Friction Limit (Kamm's Circle):** Enforce combined acceleration limit without full slip dynamics (softened with an exact-penalty slack $S \ge 0$ for solver feasibility):
  - $a_{\text{long}}^2 + a_{\text{lat}}^2 \le (\mu g)^2 + S$, where $a_{\text{lat}} = \frac{v^2 \tan(\delta)}{L}$
  - Power curve: smooth velocity-dependent bound $a_{\text{long}} (v + 0.1) \le P_{\max} / m$
- **Steering Rate Limit:** Promote steering angle $\delta$ to a **state** and steering rate $\dot{\delta}$ to a **control input**. Bound $|\dot{\delta}| \le \dot{\delta}_{\max}$ and penalize $\dot{\delta}^2$ (plus $\Delta a^2$ and $\Delta v_\theta^2$) for smooth commands.
- **Path Formulation (Cartesian MPCC, No Frenet):** Stay in Cartesian $(x, y, \psi)$ coordinates rather than Frenet frames to avoid curvature singularities and support general pathfinders (A*, Hybrid A*, RRT*) and reversing.
  - **Asymmetric Variable-Width Track Splines (Stage 6):** Support independent left/right half-width profiles `half_width_left(s)` and `half_width_right(s)` on track splines so maps can feature wide sweeping corners, asymmetric chicanes, and narrow bottlenecks prior to dynamic SFC generation.
  - **Dynamic Parameterized B-Spline (Stage 7):** Use a uniform cubic B-spline evaluated directly from $M$ control points passed as `opti.parameter(2, M)` (rather than a static `ca.interpolant`) for zero solver rebuilds and `acados` readiness. Maximize progress via $-w_{\text{prog}} v_\theta$ and lock $\theta$ via heavy lag error $e_l$ and minimal contouring error $e_c$.
  - **Planning, Frontier Exploration & Reversing (Stages 8, 9, 11):** Run 2D Grid A* on an obstacle-inflated view derived from the raw occupancy grid (0.25 m/cell) at **2 Hz + immediate invalidation interrupts** with **path hysteresis** to prevent jitter. Use **utility-scored, goal-biased frontier selection** paired with optimistic/pessimistic cost comparison (Freespace Assumption with tunable unknown-cell cost multiplier $\alpha$) so the car explores promising shortcuts when potential savings outweigh the detour, while safety remains strictly pessimistic. Split backtracking cusps into separate forward and reverse spline segments (`[-v_rev, 0]`) in Stage 11 to back out of dead ends.
- **Lateral & Collision Safety (SFCs + Speed-Dependent Cushion + 3-Circle Footprint):**
  - **Safe Flight Corridors (Stages 7–8):** Enforce per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ passed as fixed-size `opti.parameter` arrays `(K_max, 2)` and `(K_max,)` (unused faces padded with $0 \cdot p_x + 0 \cdot p_y \le 1$). Start with axis-aligned inflated boxes (`K_max = 4`) behind a swappable interface in `planner.py` *(future upgrade: path-aligned oriented boxes or 6--8 face convex polygons with zero solver changes)*.
  - **Dynamic Soft Cushion:** Avoid heavy centerline tracking so centering in narrow corridors is emergent. Feed per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$ into a $C^2$-smooth normalized cubic penalty inside a speed-dependent buffer $d_{\text{margin}}(v) = d_0 + \tau_{\text{lat}} v$ (calibrate $d_0$ and $\tau_{\text{lat}}$ once sensor noise and actuation latency are modeled).
  - **Hard Clearance (3-Circle Footprint):** Enclose the full $3.2\text{ m} \times 1.6\text{ m}$ vehicle body with **3 evenly spaced circles** along the chassis centerline ($r \approx 0.96\text{ m}$, `wall_hard_pad = 0.05 m`), enforced inside the MPC and verified in `sim.py` / `visualize.py`.
    - *Project Limitation:* Circumscribing the rectangular chassis with 3 circles still inflates the effective lateral half-width along the car's flat flanks by $\sim 0.16\text{ m}$ per side ($0.96\text{ m}$ vs. $0.80\text{ m}$ physical half-width), slightly reducing usable space in tight corridors.
- **World Abstraction, LiDAR Perception & Log-Odds Occupancy Grid (Stages 5–6 — `world.py`):**
  - **World / Track Generation (Stage 6):** Consolidate track and wall-segment generation into `world.py` behind a unified map representation (`wall_P`, `wall_Q`, `start_pose`, and optional `centerline`/`periodic`) so circuit tracks and future forked maze-tracks share one interface with `LidarSensor`, `OccupancyGrid`, and `planner.py`.
  - **2D LiDAR (`LidarSensor`):** 270 rays over $270^\circ$ forward-centered FOV (`lidar_range = 50 m`, increased in Stage 6 so top speed `15 m/s` is reachable on Lap 1 straightaways; mounted `1.2 m` ahead of rear axle) with per-ray uniform random angular phase jitter ($\pm 0.5\,\Delta\theta$) for automatic antialiasing.
  - **Raw Log-Odds Grid (`OccupancyGrid`):** `0.25 m` resolution, **no inflation baked into the raw grid** (inflated masks derived on demand for Stage 8 A*). Static-world assumption with log-odds clamped to `[-5.0, +5.0]` to prevent numerical overflow. Occupied-biased updates (`log_odds_occ = +0.85`, `log_odds_free = -0.40`) prevent grazing rays from erasing walls; thresholds `-0.35` / `+0.40` give immediate tri-state classification in noiseless sim (widen in Stage 12 for noisy LiDAR).
  - **Map-Derived Frontier (`compute_spline_frontier`):** Walks forward along the spline up to `frontier_scan_max` (horizon reach + worst-case stopping distance), checking a footprint-wide lateral band ($\pm(\text{circle\_radius} + \text{wall\_hard\_pad})$) against confirmed `FREE` cells in the raw grid.
- **Longitudinal Safety Envelope (Anti-ICS) & Visibility:**
  - **Terminal Braking Constraint:** Treating unknown space as occupied is insufficient alone. Enforce a delay-adjusted braking envelope softened with a heavy exact-penalty slack $s_{\text{ics}} \ge 0$:
    $$v_k \cdot t_{\text{delay}} + \frac{v_k^2}{2 \, a_{\text{brake,safe}}} \le d_{\text{visible},k} + s_{\text{ics}}$$
    where $t_{\text{delay}} = N_{\text{failsafe}} \cdot \Delta t$ ($0.2\text{ s}$), $d_{\text{visible},k} = \theta_{\text{frontier}} - (\theta_k + \text{front\_reach})$ is the remaining known-free spline arc length, and $a_{\text{brake,safe}} = 0.7 \cdot |a_{\text{brake,max}}|$ as a baseline.
  - **Stage 5 Finding — Horizon-End-Only Anti-ICS Gap:** Enforcing the braking constraint *only* at $k = N$ allows the MPC to rely on zero-delay full nominal braking (`max_brake`) over $k = 0 \dots N$ to satisfy the terminal check, which allows the **current-state** conservative stopping distance ($k = 0$) to extend past $\theta_{\text{frontier}}$ into unknown space. **Fix (Stage 7):** Replace with the backward-integrated $v_{\text{cap}}(\theta_k)$ enforced across **all horizon knots $k = 1 \dots N$**.
  - **Short-Horizon Terminal Safety / Control-Invariant Terminal Set (Stages 7–8 Upgrade):**
    - *Problem (Observed in Stage 4 at $N = 3$):* The longitudinal LOS braking constraint alone cannot prevent wall collisions under a very short horizon because the solver cannot see downstream tight curvature (friction-circle ICS) and can leave the terminal state $k = N$ near a wall or angled toward it ($e_{c,N}, e_{\psi,N}, \delta_N$ unconstrained).
    - *Solution (`planner.py` $\rightarrow$ `mpc.py`):* Compute a lightweight 1D **backward-integrated safe speed envelope** $v_{\text{cap}}(\theta)$ along the active spline outside the NLP (microseconds on CPU):
      1. Anchor $v_{\text{cap}}(\theta_{\text{frontier}}) = 0$.
      2. Cap every knot by corridor curvature: $v_{\text{cap}}(\theta) \le \sqrt{a_{\text{lat,safe}} / |\kappa(\theta)|}$.
      3. Run one backward pass from $\theta_{\text{frontier}}$ to $\theta_0$ integrating Kamm-limited braking ($a_{\text{brake,safe}}$ adjusted for lateral grip).
    - *Constraint:* Replace the scalar $d_{\text{visible}}$ terminal bound with $v_k \le v_{\text{cap}}(\theta_k)$ across $k = 1 \dots N$ (incorporating $t_{\text{delay}}$) plus tighter terminal bounds on lateral offset $e_{c,N}$ and heading error $e_{\psi,N}$ so a centerline braking fallback is always feasible from $x_N$.
    - *Hardware Tradeoff:* Decouples safety from horizon length for cheap onboard CPUs (pairs well with `acados` and/or non-uniform time steps); very short horizons remain collision-free at the cost of more conservative corner entry.
  - **Active Perception / Visibility Gradient (Future Upgrade):** Pass a local visibility gradient $\nabla_{x,y} \theta_{\text{frontier}}$ into the solver ($\theta_{\text{frontier}}(\mathbf{p}_N) \approx \theta_{\text{frontier},0} + \nabla\theta_{\text{frontier}} \cdot (\mathbf{p}_N - \mathbf{p}_0)$) so the MPC is naturally incentivized to swing wider on corner entry to see further around blind bends with LiDAR.
- **Unified Always-Feasible Solver & Exact-Penalty Guarantee:**
  - **Single Solver Architecture:** Use one unified `KinematicMPCC` solver on every tick—no separate emergency solver. Keep **physical and actuator constraints hard** (dynamics, initial state, state/control box bounds, motor power curve) so the solver can never cheat physics, while **softening all environmental and safety constraints** (3-circle corridor walls via $s_{\text{wall},k} \ge 0$, Anti-ICS via $s_{\text{ics}} \ge 0$, Kamm's circle via $S_k \ge 0$) so the NLP is mathematically guaranteed to be structurally feasible from any valid state.
  - **Smooth Crash Mitigation:** Penalize wall penetration with an exact L1 term plus a smooth kinetic-energy / impulse term:
    $$J_{\text{col}} = \sum_{k=1}^{N} \Big( w_{\text{wall,lin}} \, s_{\text{wall},k} + w_{\text{imp}} \, s_{\text{wall},k} \, v_k^2 \Big)$$
    Whenever a collision-free path exists, the exact L1 penalty drives $s_{\text{wall},k} = 0$ identically; if an ICS is ever entered, $s_{\text{wall},k} > 0$ smoothly minimizes impact kinetic energy ($v_k^2$) and penetration depth within the same solve.
  - **Implementation Note — Exact-Penalty Weight Guarantee (Enforce in Code & Architecture):** Whenever designing, adding, or tuning cost weights, we must **always** preserve the exact-penalty condition $w_{\text{lin}} > \|\lambda^*\|_\infty$ so the solver can never "buy" a wall scrape or Anti-ICS violation for extra progress reward. Because cumulative progress reward scales linearly with horizon length $N$ ($J_{\text{prog,max}} = N \cdot w_{\text{prog}} \cdot v_{\max}$), **never hardcode fixed linear slack weights**. Always compute them dynamically as derived properties in `SimConfig` (e.g., `w_wall_lin = wall_slack_margin * N * w_prog * max_speed` and `w_ics_lin = ics_slack_margin * N * w_prog * max_speed`, with a moderate safety multiplier such as $5\times$ to preserve numerical conditioning in IPOPT/`acados`).
- **Numerical Failsafe Ladder:**
  - Never command `opti.debug.value`. Because the unified solver is structurally always-feasible, this ladder acts purely as a safety net for numerical failures or solver timeouts:
  - **Tick $n$:** Nominal MPCC succeeds.
  - **Tick $n+1$ (first failure):** Execute shifted control from tick $n$'s valid plan.
  - **Tick $n+2+$ (subsequent failures):** Apply Kamm-limited maximum safe braking while tracking the last valid path's steering on a position/arc-length distance basis. Retry nominal `mpc.solve()` on every tick for immediate recovery.
- **State Estimation & Traction Loss (Future Upgrade, Stage 12):**
  - Use **EKF or UKF** (not linear KF) for nonlinear vehicle kinematics when fusing ICP/LiDAR SLAM with onboard sensors.
  - **Traction-Loss Event Handling:** Detect tire slip via persistent EKF/UKF yaw-rate residuals vs. kinematic $(v/L)\tan\delta$, dynamically drop the solver's $\mu$ estimate toward kinetic friction $\mu_k < \mu_s$, and prioritize yaw stabilization/counter-steering (plus lateral-grip unloading if $|a_{\text{lat}}|$ saturates Kamm's circle).
- **Non-Uniform / Varied Time Steps (Future Upgrade, Stage 12):**
  - **Recommended First Step (Fixed Non-Uniform Grid):** When porting to `acados` and profiling on target hardware, use a fixed non-uniform `time_steps` schedule (e.g., fine steps early at `0.05 s`, medium mid-horizon at `0.15 s`, coarse late at `0.30 s`) to get $3+\text{ s}$ lookahead in $N \approx 20$ knots with zero extra decision variables, a fixed total horizon $T$ for exact-penalty scaling, and no inter-sample constraint cheating.
  - **Free-Variable $\Delta t_k$ (Optional Research Benchmark):** If later testing adaptive $\Delta t_k \in [\Delta t_{\min}, \Delta t_{\max}]$ as NLP decision variables against the fixed non-uniform baseline:
    - Keep $\Delta t_0$ locked to the real control period.
    - Scale stage costs by $\Delta t_k$ and rate/smoothness costs by $1/\Delta t_k$ (continuous-time integral invariance).
    - Use a hard total-horizon cap $\sum \Delta t_k \le T_{\max}$ (feasible whenever $N \Delta t_{\min} \le T_{\max}$) so exact-penalty slack weights scale cleanly off $T_{\max}$.
    - Guard against **inter-sample constraint cheating** (stretching $\Delta t_k$ across a tight corner apex so knots miss the wall) and growing RK4 error at large $\Delta t_k$.

#### TODOs & Remaining Decisions
- **Next (Stage 6):** Move world/track generation to `world.py`, bump `lidar_range` to `50.0 m`, add asymmetric variable-width spline support (`half_width_left(s)`, `half_width_right(s)`), and build the `wide_circuit` track (~15 m width, narrow spot, hairpin, long straightaway with 1/3-down start).
- **TODO (Stage 7):** Zero-rebuild `mpc.py` upgrade: algebraic uniform cubic B-spline (`opti.parameter(2, M)`), per-knot SFC half-spaces (`K_max = 4` padded), multi-knot backward-integrated $v_{\text{cap}}(\theta_k)$ across $k = 1 \dots N$, and terminal alignment bounds ($e_{c,N}, e_{\psi,N}$).
- **TODO (Stage 8):** Implement `planner.py`: on-demand inflated obstacle mask from raw `OccupancyGrid`, utility-scored goal-biased frontier selection (with optimistic/pessimistic shortcut evaluation), 2 Hz + interrupt 2D A* with hysteresis, $M$-point B-spline fitting, axis-aligned SFC extraction, and 1D Kamm-aware $v_{\text{cap}}(\theta)$.
- **TODO (Stage 9):** Build forked track-maze map (with promising dead ends for later reverse-mode testing), render A* + SFCs + $v_{\text{cap}}$ in `matplotlib`, and run the deferred Stage 4 stress tests (`force_fail_steps` for 3+ consecutive ticks + sudden occlusion, and exact-penalty horizon-scaling verification).
- **Done (Stage 5 Core):** Implemented `world.py` (`LidarSensor` + raw clamped log-odds `OccupancyGrid`), integrated LiDAR mapping and footprint-wide frontier extraction into `sim.py`, added per-step LiDAR scan logging and grid checkpointing to `save_load.py`, and upgraded blitted `visualize.py` (grayscale + green/red tinted grid, current-tick red LiDAR hits, top header HUD above map, yellow minimum-braking-distance spline overlay).
- **Done (Stage 4):** Verified blind-corner loop and dead-end corridor runs with zero 3-circle collisions; implemented arc-length-tracked fallback steering (`compute_ebrake_control` in `sim.py`).
- **Remaining Decisions:**
  - What is the mathematical proof that eliminates the possibility of an ICS when using `d_visible` / $v_{\text{cap}}(\theta)$, assuming accurate kinematics?
- **Stage 5 Known Limitations (Scheduled for Resolution in Stage 7):**
  - *Horizon-End-Only Braking Gap:* Enforcing the delay-adjusted braking constraint only at $k = N$ lets the MPC rely on zero-delay maximum braking (`max_brake`) over $k = 0 \dots N$ to satisfy the terminal check. As a result, the **current-state** conservative stopping distance ($k = 0$, shown as the yellow spline segment) can extend past $\theta_{\text{frontier}}$ into unknown space—if a failsafe triggered at that instant, the car would overshoot the known-free region.
  - *1D Spline-Locked Braking & Curvature/Steering Blindness:* The scalar formula $v t_{\text{delay}} + \frac{v^2}{2 a_{\text{brake,safe}}} \le d_{\text{visible}}$ treats braking as purely 1D along the centerline and ignores both lateral grip consumption (Kamm's circle) and kinematic steering limits ($R_{\min} = L / \tan\delta_{\max}$). If the reference spline is faulty, jagged, or tighter than the car's turning/friction envelope, the vehicle can still crash because it cannot steer hard enough while simultaneously decelerating—even when $d_{\text{visible}}$ appears sufficient.
  - *Resolution (Stages 7–8):* Both limitations are resolved together by replacing the scalar terminal constraint with the curvature- and Kamm-aware backward-integrated safe speed envelope $v_{\text{cap}}(\theta_k)$ enforced across **all horizon knots $k = 1 \dots N$**, paired with tighter terminal alignment bounds ($e_{c,N}, e_{\psi,N}$) and Safe Flight Corridors.

#### Tech Stack
- **Solver (Prototype -> Hardware):** `CasADi` + `IPOPT` (Python) -> port to `acados` for 50--100 Hz real-time execution.
- **Simulation & Visualization:** Custom modular `numpy`/`matplotlib` stack with strict one-way dependency order `config.py` -> `world.py` / `save_load.py` / `mpc.py` -> `planner.py` (Stage 8) -> `sim.py` -> `visualize.py` -> graduate to **F1TENTH Gym** (2D LiDAR + realistic dynamics + ROS 2 bridge) in Stage 12.
  - **Current Visualization (Staying on `matplotlib` through Stages 6–9):** Live-streaming `matplotlib` dashboard with blitting (`blit=True`), frozen layout for 1:1 10 FPS playback, grayscale log-odds `imshow` with green (confirmed free) and red (confirmed blocked) tints, current-tick red LiDAR intersection points, dedicated top HUD axes above the map, yellow current-state Anti-ICS stopping-distance overlay on the spline, graceful terminal `SIGINT` handling, and atomic incremental `.npz` checkpointing/resume (including per-step LiDAR scans for accurate scrubbing) via `save_load.py`.
  - **Visualization Upgrade Possibility (On-Demand if `matplotlib` FPS Drops):**
    - **Rerun (`rerun-sdk`):** Robotics-native live streaming, 2D/3D maps, LiDAR point clouds, and synced time-series scrubbing with a clean path to ROS 2 / F1TENTH in Stage 12.
    - **PyQtGraph:** Fast C++/Qt-backed 60 FPS desktop 2D canvas + real-time telemetry plots if staying in a pure Python desktop window.

#### Staged Roadmap
1. **Core NMPC *(Done)*:** Kinematic bicycle tracking a fixed path in CasADi/IPOPT with steering and acceleration bounds.
2. **Physics & Limits *(Done)*:** Promoted `delta` to state; added steering rate limits, Kamm's circle (with feasibility slack), and motor power curve.
3. **Cartesian MPCC *(Done)*:** Removed fixed target speed; embedded a smooth periodic cubic B-spline in CasADi to maximize progress `theta` subject to Kamm's circle, the power curve, a strict footprint-offset corridor, and a speed-dependent normalized cubic wall cushion.
4. **Anti-ICS *(Core Verified — Stress Tests Deferred to Stage 9)*:** Unified always-feasible solver with horizon-scaled exact-penalty slacks, delay-adjusted Anti-ICS braking envelope (geometric LOS frontier), 3-circle collision footprint enforced in MPC and verified in sim, numerical failsafe ladder (with arc-length-tracked fallback steering), blind-corner loop and dead-end test maps (both verified), plus live-streaming blitted visualization and incremental `.npz` save/resume (`save_load.py`).
5. **LiDAR *(Core Implemented — Multi-Knot Anti-ICS Deferred to Stage 7)*:** 270-ray / $270^\circ$ LiDAR with per-ray angular phase jitter and raw clamped log-odds occupancy grid (`world.py`), footprint-wide spline frontier extraction, per-step scan checkpointing (`save_load.py`), and blitted occupancy-grid + LiDAR visualization (`visualize.py`).
6. **Wide Circuit, Asymmetric Variable-Width Splines & World Abstraction *(Next)*:** Move track/world generation into `world.py`, increase `lidar_range` to `50 m`, add asymmetric left/right `half_width(s)` support to splines and MPCC, and build `wide_circuit` (~15 m width, narrow spot, hairpin, long straight with 1/3-down start).
7. **Zero-Rebuild MPCC Upgrade:** Algebraic uniform cubic B-spline (`opti.parameter(2, M)`), per-knot SFC half-space constraints (`A_k p_k <= b_k`, `K_max = 4` padded), multi-knot backward-integrated $v_{\text{cap}}(\theta_k)$ across $k = 1 \dots N$, and terminal alignment bounds ($e_{c,N}, e_{\psi,N}$).
8. **2D A\* Planner & Dynamic Corridors (`planner.py`):** On-demand inflated obstacle mask from raw `OccupancyGrid`, utility-scored goal-biased frontier selection (with optimistic/pessimistic shortcut logic), 2 Hz + invalidation-interrupt 2D A* with hysteresis, $M$-point B-spline fitting, axis-aligned SFC extraction, and 1D Kamm-aware $v_{\text{cap}}(\theta)$.
9. **Forked Track-Maze, Planner Visualization & Deferred Stress Tests:** Forked paths (track-maze hybrid with promising dead ends), `matplotlib` rendering of A* path + SFC boxes + $v_{\text{cap}}$ telemetry, plus deferred Stage 4 failsafe ladder and exact-penalty horizon-scaling tests.
10. **Hybrid A\* and/or RRT\*:** Kinematically exact paths, 3-point turns, and tight recovery maneuvers.
11. **Reverse Mode Option:** Cusp-splitting reverse mode (`[-v_rev, 0]`) to back out of dead ends in the forked track-maze.
12. **Sim-to-Real Prep:** Move to F1TENTH Gym; add sensor noise, EKF/UKF, actuation latency (calibrating `d_0` and `tau_lat`), traction-loss handling, and fixed non-uniform time steps (plus optional free-variable $\Delta t_k$ benchmark) when porting the solver to `acados`.

#### Usage Examples
##### Stage 5: LiDAR
`python visualize.py --track blind_loop --duration 35`
`python visualize.py --track dead_end --duration 15`