# Stage 7 Planning & Context Handoff (Zero-Rebuild MPCC, SFCs, Multi-Knot $v_{\text{cap}}(\theta)$ & Active Perception)

> **Purpose:** Load this file alongside `mpc_project_notes.md` and the current codebase (`config.py`, `world.py`, `mpc.py`, `save_load.py`, `sim.py`, `visualize.py`) to start Stage 7 in a fresh context window.

---

## 1. Current Baseline (End of Stage 6)
* **Dependency Chain:** `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py` *(Stage 8 will insert `planner.py` before `sim.py`)*.
* **World & Perception (`world.py` — Done):**
  * Consolidated track/wall/obstacle generation (`wide_circuit`, `blind_loop`, `dead_end`, `rectangle`, `figure8`). `wide_circuit` has ~15 m nominal width, ~130 m straight with 1/3-down start, 180° hairpin, asymmetric narrow bottleneck, and optional circular obstacles (currently toggled off by user until SFCs handle interior obstacles).
  * `LidarSensor`: 270 rays / $270^\circ$ FOV, `lidar_range = 50 m`, per-ray uniform angular phase jitter, vectorized ray-segment and ray-circle intersection.
  * `OccupancyGrid`: Raw (uninflated) `0.25 m` clamped log-odds grid (`[-5, +5]`). `compute_spline_frontier()` checks a footprint-wide lateral band against confirmed `FREE` cells.
* **Controller (`mpc.py` — Stage 6):** Unified always-feasible Cartesian MPCC with asymmetric variable-width track splines (`hw_left`, `hw_right`), 3-circle wall clearance, Kamm's circle slack, power curve, horizon-scaled exact-penalty slacks, and scalar terminal-only Anti-ICS (`P_theta_frontier`). Still uses static `ca.interpolant` (cannot replan dynamically without rebuilding the NLP).
* **Simulation, Checkpointing & Visualization (`sim.py`, `save_load.py`, `visualize.py` — Done):**
  * Per-tick timing profiler (`solve_times_ms`, `lidar_times_ms`, `grid_times_ms`, `other_times_ms`).
  * Blitted `matplotlib` dashboard with color-coded MPC horizon & acceleration (Red = max friction + braking, Yellow = max friction + engine accel, Orange = other), 4-panel telemetry (Velocity, Acceleration, Steering, dynamic-y stacked Compute Time bar chart with `snap=False` and `dt` cap line).

---

## 2. Known Limitations Carried Into Stage 7
1. **Horizon-End-Only Anti-ICS & 1D Curvature Blindness:** Current `mpc.py` enforces Anti-ICS only at $k = N$ using a 1D centerline braking formula that ignores Kamm's-circle lateral grip and steering limits, and allows $k = 0$ conservative stopping distance to overshoot $\theta_{\text{frontier}}$.
2. **Static `ca.interpolant` Spline:** Prevents dynamic replanning without rebuilding the CasADi/IPOPT problem.
3. **No Interior Obstacle Constraints:** Circular obstacles are sensed by LiDAR and checked in `sim.py`, but `mpc.py` only constrains outer track walls until SFCs land.
4. **No Active Blind-Corner Perception:** On wide blind corners, the MPC has no incentive to swing wider to expose more road ahead to LiDAR.
5. **Deferred Stage 4 Stress Tests:** Forced failsafe ladder test (`force_fail_steps` for 3+ consecutive ticks + sudden occlusion) and exact-penalty horizon-scaling verification remain scheduled for Stage 9.

---

## 3. Stage 7 Scope & Module Plan

### A. `config.py`
* Add Stage 7 solver parameters:
  * Uniform cubic B-spline control point count $M$ (e.g., `bspline_n_ctrl = 12..20`) and parameter spacing.
  * SFC face cap `sfc_k_max = 4` (padded unused faces: $0\cdot p_x + 0\cdot p_y \le 1$).
  * Backward-integrated $v_{\text{cap}}(\theta)$ parameters: sample count `vcap_n_knots`, lateral safety fraction `a_lat_safe_ratio`, and terminal alignment bounds (`e_c_term_max`, `e_psi_term_max`, softened with exact-penalty slacks if needed for guaranteed feasibility).
  * Active-perception / viewable-road gain parameters (visibility gradient finite-difference step $\Delta d_{\text{vis}}$, cost weight `w_vis` and/or linearized frontier coupling toggle).

### B. `mpc.py` (Major Upgrade — Zero Solver Rebuilds)
1. **Algebraic Uniform Cubic B-Spline (`opti.parameter(2, M)`):**
   * Replace static `ca.interpolant` with a direct algebraic uniform cubic B-spline evaluator over $M$ 2D control points passed as `P_ctrl = opti.parameter(2, M)` (smooth $C^2$ position and tangent derivatives w.r.t. spline parameter $u \in [0, M-3]$, zero solver rebuilds, `acados`-ready).
2. **Per-Knot Safe Flight Corridors (`A_k p_k <= b_k`):**
   * Replace scalar `hw_left` / `hw_right` wall bounds with per-knot linear half-spaces `P_sfc_A` (`N x K_max x 2`) and `P_sfc_b` (`N x K_max`), where `b` is already inset by `circle_radius + wall_hard_pad` (or inset inside the constraint) and applied to all 3 footprint circles with slack `S_wall[k]`.
   * Replace scalar wall cushion with $C^2$ normalized cubic cushion on per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_{k,j}$ inside $d_{\text{margin}}(v_k) = d_0 + \tau_{\text{lat}} v_k$.
3. **Multi-Knot Backward-Integrated $v_{\text{cap}}(\theta_k)$ & Terminal Alignment:**
   * Replace scalar terminal Anti-ICS (`P_theta_frontier`) with `P_vcap` passed as an `opti.parameter` profile evaluated across **all horizon knots $k = 1 \dots N$**:
     $$v_k \le v_{\text{cap}}(\theta_k) + s_{\text{ics}, k}$$
     with horizon-scaled exact-penalty slack weights (`w_ics_lin`).
   * Add tighter terminal alignment bounds on $e_{c,N}$ and $e_{\psi,N}$ (softened with exact-penalty slack to preserve always-feasible structure) so a centerline braking fallback is always feasible from $x_N$.
4. **Active Perception / Viewable-Road Gain:**
   * Pass local visibility gradient `P_vis_grad = opti.parameter(2)` ($\nabla_{x,y}\theta_{\text{frontier}}$) and anchor position `P_vis_ref = opti.parameter(2)` into the solver so the MPC prefers trajectories that expose more viewable road ahead around blind corners (e.g., via cost term $-w_{\text{vis}} \nabla\theta_{\text{frontier}} \cdot (\mathbf{p}_k - \mathbf{p}_0)$ and/or linearized frontier gain in $v_{\text{cap}}$). Must vanish cleanly ($\nabla\theta_{\text{frontier}} = \mathbf{0}$) on mapped track sections so Lap 2+ is purely time-optimal.

### C. Stage 7 Bridge Helpers (`world.py` / `sim.py` — Pre-Stage 8 `planner.py`)
* Until Stage 8 introduces Dual D\* Lite in `planner.py`, provide lightweight per-tick helpers that extract the Stage 7 NLP parameters directly from the existing track spline + `OccupancyGrid`:
  1. **Local $M$-Point B-Spline Window:** Slice/fit $M$ control points ahead of current $\theta_0$.
  2. **Per-Knot SFC Boxes (`K_max = 4`):** Generate inflated free-space boxes around the predicted/reference knots from the raw `OccupancyGrid` (automatically carving around both outer walls and circular obstacles once enabled).
  3. **1D Backward-Integrated $v_{\text{cap}}(\theta)$:** Anchor $v_{\text{cap}}(\theta_{\text{frontier}}) = 0$, cap by $\sqrt{a_{\text{lat,safe}}/|\kappa(\theta)|}$, and backward-integrate Kamm-limited $a_{\text{brake,safe}}$ with $t_{\text{delay}}$.
  4. **Local Visibility Gradient $\nabla_{x,y}\theta_{\text{frontier}}$:** Fast lateral probe (e.g., left/right lateral offsets from current pose or lookahead point) estimating how much $\theta_{\text{frontier}}$ increases by shifting laterally—zeroed out when $\theta_{\text{frontier}}$ is already beyond stopping/horizon reach.

### D. `save_load.py` & `visualize.py`
* Log and optionally overlay active SFC boxes on the map, $v_{\text{cap}}(\theta_0)$ cap curve on the Velocity graph, and the visibility-gradient cue when active on blind corners.
* Add an `SFC/v_cap` slice to the stacked compute-time bar chart (or fold into `Grid/Planner`) to keep profiling real-time margins.

---

## 4. Open Decisions to Confirm Before Coding Stage 7
1. **Viewable-Road Cost vs. Constraint Coupling:** Do you want the blind-corner visibility gain implemented as:
   * *(a) Explicit cost term* ($-w_{\text{vis}} \cdot \text{gain}(\mathbf{p}_k)$, tunable curiosity weight),
   * *(b) Physics-coupled constraint shift* (linearized $\theta_{\text{frontier}}(\mathbf{p}_k)$ shifting $v_{\text{cap}}$ directly so progress reward alone drives widening with zero extra cost weight), or
   * *(c) Hybrid* (both)?
2. **SFC Box Alignment:** Axis-aligned boxes (`K_max = 4`) or path-aligned oriented rectangles (`K_max = 4`)? Both use the exact same `(K_max, 2)` / `(K_max,)` parameter interface in `mpc.py`, while oriented boxes fit diagonal/curved track sections more tightly.
3. **Testing Circular Obstacles:** Once Stage 7's grid-derived SFCs are working, should we re-enable the circular obstacles on `wide_circuit` to verify obstacle avoidance inside the new corridor constraints before moving to Stage 8 Dual D\* Lite?