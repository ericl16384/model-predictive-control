# Stage 6 Planning & Context Handoff (Branching Roads, 2D A*, Dynamic B-Spline, SFCs & $v_{\text{cap}}(\theta)$)

> **Purpose:** Load this file alongside `mpc_project_notes.md` and the current codebase (`config.py`, `world.py`, `mpc.py`, `save_load.py`, `sim.py`, `visualize.py`) to start Stage 6 in a fresh context window.

---

## 1. Current Baseline (End of Stage 5)
* **Dependency Chain:** `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py` *(Stage 6 inserts `planner.py` between `world.py`/`config.py` and `sim.py`)*.
* **Perception & Mapping (`world.py` — Done):**
  * `LidarSensor`: 270 rays over $270^\circ$ forward-centered FOV (`lidar_range = 25 m`, `lidar_mount_offset = 1.2 m`) with per-ray uniform angular phase jitter ($\pm 0.5\,\Delta\theta$) for automatic antialiasing.
  * `OccupancyGrid`: Raw (uninflated) `0.25 m` log-odds grid under a static-world assumption, clamped to `[-5.0, +5.0]`. Occupied-biased updates (`+0.85` / `-0.40`), immediate noiseless thresholds (`-0.35` / `+0.40`). **Do not bake inflation into the raw grid**—derive an inflated obstacle mask on demand for A*.
  * `compute_spline_frontier()`: Walks forward along the spline checking a footprint-wide lateral band ($\pm(\text{circle\_radius} + \text{wall\_hard\_pad})$) against confirmed `FREE` cells.
* **Controller (`mpc.py` — Unchanged from Stage 4):** Unified always-feasible Cartesian MPCC with 5-state kinematic bicycle, Kamm's circle slack, motor power curve, 3-circle wall clearance, horizon-scaled exact-penalty slack weights (`w_wall_lin`, `w_ics_lin`), and scalar terminal Anti-ICS constraint parameterized by `P_theta_frontier`.
* **Infrastructure (`save_load.py`, `visualize.py` — Done):** Atomic incremental `.npz` save/resume (including per-step polar LiDAR scans and `occ_log_odds` grid state), blitted `matplotlib` (`blit=True`) with grayscale + green/red tinted occupancy grid, current-tick red LiDAR hits, top header HUD above the map, and yellow current-state min braking distance on the spline.

---

## 2. Known Limitations Carried Into Stage 6
1. **Stage 5 Anti-ICS Gap (Intentionally Deferred to Stage 6):**
   * Current `mpc.py` enforces Anti-ICS only at $k = N$, allowing current-state ($k = 0$) conservative stopping distance to overshoot into unknown space during blind corners.
   * The scalar 1D braking formula also ignores Kamm's-circle lateral grip and steering limits—a faulty or overly tight spline can still cause a crash because the car cannot steer and brake simultaneously.
   * **Stage 6 Fix:** Replace with backward-integrated curvature-/Kamm-aware $v_{\text{cap}}(\theta_k)$ enforced across **all knots $k = 1 \dots N$** plus tighter terminal alignment bounds ($e_{c,N}, e_{\psi,N}$).
2. **Deferred Stage 4 Stress Tests:** Forced failsafe ladder test (`force_fail_steps` for 3+ consecutive ticks + sudden occlusion) and exact-penalty horizon-scaling verification check have not yet been run.

---

## 3. Stage 6 Scope & Module Plan
* **`config.py`:** Add planner/A* parameters (replan rate 2 Hz, inflation radius, path hysteresis weight/threshold, B-spline control point count $M$, SFC `K_max = 4`, $v_{\text{cap}}(\theta)$ lateral-grip safety factor, terminal alignment bounds).
* **`world.py`:** Add branching road network map generator(s) with intersections and dead ends (generalized wall-segment environments rather than single-corridor splines) and a helper to export an obstacle-inflated binary mask from the raw `OccupancyGrid` without mutating it.
* **`planner.py` (new):**
  * **Frontier / Goal Selection:** Choose exploration target from unknown-bordering confirmed-free cells.
  * **2D Grid A\*:** Run on the inflated occupancy mask at 2 Hz + immediate invalidation interrupts when the active path is blocked, with path hysteresis to prevent branch-switching jitter.
  * **Dynamic B-Spline Fitting:** Resample/smooth A* path into fixed-size $M$ control points for a uniform cubic B-spline.
  * **Safe Flight Corridors (SFCs):** Extract per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ (start with axis-aligned inflated boxes, `K_max = 4`, padded with $0\cdot p_x + 0\cdot p_y \le 1$) behind a swappable interface.
  * **Backward-Integrated Safe Speed Envelope:** Compute $v_{\text{cap}}(\theta)$ anchored at $v_{\text{cap}}(\theta_{\text{frontier}}) = 0$, capped by curvature $\sqrt{a_{\text{lat,safe}}/|\kappa(\theta)|}$, and backward-integrated with Kamm-limited $a_{\text{brake,safe}}$.
* **`mpc.py` (Major Upgrade — Zero Solver Rebuilds):**
  * Replace static `ca.interpolant` with an algebraic uniform cubic B-spline evaluated from `opti.parameter(2, M)` control points.
  * Replace scalar `effective_corridor_half_width` wall bounds with per-knot SFC half-space constraints (`opti.parameter` arrays for $A_k, \mathbf{b}_k$) applied to the 3-circle footprint + $C^2$ normalized cubic cushion on per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$.
  * Replace terminal scalar Anti-ICS with $v_k \le v_{\text{cap}}(\theta_k)$ (passed as `opti.parameter` knots / lookup) across $k = 1 \dots N$, plus terminal bounds on $e_{c,N}, e_{\psi,N}$.
* **`sim.py`, `save_load.py`, `visualize.py`:** Wire in `planner.py` (2 Hz + invalidation), log active B-spline control points / SFCs / A* path for playback, and render A* path + SFC boxes + $v_{\text{cap}}$ telemetry.

---

## 4. Open Decisions to Confirm Before Coding Stage 6
1. **Frontier / Goal-Selection Policy:** Nearest frontier, utility-scored (information gain vs. travel cost + heading alignment to avoid 180° flips before Stage 8 reverse mode), or fixed goal + exploration fallback?
2. **Branching Test Map Design:** What branching road layout to build first (e.g., T-junction / Y-fork with one dead-end branch and one loop, or a small grid of corridors)? Note: Stage 6 is forward-only (reverse mode is Stage 8), so dead ends should either be wide enough for a U-turn or serve as stop-and-replan tests.
3. **Visualization Stack:** Stay on blitted `matplotlib` for Stage 6 (drawing A* polyline + SFC rectangles), or migrate now to **Rerun (`rerun-sdk`)** or **PyQtGraph**?