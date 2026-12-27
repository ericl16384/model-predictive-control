# Stage 7 Implementation Handoff (Ready to Code)

> **Purpose:** Load this handoff with `mpc_project_notes.md` and the current codebase (`config.py`, `world.py`, `mpc.py`, `save_load.py`, `sim.py`, `visualize.py`) to begin implementing Stage 7 immediately. All architectural decisions are locked in.

---

## 1. Current Baseline (End of Stage 6)

* **Dependency Chain:** `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py` *(Stage 8 inserts `planner.py` before `sim.py`)*.
* **`world.py`:** Track generators (`wide_circuit`, `blind_loop`, `dead_end`, `rectangle`, `figure8`), vectorized 270-ray / $270^\circ$ `LidarSensor` with per-ray uniform angular bin jitter, and raw uninflated `0.25 m` clamped log-odds `OccupancyGrid` (`[-5, +5]`) with footprint-wide `compute_spline_frontier()`.
* **`mpc.py`:** Unified always-feasible Cartesian MPCC using static `ca.interpolant` with asymmetric `hw_left`/`hw_right` walls, 3-circle footprint (`circle_offsets = (0.1333, 1.2, 2.2667)`, `circle_radius = 0.962`, `wall_hard_pad = 0.05`), Kamm's circle slack, power curve, horizon-scaled exact-penalty slacks, and scalar terminal-only Anti-ICS (`P_theta_frontier`).
* **`sim.py` / `save_load.py` / `visualize.py`:** Closed-loop runner, 3-circle collision verifier (walls + obstacles), failsafe ladder, atomic `.npz` checkpointing, per-component compute profiler, and blitted 4-panel `matplotlib` dashboard.



---

## 2. Locked-In Stage 7 Architectural Decisions

### A. Long-Range LiDAR Gap Fix — Geometric Wedge Rasterization (No Morphological Closing)

* **Wedge rasterization in `OccupancyGrid.update()`:** Because each ray is jittered strictly within its own angular bin, adjacent rays remain sorted ($\Delta\alpha_i = \theta_{i+1} - \theta_i \in (0^\circ, 2^\circ]$) with non-overlapping wedges; `np.unique` deduplicates shared border cells.
* **Conservative radius cap:** A straight triangle chord lies strictly inside the circular arc (sagitta $\le 0.015\text{ m}$ at $100\text{ m}, 2^\circ$). Cap each wedge radius to prevent wall erosion and hiding obstacles between wide rays:

$$r_{\text{wedge}, i} = \min\!\left(r_i - \text{pad},\; r_{i+1} - \text{pad},\; \frac{d_{\min}}{\Delta\alpha_i}\right)$$



where $\text{pad} \approx 1.0 \times \text{grid\_res}$ and $d_{\min} \approx 0.75\text{ m}$ is the minimum detectable obstacle width.
* **No morphological closing** (explicitly rejected to avoid expanding known free space into concave unknown notches).

### B. Zero-Rebuild Algebraic Uniform Cubic B-Spline + Minimum-Curvature Local Pass

* **NLP spline (`mpc.py`):** Replace static `ca.interpolant` with an algebraic uniform cubic B-spline evaluated directly from `P_ctrl = opti.parameter(2, M)` (smooth $C^2$, zero solver rebuilds, `acados`-ready).


* **Online minimum-curvature pass (zero-cheating):** Run cheap projected-gradient / Gauss-Seidel minimum-curvature relaxation on the local $M$-point window, clamping control points strictly inside confirmed `FREE` lateral intervals from `OccupancyGrid` (inset by `circle_radius + wall_hard_pad`), followed by a fast dense-sample post-pass check pulling back any control points whose B-spline convex hull grazes non-free cells.
* **Frontier freezing:** Freeze control points at and beyond $\theta_{\text{frontier}}$ (and anchor points behind the car) at their unoptimized positions. Uniform cubic B-splines guarantee $C^2$ continuity across the frontier automatically, with zero cheating in unknown space and zero conflict with blind-corner widening.
* **Deferred note:** Revisit smoothing in unknown/optimistic regions once Stage 8 Dual D* Lite is in place.

### C. Per-Knot Safe Flight Corridors (SFCs) — Path-Aligned Oriented Rectangles (`K_max = 4`)

* **NLP interface (`mpc.py`):** Replace scalar wall bounds with per-knot linear half-spaces `P_sfc_A` (`N x K_max x 2`) and `P_sfc_b` (`N x K_max`, padded with $0\cdot p_x + 0\cdot p_y \le 1$) applied to all 3 footprint circles with slack `S_wall[k]`, plus a $C^2$ normalized cubic cushion on per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_{k,j}$ inside $d_{\text{margin}}(v_k) = d_0 + \tau_{\text{lat}} v_k$.


* **Extraction:** Extract path-aligned oriented rectangles (`K_max = 4`) around predicted/reference knots from `OccupancyGrid` (automatically carving around outer walls and interior circular obstacles).
* **Deferred note:** Arbitrary convex quadrilaterals or 6–8 sided polygons are deferred to a future stage (requires zero NLP interface changes).

### D. Multi-Knot Backward-Integrated $v_{\text{cap}}(\theta_k)$ & Terminal Alignment

* **1D Kamm-aware envelope (computed outside NLP):**
1. Anchor $v_{\text{cap}}(\theta_{\text{frontier}, 0} - \text{front\_reach}) = 0$.
2. Cap by safe cornering grip $v_{\text{lat}}(s) = \min(v_{\max}, \sqrt{a_{\text{fric,safe}} / \vert{}\kappa(s)\vert{}})$, with $a_{\text{fric,safe}} = 0.7\,\mu g$.
3. Backward-integrate Kamm-limited braking: $a_{\text{brake,avail}} = \min\!\big(0.7\,\vert{}a_{\text{brake,max}}\vert{},\; \sqrt{\max(0, a_{\text{fric,safe}}^2 - a_{\text{lat}}^2)}\big)$.
4. Derate/shift by failsafe latency $t_{\text{delay}} = N_{\text{failsafe}} \cdot \Delta t$.


* **NLP representation:** Pass `P_vcap` as control points of a smooth 1D uniform cubic B-spline over local spline parameter $u \in [0, M-3]$, enforced across **all knots $k = 1 \dots N$** ($v_k \le v_{\text{cap}}(\theta_k) + s_{\text{ics}, k}$) with horizon-scaled exact-penalty slacks (`w_ics_lin`).


* **Terminal alignment:** Add tightened bounds on $e_{c,N}$ and $e_{\psi,N}$ (softened with exact-penalty slacks to preserve always-feasible structure).



### E. Active Blind-Corner Perception — Physics-Coupled Delayed Linearized Shift

* **Visibility gradient (zero-cheating):** Before the solve, run fast virtual line-of-sight probes from hypothetical car lateral offsets ($\mathbf{p}_0 \pm \Delta d\,\mathbf{n}$) against **already-mapped `OCCUPIED` cells** in `OccupancyGrid` to estimate $\mathbf{g}_{\text{vis}} \approx \nabla_{x,y}\theta_{\text{frontier}}$ (zeroed when $\theta_{\text{frontier}}$ is beyond horizon/stopping reach so Lap 2+ is purely time-optimal).
* **Delayed-Shift Rule (Strict Anti-ICS Safety):**
* **Immediate knots ($k = 1 \dots k_{\text{safe}}$, e.g. $k = 1, 2$):** Enforce **strict, unshifted** $v_{\text{cap}}(\theta_k)$.
* **Future knots ($k > k_{\text{safe}}$):** Evaluate $v_{\text{cap}}\!\big(\theta_k - \Delta\theta_{\text{vis}}(\mathbf{p}_k)\big)$, where $\Delta\theta_{\text{vis}}(\mathbf{p}_k) = \text{clip}\!\big(\gamma\,\mathbf{g}_{\text{vis}} \cdot (\mathbf{p}_k - \mathbf{p}_0),\; -\Delta\theta_{\max},\; +\Delta\theta_{\max}\big)$.


* **Conservatism factor $\gamma$ (Most Recent Decision):** Hardcode `vis_shift_gamma = 0.5` in `SimConfig` (no online rolling-average auto-adjustment, no manual per-track tuning).

### F. Config & Testing Defaults

* Keep `lidar_range = 100.0`.


* Expose `add_obstacles: bool = False` in `SimConfig` (wired into `generate_wide_circuit()`) to test interior circular obstacle avoidance with SFCs once Stage 7 is working.



---

## 3. Implementation Checklist for Next Session

1. **`config.py`:** Add Stage 7 parameters (`bspline_n_ctrl`, `sfc_k_max = 4`, `vcap_n_knots`, `a_lat_safe_ratio = 0.7`, `e_c_term_max`, `e_psi_term_max`, `vis_probe_offset`, `vis_shift_gamma = 0.5`, `vis_shift_k_safe = 2`, `vis_shift_max`, `lidar_wedge_d_min`, `add_obstacles`).
2. **`world.py`:** Implement conservative LiDAR wedge rasterization in `OccupancyGrid.update()`; wire `cfg.add_obstacles`; add Stage 7 bridge helpers (local $M$-point B-spline + frontier-frozen minimum-curvature pass, oriented-rectangle SFC extractor, Kamm-aware backward-integrated $v_{\text{cap}}$, virtual-probe $\mathbf{g}_{\text{vis}}$).
3. **`mpc.py`:** Upgrade `KinematicMPCC` to algebraic uniform cubic B-spline (`P_ctrl`), per-knot SFC half-spaces + per-face cubic cushion, multi-knot parameterized `P_vcap` with delayed linearized visibility shift, and softened terminal alignment bounds.
4. **`sim.py`, `save_load.py`, `visualize.py`:** Integrate bridge helpers into `_run_loop`, checkpoint/log SFCs, $v_{\text{cap}}(\theta_0)$, visibility gradient, and planner/SFC compute time, and add map/velocity overlays to the live blitted dashboard.