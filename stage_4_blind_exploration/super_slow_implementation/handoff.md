# Stage 4 Architecture & Handoff: Blind Exploration

## Context
Builds directly on Stage 3 (Cartesian MPCC in CasADi/IPOPT with 5-state plant `[px, py, psi, v, delta]`, virtual progress `(theta, v_theta)`, Kamm's circle, motor power curve, and speed-dependent cubic wall cushion). Stage 4 introduces an unknown environment, 360° LiDAR mapping, pathfinding, Safe Flight Corridors, Anti-ICS braking, and dead-end reversing.

---

## Locked-In Architectural Decisions

### 1. Environment, Sensor, & Map
- **Test Map:** Branching road network with dead ends (requiring reversing out of dead ends to explore alternate branches).
- **LiDAR:** 360° spinning LiDAR, 25 m max range.
- **Occupancy Grid:** `0.25 m` per cell with three states (`UNKNOWN`, `FREE`, `OCCUPIED`), updated via raycasting. Unseen space is treated as occupied for driving safety.

### 2. Dynamic Reference Spline & Replanning (Module 1)
- **Zero-Rebuild Parameterized B-Spline (Option 1A):** Replace static `ca.interpolant` with a uniform cubic B-spline evaluated directly from `M` control points passed as `opti.parameter(2, M)`. Zero solver rebuilds on replan; directly compatible with `acados` in Stage 5.
- **Replanning Cadence:** **2 Hz periodic replanning** + **immediate invalidation interrupts**, plus **path hysteresis** (small cost advantage for the current route to prevent A* jitter).
- **Immediate Invalidation Triggers:**
  1. Newly scanned `OCCUPIED` cell overlaps the active spline ahead (within inflated car radius).
  2. Current Safe Flight Corridor box around an upcoming horizon knot becomes invalid.
  3. Car nears the end of the current spline segment or a reversal cusp (e.g., `< 1.0 m`).
  4. IPOPT solve fails and increments the fallback counter.

### 3. Safe Flight Corridors (Module 2)
- **Solver Encoding:** Per-knot linear half-space constraints $A_k \mathbf{p}_k \le \mathbf{b}_k$ passed as fixed-size `opti.parameter` arrays `(K_max, 2)` and `(K_max,)` (unused faces padded with `0*px + 0*py <= 1`).
- **Initial Geometry:** Axis-aligned inflated boxes (`K_max = 4` initially) grown from the occupancy grid. Designed behind a clean swappable interface in `planner.py` so `mpc.py` requires zero changes when upgrading corridor geometry.
- **Wall Cushion Integration:** Per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$ feeds directly into the existing Stage 3 speed-dependent normalized cubic wall cushion.

### 4. Anti-ICS Longitudinal Safety Envelope & Failsafes (Module 4)
- **Terminal Braking Constraint:**
  $$v_N \cdot t_{\text{delay}} + \frac{v_N^2}{2 \, a_{\text{brake,safe}}} \le d_{\text{visible}}$$
  where $d_{\text{visible}} = \theta_{\text{frontier}} - \theta_N$ is the remaining known-free arc length along the spline and $t_{\text{delay}}$ accounts for fallback latency.
- **Braking Budget:** Baseline $a_{\text{brake,safe}} = 0.7 \cdot |a_{\text{brake,max}}|$ to preserve cornering grip on Kamm's circle.
- **Infeasibility Failsafe:** Remove `opti.debug.value` control fallback. On IPOPT failure, execute shifted controls from the last valid plan for 1–2 steps, then trigger emergency braking until recovery or full stop.

### 5. Pathfinder & Dead-End Reversing (Module 5)
- **Pathfinder:** Standard 2D Grid A* on an obstacle-inflated occupancy grid (behind a clean swappable interface).
- **Dead-End / Reversing Policy:** Detect backtracking cusps, split forward and reverse spline segments at cusps, switch MPCC speed bounds to `[-v_rev, 0]`, and back out to the last intersection before resuming forward drive.

---

## Modular Codebase Blueprint & Build Order

| File | Responsibility |
| :--- | :--- |
| `world.py` | Branching road network with dead ends, 360° / 25 m LiDAR raycaster, and 0.25 m occupancy grid. |
| `planner.py` | 2D A* with path hysteresis, cusp splitting, uniform cubic B-spline control-point fitter, and axis-aligned SFC box generator. |
| `mpc.py` | `SimConfig`, 5-state RK4 integrator, and zero-rebuild `KinematicMPCC` (parameterized B-spline, `(A_k, b_k)` corridors, Anti-ICS `d_visible`, reverse gear, shifted-plan + emergency-brake failsafe). |
| `sim.py` | Closed-loop simulation runner (LiDAR -> map -> 2 Hz / interrupt replanner -> 10 Hz MPCC -> plant -> telemetry). |
| `visualize.py` | Live animation of occupancy grid, LiDAR rays, A* path + spline, SFC boxes, car polygon, horizon, telemetry, and Kamm's circle. |

### Proposed Build Order
1. **`world.py`** + quick visual check of the road network, raycaster, and occupancy grid.
2. **`planner.py`** (A*, cusp splitting, B-spline fitter, axis-aligned SFC boxes; temporary manual/nearest-frontier target).
3. **`mpc.py`** (upgrade Stage 3 MPCC to parameterized B-splines, half-space corridors, Anti-ICS, reverse gear, and failsafe).
4. **`sim.py` & `visualize.py`** (wire full closed loop and live animation).
5. **Deferred Stage 4 Polish:**
   - **2-Circle Collision Footprint** (rear + front axle circles so the front bumper cannot clip tight corners).
   - **Frontier / Goal Selection Policy** (reconciling optimistic exploration planning with pessimistic driving safety).

---

## Concepts Covered (Primers Completed)
1. **Rebuilding vs. Replanning vs. Solving:** Why `ca.interpolant` forces symbolic graph rebuilds, how parameterized cubic B-splines avoid them, and why 2 Hz + interrupt replanning with hysteresis prevents jitter.
2. **Knots, Half-Spaces, & SFCs:** MPC shooting nodes, linear inequalities $\mathbf{a}^T \mathbf{p} \le b$, overlapping convex corridors, and fixed-budget parameter padding.
3. **Anti-ICS, `d_visible`, & Failsafes:** Inevitable Collision States, terminal braking envelopes vs. forced $v_N = 0$ stops, and why `opti.debug.value` is unsafe for control.
4. **Map vs. Planner Separation:** Keeping an occupancy grid for perception/SFCs while decoupling pathfinding, and why cusps must be split before spline fitting.

---

## Notes for Future Work, Upgrades, & Learning
*(Include brief code comments at the corresponding interfaces during implementation.)*

- **SFC Geometry Upgrade (`planner.py`):** Upgrade axis-aligned boxes to path-aligned oriented boxes (4 faces) or general convex polygons (6–8 faces) for tighter diagonal and curved-intersection clearance.
- **Hybrid A* Upgrade (`planner.py`):** Strongly preferred future upgrade over 2D A* for kinematically exact paths, 3-point turns inside dead ends, and tight recovery maneuvers when the car gets in a bind.
- **Contingency MPC / Branching Escape Paths (`mpc.py`):** Solve a coupled exploratory branch and a guaranteed-safe local escape/braking branch sharing $u_0$ (e.g., continuing down a known main road if a blind side road is blocked)—less conservative than a single-branch `d_visible` envelope.
- **Physics-Grounded Braking Margin (`mpc.py`):** Refine `a_brake_safe` beyond the naive `0.7` baseline using static vs. kinetic friction margins and explicit fallback delay $t_{\text{delay}}$.
- **ICS Crash-Mitigation Mode (`mpc.py`):** If an ICS is ever entered (e.g., sudden dynamic obstacle or hardware fault), switch to a minimum-kinetic-energy / minimum-impulse collision-mitigation objective.
- **Stage 5 (Sim-to-Real):** Move to F1TENTH Gym, add sensor noise + EKF/UKF and actuation latency (calibrating `wall_margin_base` and `wall_margin_tau`), and port the solver to `acados`.