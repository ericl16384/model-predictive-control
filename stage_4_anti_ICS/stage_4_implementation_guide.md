# Stage 4 Implementation Guide: Anti-ICS, 3-Circle Footprint & Unified Always-Feasible MPCC

> **How to use this guide:** This is a high-level architectural handoff for implementing Stage 4. Read this alongside `notes.md` (which holds the exact equations, parameter definitions, project limitations, and future TODOs).

---

## 1. Module Structure & Dependency Order

Maintain a strict one-way import chain with zero circular dependencies:

`config.py` $\rightarrow$ `mpc.py` $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py`

* **`config.py`:** `SimConfig` dataclass + derived `@property` fields (effective corridor width, `t_delay`, horizon-scaled exact-penalty slack weights). No internal imports.
* **`mpc.py`:** RK4 integrator, `ReferenceSpline` (supporting both **periodic** closed loops and **non-periodic** open/dead-end tracks), and the unified `KinematicMPCC` solver. Imports `config.py`.
* **`sim.py`:** Track generators (rounded rectangle, figure-8, blind-corner loop, dead-end corridor), geometric line-of-sight (LOS) frontier calculator, 3-circle collision verifier, numerical failsafe ladder, and closed-loop `run_simulation()`. Imports `config.py` and `mpc.py`.
* **`visualize.py`:** Animated 2D track dashboard showing the 3-circle car footprint, live LOS visibility frontier ($\theta_{\text{frontier}}$), MPCC horizon, telemetry, and Kamm's circle. Imports `config.py` and `sim.py`.

---

## 2. Key Architectural Changes for Stage 4

### A. `config.py` — Derived Safety & Exact-Penalty Parameters
* Add Stage 4 parameters: sensor visibility range $R_{\text{vis}}$, `max_failsafe_steps` (default `2`), `a_brake_safe_ratio` (`0.7`), 3-circle footprint geometry (`circle_offsets`, `circle_radius`, `wall_hard_pad = 0.05`), and slack multipliers (`wall_slack_margin`, `ics_slack_margin`, `w_imp`).
* **Enforce in code:** Compute `t_delay = max_failsafe_steps * dt` and horizon-scaled linear slack weights (`w_wall_lin`, `w_ics_lin`) as `@property` methods derived from `horizon * w_prog * max_speed`. Never hardcode fixed linear slack constants.
* Add an easy-to-toggle track selector (e.g., `track_type: str = "blind_loop"` or `"dead_end"`, `"rectangle"`, `"figure8"`).

### B. `mpc.py` — Unified Always-Feasible Solver & Non-Periodic Spline
* **`ReferenceSpline`:** Add a `periodic: bool = True` flag. When `False` (dead-end track), clamp $\theta \in [0, L]$ without wrapping across the seam.
* **3-Circle Corridor Enforcement:** Evaluate corridor clearance for all 3 circles along the vehicle centerline (rear, center, front) at each horizon step using the spline tangent/normal.
* **Unified Soft-Constrained Formulation:**
  * Keep dynamics, initial conditions, actuator/state box bounds, and the motor power curve **hard**.
  * Soften 3-circle wall bounds with per-step penetration slack $s_{\text{wall},k} \ge 0$ penalized by $w_{\text{wall,lin}} s_{\text{wall},k} + w_{\text{imp}} s_{\text{wall},k} v_k^2$.
  * Add the delay-adjusted terminal Anti-ICS constraint at $k = N$ using an `opti.parameter` for $\theta_{\text{frontier}}$, softened with $s_{\text{ics}} \ge 0$ and penalized by $w_{\text{ics,lin}} s_{\text{ics}}$.
* **Solver Return Contract:** Return a clean success flag (`converged: bool`) alongside controls and predictions; never silently fall back to `opti.debug.value`.

### C. `sim.py` — LOS Visibility, Test Maps, 3-Circle Verification & Failsafe Ladder
* **New Test Maps:**
  1. **Blind-Corner Closed Loop:** Tight $90^\circ\text{–}180^\circ$ bends where corridor walls occlude sightlines, forcing Anti-ICS braking before Kamm's circle alone would require it.
  2. **Dead-End Corridor (Non-Periodic):** Open track ending in a hard wall where $\theta_{\text{frontier}}$ terminates at $L$, verifying a smooth, complete stop ($v \to 0$).
* **Geometric LOS Frontier:** At each tick, cast sightlines from $(x, y)$ to future spline points up to $R_{\text{vis}}$ and check segment intersection against the corridor walls to find $\theta_{\text{frontier}}$.
* **Numerical Failsafe Ladder:**
  * Track consecutive solver failures (`fail_count`).
  * `fail_count == 1`: Apply shifted control from the last valid plan.
  * `fail_count >= 2`: Apply Kamm-limited maximum safe braking while tracking the last valid planned path's steering on a **position/arc-length distance basis** (not raw time-step indexing).
  * Always retry `mpc.solve()` on every tick to recover immediately.
* **Post-Hoc Verification:** Log 3-circle minimum wall clearance, Anti-ICS slack usage, failsafe activations, and collision flags at every step.

### D. `visualize.py` — Stage 4 Visual Diagnostics
* Render the **3-circle footprint** overlaid on the car polygon.
* Highlight the **visible frontier** ($\theta_{\text{frontier}}$) on the track (e.g., marker + sightline or shaded visible corridor segment).
* Add HUD indicators for `d_visible`, failsafe status, and minimum 3-circle wall clearance.

---

## 3. Verification Checklist (Before Marking Stage 4 Done)
- [ ] **Blind-corner loop:** Car smoothly decelerates *before* blind corners due to $\theta_{\text{frontier}}$ and completes laps with zero 3-circle collisions ($s_{\text{wall}} = 0$).
- [ ] **Dead-end corridor:** Car approaches at speed and comes to a smooth, complete stop before the end wall with zero collisions.
- [ ] **Exact-penalty check:** Doubling `horizon` in `SimConfig` automatically scales `w_wall_lin` and `w_ics_lin` and still produces $s_{\text{wall}} = 0$ on feasible tracks.
- [ ] **Failsafe test (TODO from `notes.md`):** Inject a forced solver failure for 3+ consecutive ticks and verify the `n+1` shifted plan $\rightarrow$ `n+2+` distance-tracked steering + Kamm-limited braking ladder and subsequent recovery.