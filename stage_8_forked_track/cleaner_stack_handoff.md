# Stage 8 Cleaner Stack Handoff (`spline → FREE-only SFCs → solver`)

> **Scope:** Refactor **`stage_8_forked_track/`** to remove the redundant 1D centerline frontier bottleneck and conflicting legacy modes while keeping the blind-corner look-around incentive (`g_vis`). Keep `stage_9_d_star/` untouched (it will be synced/updated afterward).

---

## 1. Context & Problem Statement

In `sim_save.npz` / `sim_save_events.log` (`forked_track`, `add_obstacles = True`, `k = 148`, `t = 29.6 s`), the car permanently stops (`v = 0.0 m/s`, `EMERGENCY_BRAKE_ICS`) in front of **Obs 2** (`center = (112.97, 50.46)`, `r = 1.80 m`, `s = 325.85 m`):
- **SFCs are healthy:** Every polygon SFC through and past Obs 2 expands cleanly (`area = 125.9–208.2 m²`, `min_inset = +1.43 m` to `+3.82 m`), and the solver logs `s_wall = 0.0000 m`.
- **Root cause:** Obs 2's edge sits `0.95 m` from the spline centerline. `OccupancyGrid.compute_spline_frontier()` checks a fixed centerline-centered strip `[-band_hw, +band_hw]` where `band_hw = circle_radius + wall_hard_pad = 1.012 m`. Because `0.95 m < 1.012 m`, the frontier falsely halts in front of Obs 2 (`d_front = 1.95 m < front_reach = 3.28 m`).
- **Deadlock:** The 1D contingency-tail frontier inequality (`Theta_b[N_b] + front_reach + v_N * t_delay <= theta_frontier_loc + d_theta_vis_N + S_b_front`) becomes permanently infeasible (`s_ics = 1.3275 ≈ 3.28 - 1.95`), locking the car at `v = 0`.

With polygon SFCs + the contingency braking tail already enforcing 2D `FREE`-only 3-circle safety directly, the 1D centerline frontier check and the unknown-space SFC fallback are redundant crutches from Stage 7.

---

## 2. Target Architecture Changes (`stage_8_forked_track/`)

### 1. Strictly `FREE`-Only SFCs (`world.py`)
- In `extract_spline_indexed_polygon_sfcs()`, remove the `use_free_only = False` (`sub >= occ_thresh`) fallback so every polygon SFC treats both `OCCUPIED` and `UNKNOWN` cells as blocking (`sub > free_thresh`).
- Stop/skip station segments that have no confirmed `FREE` segment (guaranteeing at least 1 `FREE` polygon around the vehicle pose if needed to avoid returning an empty list).
- In `assign_knots_to_sfcs()`, knots seeded beyond the `FREE` boundary naturally clamp to the last valid `FREE` polygon.

### 2. SFC-Native `t_delay` & Removing `S_b_front` (`mpc.py`, `sim.py`)
- Remove `S_b_front`, `P_theta_frontier_loc`, and the 1D `compute_spline_frontier()` inequality from `KinematicMPCC` and `_run_loop()`.
- At the start of the contingency braking tail branching from `(X[:, N], Theta[N])`, add a **coasting/reaction step** of duration `t_delay = max_failsafe_steps * dt` (`0.4 s`, holding `a = 0`, `delta_dot = 0`, 1 RK4 step) constrained inside a `FREE`-only SFC using the 3-circle footprint.
- Follow the coasting step with the `N_b` braking knots (`a ∈ [-a_brake_safe, 0]`, `a_fric_safe`, terminal stop `v_end <= S_b_stop`), all strictly inside `FREE`-only SFCs.
- Keep `S_b_wall` and `S_b_stop` slacks with horizon-scaled exact-penalty weights (`w_wall_lin`, `w_ics_lin`).

### 3. Keep Blind-Corner Active Perception (`g_vis`) (`world.py`, `mpc.py`, `config.py`, `sim.py`)
- **Yes — keep the blind-corner look-around incentive along the reference spline.**
- Derive the frontier arc-length used by `estimate_visibility_gradient()` (and HUD `front` telemetry) from the `FREE`-only SFC reach (e.g., last `FREE` station `s_mid` / forward extent) rather than the centerline-only `compute_spline_frontier()` band.
- Keep the lateral virtual LOS probes against already-mapped `OCCUPIED` cells to compute `g_vis`.
- Apply `compute_vis_shift()` as a gentle direct visibility-gain reward in the MPCC objective on future knots (`k > vis_shift_k_safe`, weighted by a new `w_vis` parameter in `CarConfig`) so the car still widens on blind corners **without ever relaxing `FREE`-only SFC safety**. `g_vis` still vanishes automatically once the track is mapped.

### 4. Remove Conflicting Legacy Modes (`config.py`, `mpc.py`, `world.py`, `sim.py`)
- Drop `use_sfcs = False` (spline-corridor wall bounds) and `use_vcap = True` (`P_vcap`, `S_ics`, `apply_vcap_constraint`, `bspline1d_fn`, `compute_kamm_vcap`).
- Update `make_comparison_cars()` presets in `config.py` (remove or update `sfc` / `tail` presets that toggled `use_sfcs` / `use_vcap`).
- Check `save_load.py`, `visualize.py`, and `visualize_web.py` for any references to removed fields/params so checkpoints and UIs stay compatible (preserve backward-compatible loading of older `.npz` checkpoints if needed).

---

## 3. Documentation & Hygiene Rules (`AGENTS.md`)

- **No inline `TODO` comments** in source code; record any follow-ups in root `README.md` under `## TODO`.
- Root `README.md` is already pre-updated with this active plan. **After implementing and verifying**, update `README.md` again (Core/Lateral/Longitudinal sections, Deprecated/Removed list, and remove completed bullets from `## TODO`) so it maintains exact parity with the code.

---

## 4. Verification Checklist

1. **Headless 40 s run on `forked_track` (`add_obstacles = True`):** passes Obs 2 (`s ≈ 325.8 m`) smoothly with `0` collisions and no `EMERGENCY_BRAKE_ICS` deadlock.
2. **Headless 30 s run on `wide_circuit` (`add_obstacles = True`):** `0` collisions; `|g_vis| > 0` on Lap 1 blind corners and returns to `0` once mapped.
3. **Headless 20 s run on `simple_forked_track`:** `0` collisions.
4. **Web viz & CLI check:** run `pytest stage_8_forked_track/test_visualize_web.py` and verify `visualize.py --compare-preset` choices work cleanly.

