# Stage 7 — Blind Cornering, Zero-Rebuild MPCC, Contingency Braking Tail & Polygon SFCs

This document consolidates the final implementation of `stage_7_blind_cornering/` at stage closure, capturing both the active architecture/defaults and every upgrade introduced since Stage 6 (`stage_6_racing_track_improvements`).

---

## Overview

Stage 7 transitions the stack from a static `ca.interpolant` centerline corridor MPCC (Stage 6) to a zero-rebuild, hardware-parity local planner/controller built around:
- A parametric local cubic B-spline updated in place every tick,
- Spline-indexed convex polygon Safe Flight Corridors (SFCs),
- An embedded coarse contingency braking tail guaranteeing Anti-ICS inside confirmed `FREE` space,
- Physics-coupled active blind-corner perception,
- Conservative LiDAR wedge rasterization on the raw occupancy grid,
- Immediate-flush event logging, and
- Multi-car Overlay benchmarking with a modularized visualization layer.

---

## Upgrades Since Stage 6

### Control, Spline & Safety Architecture
- **Zero-Rebuild Algebraic Uniform Cubic B-Spline (`mpc.py`, `world.py`):** Replaced Stage 6's static `ca.interpolant` with a native parametric `ca.bspline` driven by `opti.parameter(2, M)` (`bspline_n_ctrl = 75`, `bspline_ctrl_ds = 3.0 m`, `bspline_n_back = 3`), eliminating solver rebuilds when the reference path updates.
- **Frontier-Frozen Minimum-Curvature Smoothing (`world.py`):** Added an optional online biharmonic relaxation pass on control points strictly before $\theta_{\text{frontier}}$ (clamped inside confirmed `FREE` space with a dense post-pass clearance check), freezing control points at/beyond $\theta_{\text{frontier}}$. Currently left disabled (`bspline_smooth_iters = 0`) pending verification.
- **Embedded Coarse Contingency Braking Tail (`mpc.py`, `config.py`):** Replaced centerline-curvature `v_cap(theta)` with an embedded braking tail branching from `(X[:, N], Theta[N])` over `contingency_knots = 10` knots at `contingency_dt = 0.6 s` (2-substep RK4 integration). Enforces braking-only controls (`[-a_brake_safe, 0]`), conservative Kamm's circle (`a_fric_safe = 0.7 * mu * g`), 3-circle SFC/wall constraints with zero progress reward, terminal stop `v_end <= S_b_stop`, and confirmed-`FREE` frontier reach—all softened with exact-penalty slacks scaled across `total_horizon_knots` ($N + N_b$).
- **Spline-Indexed Convex Polygon SFCs (`world.py`, `mpc.py`):** Added per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ passed as fixed-size `opti.parameter` arrays (`sfc_k_max = 8`, unused faces padded). Default mode `sfc_expansion_mode = "polygon_decomp"` performs iterative tangent half-space clipping (DecompUtil / Liu et al. style) seeded on consecutive spline segments spaced by `sfc_station_ds`, with strict lateral `FREE`-space nudging and vertex pruning to $\le K_{\max}$ faces. Both racing horizon and contingency tail knots bind to shared polygons before `mpc.solve()`.
- **Deceleration-Seeded `FAILSAFE_BRAKE` SFC Fallback & Terminal Heading Bound:** Updated `FAILSAFE_BRAKE` recovery seeding to use decelerated rollout poses when SFCs are active, enforced terminal heading alignment (`e_psi_term_max = 25 deg`), and removed the hardcoded terminal contouring limit (`e_c_term_max`).
- **Active Blind-Corner Perception (`world.py`, `mpc.py`):** Added physics-coupled linearized frontier shift $\Delta\theta_{\text{vis}}(\mathbf{p}_k) = \gamma \, \nabla\theta_{\text{frontier}} \cdot (\mathbf{p}_k - \mathbf{p}_0)$ estimated via lateral virtual LOS probes against the current `OccupancyGrid`. Uses a delayed-shift rule (strict unshifted reach on $k = 1 \dots k_{\text{safe}}$, shifted reach on $k > k_{\text{safe}}$) to widen into blind corners without violating Anti-ICS.
- **Realistic Steering Rate Limit (`config.py`):** Lowered `max_steer_rate` to `50 deg/s` (~1.4 s lock-to-lock).
- **Config Hygiene & Legacy Cleanup (`config.py`):** Removed dead legacy items `vis_range` (duplicate of `lidar_range`) and `effective_corridor_half_width`, and derived `spline_pad_fwd` and `sfc_max_long_fwd` programmatically.

### Perception, Diagnostics & Benchmarking
- **Geometric LiDAR Wedge Rasterization (`world.py`):** Filled adjacent-ray wedges up to $\min(r_i - \text{pad}, r_{i+1} - \text{pad}, d_{\min}/\Delta\alpha_i)$ to eliminate sparse long-range `UNKNOWN` slivers without morphological closing or wall erosion.
- **Simulation Event Text Log (`save_load.py`, `sim.py`):** Added immediate-flush `SimEventLogger` recording `COLLISION`, `SOLVER_FAIL`, `SOLVER_ACCEPTABLE` (with exact IPOPT `return_status`, `iter_count`, `inf_pr`, `inf_du`), `FAILSAFE_TRANSITION`, `EMERGENCY_BRAKE_ICS`, `SLOW_TICK`, `SIM_EXCEPTION`, and a `RUN_SUMMARY` footer. *(Terminology: `FAILSAFE_BRAKE` = solver failure fallback; `EMERGENCY_BRAKE_ICS` = converged ICS crash-damage minimization.)*
- **Split Config Schema (`config.py`):** Split monolithic `SimConfig` into `WorldConfig`, `CarConfig`, and `VisualConfig`, keeping `SimConfig` as a backwards-compatible facade (`from_parts`, `world_config`, `car_config`, `visual_config`).
- **Multi-Car Benchmarking (`sim.py`, `visualize.py`, `viz_components.py`):** Added live and offline multi-car comparison via `start_multi_live_simulation()` / `run_multi_simulation()`, `--compare-preset`, repeatable `--car`, and `--compare`.

### Visualization Refactor & Polish
- **Modular Architecture (`viz_components.py`, `visualize.py`):** Split the monolithic `visualize.py` (2,353 lines) into reusable components in `viz_components.py` (`OccupancyGridReplayer`, `TimelineScrubber`, `MapContextArtists`, `CarTrajectoryArtists`, `_SafeTextBox`, `setup_blitted_animation`, `show_with_sigint`) and a streamlined `visualize.py` (1,420 lines).
- **Dashboard Upgrades:**
  - Pure-greyscale occupancy grid with perceptually spaced luminance discontinuities between `OCCUPIED`, `UNKNOWN`, and `FREE`.
  - Overlay multi-car comparison mode synchronized to the focused car's simulated tick, color-coded selector buttons with dark crosshatching for lagging cars, wrapped 2-cars-per-row HUD, consolidated horizontal car-color legend strip, and Enter/blur-committed historical trail-length box (clipping both driven trails and `g_vis` sticks).
  - Unified driven trail and MPC horizon colors per car (distinguished by car placement and line thickness) with lighter dashed contingency tails and fainter contingency-tail SFC polygons.
  - Configurable `graph_line_width` (default `1.5 pt`), clean compute lines without shaded bars, and clickable/draggable `TimelineScrubber` (throttled redraws, restoring previous pause state on release, held alive via `fig._timeline_scrubber`).
  - Ground-truth track walls + obstacles (`show_track_outline`), centerline spline (`show_track_spline`), and 3-circle footprint (`show_footprint_circles`) all default to `False`.
- **Visualization Bug Fixes:** Resolved `ResizeEvent` `AttributeError` in `TextBox`, out-of-band `draw_event` blit-cache recovery, `TimelineScrubber` garbage collection in single-car mode, Kamm's circle toggle bug checking raw arg instead of resolved config, missing `contingency_preds` bounds check, and obstacle visibility leaking when `show_track_outline = False`.

---

## Module Structure

```
config.py          -> WorldConfig, VisualConfig, CarConfig, SimConfig facade, presets/parser
world.py           -> Track/obstacle generators, LidarSensor, OccupancyGrid (wedges), local B-spline, SFCs, LOS probes
save_load.py       -> Atomic .npz save/resume, LiveSimBuffer, SimEventLogger
mpc.py             -> Zero-rebuild CasADi/IPOPT KinematicMPCC + contingency braking tail + failsafe controller
sim.py             -> Single-car and multi-car live/offline simulation loops & event logging
viz_components.py  -> Reusable artists, grid replayer, TimelineScrubber, safe widgets, blit recovery
visualize.py       -> Single-car and comparison dashboards, CLI entry point
```

Dependency flow: `config.py` $\rightarrow$ `world.py` / `save_load.py` / `mpc.py` $\rightarrow$ `sim.py` $\rightarrow$ `viz_components.py` / `visualize.py`.

---

## Key Configuration Defaults (`config.py`)

| Category | Setting | Default |
|---|---|---|
| World | `track_type` / `add_obstacles` | `"wide_circuit"` / `True` |
| Clock & Grid | `dt` / `sim_duration` / `grid_res` | `0.2 s` / `120.0 s` / `0.25 m` |
| Vehicle | `wheelbase` / `max_steer` / `max_steer_rate` | `2.5 m` / `35 deg` / `50 deg/s` |
| Limits | `max_accel` / `max_brake` / `power_to_mass` / `mu` | `4.5 m/s^2` / `-6.0 m/s^2` / `44.0 W/kg` / `0.80` |
| Footprint | `circle_offsets` / `circle_radius` / `wall_hard_pad` | `(0.1333, 1.2, 2.2667) m` / `0.962 m` / `0.05 m` |
| Horizon & Tail | `horizon` / `use_contingency_tail` / `contingency_knots` / `contingency_dt` | `20` / `True` / `10` / `0.6 s` |
| B-Spline | `bspline_n_ctrl` / `bspline_ctrl_ds` / `bspline_n_back` / `bspline_smooth_iters` | `75` / `3.0 m` / `3` / `0` |
| SFCs | `use_sfcs` / `sfc_expansion_mode` / `sfc_k_max` / `sfc_station_ds` | `True` / `"polygon_decomp"` / `8` / `5.0 m` |
| Wall Cushion | `w_wall` / `wall_margin_base` / `wall_margin_tau` | `40.0` / `0.15 m` / `0.08 s` |
| Active Perception | `vis_shift_gamma` / `vis_shift_k_safe` / `vis_shift_max` | `0.5` / `2` / `15.0 m` |
| LiDAR | `lidar_n_rays` / `lidar_fov_deg` / `lidar_range` | `270` / `270 deg` / `50.0 m` |
| Visuals | `enable_tiled_view` / `show_track_outline` / `show_track_spline` / `show_footprint_circles` | `False` / `False` / `False` / `False` |
| Visuals | `match_path_color_to_car` / `show_kamm_circle` / `graph_line_width` | `False` / `False` / `1.5 pt` |

---

## CLI Usage

```bash
# Single-car live run (saves checkpoints + event log)
python stage_7_blind_cornering/visualize.py

# Single-car with ground-truth overlays and Kamm's circle
python stage_7_blind_cornering/visualize.py --show-track-outline --show-track-spline --show-footprint-circles --kamm

# Resume or view a saved checkpoint
python stage_7_blind_cornering/visualize.py --load sim_save.npz --no-resume

# Live multi-car A/B comparison preset
python stage_7_blind_cornering/visualize.py --compare-preset sfc_poly
python stage_7_blind_cornering/visualize.py --compare-preset tail

# Custom multi-car overrides
python stage_7_blind_cornering/visualize.py --car "name=SFC On,use_sfcs=true" --car "name=SFC Off,use_sfcs=false"

# Offline comparison of saved checkpoints
python stage_7_blind_cornering/visualize.py --compare runA.npz runB.npz
```

---

## Deprecated / Optional Legacy Toggles

Retained in Stage 7 solely for A/B benchmarking or backward compatibility:
- `use_vcap = False` — 1D safe speed envelope superseded by the embedded contingency braking tail.
- `sfc_expansion_mode = "three_phase"` / `"alternating"` — oriented-rectangle SFC modes superseded by `"polygon_decomp"`.
- `use_sfcs = False` — spline-corridor wall bounds retained for diagnostic comparisons.
- `enable_tiled_view = False` — separate-world tiled comparison view deprecated due to render lag (re-enable with `--enable-tiled-view`).

---

## Known Limitations & Carry-Over Items

See the root [`README.md`](../README.md) `## TODO` section for the active backlog carried forward from Stage 7, including:
- Reactivating and verifying frontier-frozen minimum-curvature spline smoothing (`bspline_smooth_iters > 0`).
- Investigating lap-closure `FAILSAFE_BRAKE` non-convergence (`x ≈ 15–27 m`) with `SimEventLogger`.
- Grounding `sfc_long_fwd_margin` in vehicle kinematics and clarifying initial-step SFC seeding.
- Investigating inward-curving contingency braking tails and speed-limiting factor analysis (kinematics vs. racing horizon vs. braking horizon).
- Mathematical grounding of `g_vis · (p_k - p_0)` on curving blind corners.
- Programmatic 3-circle footprint derivation and centralized CLI parser choices from `config.py`.
- Visualization render speed, automated tests/determinism checks, and future `acados` SQP-RTI port.

