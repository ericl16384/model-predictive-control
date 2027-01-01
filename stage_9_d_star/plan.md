# Stage 9 Plan — Dual D\* Lite Planner & Dynamic Corridors (`planner.py`)

## Goal & Scope

Replace the temporary Stage 7/8 ground-truth `ReferenceSpline` coupling inside `_run_loop()` with an online, asynchronous **Dual D\* Lite** global/regional planner (`stage_9_d_star/planner.py`). Implementation is intentionally tightly scoped into small, independently verifiable chunks:
- Insert `planner.py` into the active chain: `config.py` → `world.py` / `save_load.py` / `mpc.py` → `planner.py` → `sim.py` → `viz_components.py` / `visualize.py`.
- Preserve the **zero-rebuild contract** with `mpc.py`: `KinematicMPCC.solve()` continues consuming `P_ctrl` `(2, M)` (`M = 75`, `bspline_ctrl_ds = 3.0 m`), per-knot and contingency-tail SFC half-spaces `(P_sfc_Ax, P_sfc_Ay, P_sfc_b)`, `P_g_vis`, `P_s_start`, and `P_theta_frontier_loc` with zero CasADi rebuilds on replans.
- Keep `use_contingency_tail = True` as the default Anti-ICS mechanism while verifying compatibility with `use_vcap = True` where applicable.
- **Last-priority item:** Frontier-frozen minimum-curvature spline smoothing (`bspline_smooth_iters > 0`) is explicitly **last priority** in Stage 9 and likely deferred to a later stage.

---

## Locked-In Architectural Decisions

### 1. One-Way Directional Start/Finish Goal Line
- Placed ahead of the car's starting position (configurable via `goal_line_ahead_m`), oriented perpendicular to the start heading.
- Slightly wider than the local track width so the car cannot skirt around the edge of the line to cheat a lap.
- **One-way graph gate:** Transitions *into* goal-line cells are permitted only from the upstream/forward-travel direction (matching the start heading); backward transitions across the line are blocked. This forces the car to explore beyond the start/finish line on Lap 1 and loop around the circuit to return from the valid direction.

### 2. Hybrid Obstacle Inflation Mask (On-Demand)
Derived on demand from the raw uninflated `OccupancyGrid` without modifying or eroding raw log-odds:
- **Hard lethal core:** Every cell within `circle_radius + wall_hard_pad` (`~1.012 m`, ~4 cells at `grid_res = 0.25 m`) of any confirmed `OCCUPIED` cell is impassable. Guarantees physical 3-circle traversability and prevents routing into gaps narrower than the chassis footprint (`~2.02 m`).
- **Soft proximity cost gradient:** Cells outside the hard lethal core out to `planner_soft_pad_m` (e.g., `~2.5 m` from `OCCUPIED`) carry a smooth decaying traversal penalty. D\* Lite naturally favors the center of corridors without blocking tight valid bottlenecks (such as `wide_circuit`'s `4.8 m` narrow spot or `forked_track`'s obstacle-adjacent gaps), while polygon SFCs and MPCC choose the true racing line inside the corridor.

### 3. 16-Connected Incremental D\* Lite
- **Neighborhood (16-connected):**
  - 4 cardinal moves: `(±1, 0)`, `(0, ±1)` (base cost `1.0`).
  - 4 diagonal moves: `(±1, ±1)` (base cost `√2`).
  - 8 Xiangqi-horse / knight moves: `(±2, ±1)`, `(±1, ±2)` (base cost `√5`).
- **Intermediate-cell ("horse-leg") collision checks:** Diagonal and `(±2, ±1)` / `(±1, ±2)` edges verify their intermediate cells against the hard lethal mask so planned paths cannot clip corners or jump across 1-cell-thick walls.
- **Incremental backwards search:** Searches backwards from the one-way goal line to the car's current grid cell maintaining `g`, `rhs`, priority queue, and heuristic offset `km`. When LiDAR updates change cell states, only locally inconsistent cells and affected edges are repaired instead of restarting from scratch.

### 4. Unified Dual D\* Lite ($\beta$ Suboptimality Ratio + Hysteresis)
- **Optimistic planner (`OPT`):** Plans through `FREE ∪ UNKNOWN` (discovering unmapped shortcuts such as Branch 2 on `simple_forked_track` and `forked_track`).
- **Pessimistic planner (`SAFE`):** Plans strictly through confirmed `FREE` cells (guaranteed mapped route).
- **Single unified rule across all laps:** Select `OPT` when `C_opt < beta * C_safe` (with hysteresis band / minimum hold ticks to prevent oscillation at forks). During Lap 1 before loop closure, `C_safe = ∞`, so the same rule naturally selects `OPT` without special-casing Lap 1.

### 5. Background Worker Thread (2 Hz + Hard Validity Interrupt)
- Runs Dual D\* Lite asynchronously off the main simulation loop so planning never blocks MPC or rendering.
- **Nominal cadence:** Replans at ~2 Hz.
- **Hard validity interrupt:** Immediately triggers replanning whenever newly mapped `OCCUPIED` cells (in the hard lethal mask) invalidate the active path.
- **Thread-safe handoff:** Passes a snapshot (`occ_grid.log_odds` copy + vehicle pose + revision counter) into the worker and publishes an immutable `PlannerOutput` containing active/optimistic/pessimistic polylines, `C_opt`, `C_safe`, active mode (`OPT` / `SAFE`), validity flag, and planner timing breakdown.

### 6. Path-to-Spline Conversion (String-Pulling + Uniform Resampling)
- **Line-of-sight string-pulling:** Shortcuts the raw 16-connected grid polyline against the active planning mask (hard lethal core; plus `FREE`-only check when in `SAFE` mode) to collapse staircase vertices into clean corner-to-corner waypoints without cutting into obstacles.
- **Uniform arc-length resampling:** Walks the straightened polyline at fixed `bspline_ctrl_ds = 3.0 m` spacing (`bspline_n_back = 3` behind the vehicle) to produce the `M = 75` control points `ctrl_pts` expected by `KinematicMPCC`. Keeps parameterization uniform so IPOPT lag/contouring gradients stay well-conditioned.

### 7. Active-Spline SFCs, Frontier, `g_vis` & Decoupled HUD Metrics
- Every tick, extract forward polygon SFCs around the active planned local B-spline `ctrl_pts` (handling interior obstacles including the 5 obstacles on `forked_track`).
- Evaluate `OccupancyGrid.compute_spline_frontier()` and `estimate_visibility_gradient()` strictly against the active planned spline, removing ground-truth `ReferenceSpline` coupling from control.
- Replace `ReferenceSpline`-based lap and distance HUD metrics with cumulative driven arc-length and directional start/finish-line crossing detection.

### 8. Minimal Stage 9 Planner Visualization & Checkpointing
- Plot both optimistic and pessimistic D\* Lite polylines on the map (highlighting which one is active) and show active planner mode (`OPT` / `SAFE`) plus replan timing in the HUD.
- Extend `save_load.py` with pickle-free serialization of planner polylines, costs, and mode (backward-compatible with Stage 7/8 checkpoints).

---

## Incremental Implementation Chunks

| Chunk | Deliverable | Verification Pass Criteria |
|---|---|---|
| **Chunk 1** | **Hybrid Inflation Mask & 16-Connected D\* Lite Core** (`planner.py` + standalone unit test): Euclidean distance transform for hard lethal + soft proximity mask, 16-connected neighbor expansion with horse-leg checks, one-way goal-line gate, incremental `g`/`rhs`/`km` engine. | Hard mask blocks `< 2 * (circle_radius + wall_hard_pad)` gaps while leaving `wide_circuit`'s `4.8 m` bottleneck and `forked_track`'s obstacle gaps open; horse-leg checks block 1-cell wall jumps; one-way gate blocks backward lap shortcuts; incremental repairs match from-scratch search cost and validity. |
| **Chunk 2** | **Dual D\* Lite ($\beta$ + Hysteresis) & String-Pulling / Uniform Resampling** (`planner.py` + standalone unit test): Optimistic (`FREE ∪ UNKNOWN`) and pessimistic (`FREE`-only) instances, unified `C_opt < beta * C_safe` switching + hysteresis, line-of-sight string-pulling, uniform `M = 75` resampling at `bspline_ctrl_ds`. | On partially mapped `forked_track` snapshots: selects `OPT` when `C_safe = ∞`, switches between `OPT` and `SAFE` around `beta` with no flicker inside the hysteresis band, string-pulled polyline never intersects the hard mask, resampled `ctrl_pts` has shape `(2, 75)` and uniform `3.0 m` spacing. |
| **Chunk 3** | **Background Thread & Simulation Integration** (`config.py`, `world.py`, `planner.py`, `sim.py`): Planner config params in `CarConfig`/`WorldConfig`, async 2 Hz + hard validity-interrupt worker thread, decoupling `sim.py` frontier/`g_vis`/SFCs/lap metrics from ground-truth `ReferenceSpline`. | Clean headless runs with `0` collisions on `wide_circuit`, `simple_forked_track`, and `forked_track` (`add_obstacles = True`); main loop never deadlocks on stop/interrupt; validity interrupt triggers replan on newly mapped wall/obstacle intersection; Lap 1 completes via one-way goal line and evaluates Branch 2 shortcut on `forked_track`/`simple_forked_track`. |
| **Chunk 4** | **Minimal Stage 9 Planner Viz & Checkpointing** (`save_load.py`, `viz_components.py`, `visualize.py`): Render optimistic & pessimistic polylines, active planner mode (`OPT`/`SAFE`), driven arc-length + crossing-based lap counter, and `planner_ms` timing; pickle-free `.npz` save/load. | Blitted canvas buffer check confirms polylines and HUD metrics render cleanly without clipping legends; `.npz` checkpoint round-trip preserves planner state and remains backward-compatible with Stage 8 checkpoints. |
| **Chunk 5** *(Last Priority / Likely Deferred)* | **Frontier-Frozen Minimum-Curvature Spline Smoothing**: Test `bspline_smooth_iters > 0` strictly inside confirmed `FREE` space on dynamic D\* Lite splines. | Verified smooth curvature reduction strictly before frontier with zero wall clearance regressions and exact $C^2$ freeze at/beyond frontier. |

---

## Module Impact Summary

| File | Planned Update |
|---|---|
| `config.py` | Add planner parameters (`goal_line_ahead_m`, `planner_soft_pad_m`, `planner_soft_weight`, `planner_unknown_cost`, `planner_beta`, `planner_hysteresis`, `planner_replan_hz`, etc.) to `CarConfig` / `WorldConfig`. |
| `planner.py` *(new)* | Implement hybrid inflation mask, 16-connected incremental D\* Lite (with one-way goal gate & horse-leg checks), Dual D\* Lite manager ($\beta$ + hysteresis), async worker thread (2 Hz + validity interrupt), string-pulling, and uniform `M`-point B-spline resampling. |
| `world.py` | Reuse/adapt `compute_spline_frontier()`, `estimate_visibility_gradient()`, and `extract_spline_indexed_polygon_sfcs()` so they accept arbitrary local `ctrl_pts` without requiring a ground-truth `ReferenceSpline`. |
| `sim.py` | Launch/stop the async planner worker per car, feed snapshots and read `PlannerOutput`, replace `ReferenceSpline` control coupling, switch lap/distance metrics to driven arc-length + one-way start/finish crossing, and log planner mode/timing. |
| `save_load.py` | Add backward-compatible, pickle-free packing/unpacking for planner polylines, costs, and mode. |
| `viz_components.py` | Add artists for optimistic and pessimistic D\* Lite polylines (and optional goal-line marker). |
| `visualize.py` | Wire planner overlays into blitted updates, update HUD text (`mode`, `C_opt`/`C_safe`, crossing-based lap & driven distance), and ensure legend placement above map stays intact. |

