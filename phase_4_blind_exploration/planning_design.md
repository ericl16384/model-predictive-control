# `planner.py` Design Document (Stage 4)

## Purpose
Converts the current `OccupancyGrid` and vehicle state into a `SplineSegment` (M control points, gear, and `theta_frontier`) and a per-knot `Corridor` (`A_k p_k <= b_k`) for `KinematicMPCC`. Designed with plain duck-typed classes/functions so 2D A* can later be upgraded to Hybrid A*, and axis-aligned SFC boxes can be upgraded to oriented boxes or 6–8 face convex polygons with zero changes to `mpc.py`.

---

## 1. Obstacle Inflation & Driving Safety
- **Pessimistic Driving Grid:** Treat both `OCCUPIED (1)` and `UNKNOWN (-1)` as impassable when inflating obstacles by `cfg.car_half_width + cfg.wall_hard_pad` (`0.95 m`, ~4 cells at `0.25 m/cell`) for SFC generation and collision checks.
- **Optimistic Exploration Grid (for Frontier Planning):** Allow A* to route *to* frontier cells (free cells adjacent to unknown cells) while keeping the driven spline's `theta_frontier` strictly bounded by the last known-free cell along the spline.

## 2. 2D Grid A* with Path Hysteresis
- **Search:** 8-connected 2D A* on the inflated occupancy grid with Euclidean heuristic.
- **Path Hysteresis:** Apply a small cost discount (e.g., 5–10%) to cells within a narrow band of the previous active path to prevent A* from jittering between near-equal routes on every 2 Hz replan.
- **Immediate Invalidation Triggers (checked in `sim.py` or `Planner.needs_replan()`):**
  1. Newly scanned `OCCUPIED` cell overlaps the active spline ahead within the inflated car radius.
  2. Current SFC box around an upcoming horizon knot becomes invalid.
  3. Car approaches the end of the current spline segment or a reversal cusp (`< 1.0 m`).
  4. `mpc.py` returns a fallback status (`shifted_fallback` or `emergency_brake`).
- **Future Upgrade Hook:** Swap 2D A* for **Hybrid A*** (kinematically exact paths, 3-point turns inside dead ends, and tight recovery maneuvers).

## 3. Cusp Detection & Dead-End Reversing
- **Cusp Splitting:** Scan the A* polyline for sharp direction reversals (dot product of consecutive segment tangents `< 0`, or heading change `> 120°`).
- Split the path into ordered segments at each cusp.
- Assign `gear = +1` (forward) or `gear = -1` (reverse) based on alignment with the car's current heading.
- Never fit a single cubic B-spline across a cusp; emit only the active segment to `mpc.py` and trigger `mpc.reset_warm_start()` when transitioning across a cusp.

## 4. Parameterized Cubic B-Spline Fitter
- Resample the active A* polyline uniformly at `cfg.spline_ds` (`2.0 m`).
- Pad or truncate to exactly `M = cfg.spline_num_ctrl` (`25`) control points (duplicating the terminal point if the remaining segment is shorter than `(M - 3) * ds`).
- Compute `theta_frontier`: march along the fitted spline and find the largest arc length `theta` where all cells within the inflated car radius are `FREE (0)`.
- Return `SplineSegment(ctrl_pts, ds, length, theta_frontier, gear)`.

## 5. Safe Flight Corridor (SFC) Generator
- **Initial Geometry:** Axis-aligned inflated boxes (`K_max = 4` faces: `+x, -x, +y, -y`) grown outward cell-by-cell from each predicted horizon knot `(px_k, py_k)` until hitting an `OCCUPIED` or `UNKNOWN` cell, then shrunk by `cfg.car_half_width + cfg.wall_hard_pad`.
- **Encoding:** Pack into `Corridor(A, b)` of shapes `(N, K_max, 2)` and `(N, K_max)`. Any unused faces are padded with `A = [0, 0]`, `b = 100.0`.
- **Future Upgrade Hook:** Swap axis-aligned boxes for path-aligned oriented boxes (4 faces) or convex polygons (6–8 faces) by changing `cfg.sfc_max_faces`—zero solver changes required in `mpc.py`.

## 6. Goal / Frontier Selection (Initial Baseline)
- Start with a simple **nearest-reachable-frontier** selector (or manual waypoint override for debugging).
- Deferred Stage 4 polish: information-gain / heading-aligned frontier scoring to avoid oscillating between branches.

## 7. Public Interface (Duck-Typed)
```python
class Planner:
    def __init__(self, cfg: SimConfig): ...
    def needs_replan(self, state: np.ndarray, grid: OccupancyGrid, active_spline: SplineSegment | None, mpc_status: str) -> bool: ...
    def plan(self, state: np.ndarray, grid: OccupancyGrid, goal_xy: np.ndarray | None = None) -> SplineSegment: ...
    def build_corridor(self, grid: OccupancyGrid, spline: SplineSegment, X_pred: np.ndarray) -> Corridor: ...
```

## 8. Standalone Verification (`if __name__ == "__main__":`)
- Construct a synthetic `OccupancyGrid` with a T-junction and a dead end, run `Planner.plan()` and `Planner.build_corridor()`, and plot:
  1. Inflated occupancy grid and A* polyline.
  2. Fitted `M`-control-point B-spline and `theta_frontier` marker.
  3. Axis-aligned SFC boxes along the horizon.