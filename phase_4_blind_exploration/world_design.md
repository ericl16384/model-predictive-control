# `world.py` Design Document (Stage 4)

## Purpose
Provides the ground-truth branching road network, 360° 2D LiDAR sensor simulation, and incremental 3-state occupancy grid mapping. Designed as a plain duck-typed module importing shared types (`SimConfig`, `LidarScan`, `OccupancyGrid`) from `config.py`, so it can later be swapped for F1TENTH Gym or a ROS 2 bridge without touching `mpc.py` or `planner.py`.

---

## 1. Ground-Truth World Representation (Parametric $\rightarrow$ Rasterized)
- **Parametric Road Network:** Define roads as a list of centerline polylines (straight segments and circular arcs) with a configurable road half-width (e.g., `2.5–3.0 m`, matching Stage 3's full-size car dimensions inside a `60×60 m` to `80×80 m` world).
  - Include at least one T-intersection / Y-branch and one or more dead ends to test exploration and dead-end reversing.
  - Keeping the parametric definition allows future upgrades (e.g., analytical wall distance queries or custom map presets like the Stage 3 rectangle).
- **Rasterized Ground-Truth Mask:** Rasterize the parametric road network onto a boolean grid (`True = FREE`, `False = OCCUPIED`) at `cfg.grid_resolution = 0.25 m/cell`.
  - Rasterization makes LiDAR raycasting fast, deterministic, and independent of road geometry complexity.

## 2. 360° LiDAR Raycaster
- **Parameters:** `cfg.lidar_range = 25.0 m`, `cfg.lidar_num_rays = 360` (1° spacing).
- **Algorithm:** Digital Differential Analyzer (DDA / Amanatides-Woo grid traversal) on the rasterized ground-truth mask from the car's `(px, py)` position.
- **Output:** Returns a `LidarScan(angles, ranges, hits, endpoints)` dataclass from `config.py`.
- **Future Upgrade Hook:** Optional Gaussian range noise and pose noise for Stage 5 (Sim-to-Real / EKF).

## 3. Incremental Occupancy Grid
- **State Encoding (`int8`):**
  - `-1`: `UNKNOWN` (initial state of all cells; treated as occupied by the planner and SFC generator for driving safety)
  - `0`: `FREE`
  - `1`: `OCCUPIED`
- **Update Rule:** For each ray in `LidarScan`, trace cells from `(px, py)` to `endpoints[i]` using Bresenham/DDA:
  - Mark traversed interior cells as `FREE (0)`.
  - If `hits[i]` is `True`, mark the terminal cell as `OCCUPIED (1)`.
- **Helper Methods:**
  - `world_to_grid(x, y) -> (row, col)` and `grid_to_world(row, col) -> (x, y)`
  - `is_free(x, y) -> bool`

## 4. Public Interface (Duck-Typed)
```python
class World:
    def __init__(self, cfg: SimConfig, preset: str = "branching_dead_end"): ...
    def get_spawn_state(self) -> np.ndarray: ...          # [px, py, psi, v, delta]
    def scan_lidar(self, state: np.ndarray) -> LidarScan: ...
    def update_occupancy_grid(self, state: np.ndarray, scan: LidarScan) -> OccupancyGrid: ...
    def check_collision(self, state: np.ndarray) -> bool: ...
```

## 5. Standalone Verification (`if __name__ == "__main__":`)
- Instantiate `World(SimConfig())`, place the car at the spawn state, run 1–2 LiDAR scans, and display a Matplotlib figure showing:
  1. Ground-truth road network (parametric centerlines + rasterized walls).
  2. Live 360° LiDAR rays and hit points.
  3. Resulting 3-state occupancy grid (`UNKNOWN` gray, `FREE` white, `OCCUPIED` black).