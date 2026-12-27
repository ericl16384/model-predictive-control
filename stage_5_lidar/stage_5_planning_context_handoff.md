# Stage 5 Planning & Context Handoff (LiDAR & Occupancy Grid)

> **Purpose:** Load this file alongside `mpc_project_notes.md` and the Stage 4 code (`config.py`, `mpc.py`, `sim.py`, `save_load.py`, `visualize.py`) to resume Stage 5 with aligned context.

---

## 1. Current Baseline (End of Stage 4)
* **Dependency Chain:** `config.py` $\rightarrow$ `mpc.py` / `save_load.py` $\rightarrow$ `sim.py` $\rightarrow$ `visualize.py`
* **Verified:** Blind-corner loop and dead-end corridor both run with zero 3-circle collisions ($s_{\text{wall}} = 0$).
* **Infrastructure Ready:** Live-streaming blitted `matplotlib` visualizer (10 FPS / 1:1 timescale), graceful `Ctrl+C` shutdown, and atomic `.npz` checkpointing/resume in `save_load.py`.
* **Stage 5 Goal:** Add `world.py` (`LidarSensor` + `OccupancyGrid`) to replace Stage 4's ground-truth geometric LOS raycaster. Derive $\theta_{\text{frontier}}$ strictly from mapped `FREE` space. **`mpc.py` requires zero changes** (already parameterized by `P_theta_frontier`).

---

## 2. Primers & Architectural Guidance (Answers to Stage 5 Questions)

### Q1. Primer: Log-Odds Floats for Occupancy Grids
Instead of storing raw probabilities $p \in [0, 1]$ per grid cell, robotics occupancy grids store the **log-odds ratio**:
$$l = \log\left(\frac{p}{1 - p}\right) \quad \Longleftrightarrow \quad p = \frac{1}{1 + e^{-l}}$$
* **Why use it:**
  * Under a recursive Bayes filter, updating a cell with a new LiDAR measurement turns multiplication/normalization into **simple addition**: $l_t = l_{t-1} + l_{\text{meas}}$.
  * `l = 0.0` corresponds to $p = 0.5$ (`UNKNOWN`).
  * A ray passing through a cell adds a negative update ($l_{\text{free}} < 0$); a ray hitting a wall adds a positive update ($l_{\text{occ}} > 0$).
  * Clamping $l \in [l_{\min}, l_{\max}]$ (e.g., $[-4.0, +4.0]$) prevents numerical overflow and lets the map adapt if an obstacle later moves.
  * You still get a clean tri-state classification via thresholds: `l < -thresh` $\rightarrow$ `FREE`, `l > +thresh` $\rightarrow$ `OCCUPIED`, else `UNKNOWN`.
* **Recommendation:** Use log-odds floats in `OccupancyGrid` from the start. It adds only ~5 lines of code over deterministic integers and carries directly into Stage 9 when sensor noise is introduced.

### Q2. Footprint-Wide Frontier Check vs. Baking Inflation into the Grid
* **Decision (Aligned):** **Do not bake inflation into the raw `OccupancyGrid`.** Keep the raw grid as a truthful representation of physical `FREE` / `OCCUPIED` / `UNKNOWN` space.
* **Stage 5 Implementation:** When `compute_spline_frontier()` walks forward along the spline from $\theta_0$, check a **footprint-wide band** (e.g., sampling lateral offsets across $\pm(\text{circle\_radius} + \text{wall\_hard\_pad})$ or a small circular cell stencil) against the raw grid. Stop $\theta_{\text{frontier}}$ as soon as any cell in that band is `OCCUPIED` or `UNKNOWN`.
* **Stage 6 Readiness:** When 2D A* needs an obstacle-inflated grid, derive an inflated view/mask from the raw grid without corrupting the underlying map.

### Q3. LiDAR Ray Count, Compute vs. Accuracy, and Spinning/Rotation
* **Realistic Hardware Specs:**
  * *F1TENTH Hokuyo UST-10LX:* ~1081 rays over $270^\circ$ at 40 Hz.
  * *RPLIDAR A1/A2:* ~360–720 rays over $360^\circ$ at 10 Hz.
* **Compute vs. Accuracy (Python/NumPy):**
  * At `0.25 m` grid resolution and `25 m` max range, angular spacing at max range is $R \cdot \Delta\theta$:
    * **360 rays / $360^\circ$** ($\Delta\theta = 1.0^\circ$): $\sim 0.44\text{ m}$ gap at 25 m (dense nearby, minimal gaps far away).
    * **270 rays / $270^\circ$** ($\Delta\theta = 1.0^\circ$): Same angular density, forward-focused like F1TENTH.
  * Vectorized NumPy ray-segment intersection for 270–360 rays against ~800 wall segments takes **~1–3 ms**—negligible compared to IPOPT (~15–40 ms).
* **Spinning / Rotation Speed:**
  * Simulating continuous rolling-shutter motion distortion within a single `0.1 s` tick adds unnecessary complexity for Stage 5 (real 40 Hz LiDARs sweep in 25 ms, and scan deskewing belongs with SLAM/EKF in Stage 9).
  * *Light alternative:* Optionally add a tiny random angular phase offset per tick (e.g., $\pm 0.5 \Delta\theta$) so rays don't stay locked to fixed angles and leave permanent aliasing gaps.

### Q4. Primer: Horizon Cap on Already-Mapped Roads (Static vs. Dynamic World)
* **Static-World Assumption (Stage 5 Default):** Once a cell is mapped `FREE`, it stays `FREE`. On Lap 1, the car brakes for blind corners as it discovers the track; on Lap 2, it knows the road ahead is `FREE` and drives at full Kamm-limited speed.
* **Dynamic-World / "Yellow Flag" Extension (Future):** If obstacles can appear out of sight, you either (a) decay log-odds slowly back toward `0` (`UNKNOWN`) when cells are outside current LOS, or (b) cap $\theta_{\text{frontier}}$ to live LOS when a dynamic-hazard flag is active.
* **Why a Practical Scan Cap Still Matters on Known Roads:** Even when a closed loop is 100% `FREE`, `compute_spline_frontier()` shouldn't walk infinitely around the loop. It only needs to scan forward up to:
  $$d_{\text{scan,max}} = \text{horizon\_reach} + d_{\text{stop}}(v_{\max}) \approx 55\text{–}60\text{ m}$$
  Beyond that distance, the terminal Anti-ICS constraint is already non-binding at `max_speed`, so scanning further has zero effect on the MPC solution.

### Q5. Visualization Package & `save_load.py` Strategy
* **Visualization Recommendation:** Stay with **blitted `matplotlib`** for Stage 5. Updating an `imshow` occupancy-grid layer via `set_data()` is fast, keeps zero new dependencies, and stays plug-and-play. Re-evaluate **Rerun (`rerun-sdk`)** at Stage 6+ when A* search trees and Safe Flight Corridors make `matplotlib` crowded.
* **`save_load.py` (Locked In):** Save **step-by-step LiDAR scans** (`lidar_ranges`, `lidar_hits`) in the `.npz` checkpoint (plus the latest occupancy grid for instant resume) so playback can accurately scrub and replay the map growing frame-by-frame.

---

## 3. Tentative Stage 5 Module Plan
* **`config.py`:** Add LiDAR (`lidar_n_rays`, `lidar_fov_deg`, `lidar_range`, `lidar_mount_offset`) and grid (`grid_res = 0.25`, `grid_pad`, log-odds update/clamp/threshold) parameters.
* **`world.py` (new):** `LidarSensor` (vectorized ray-segment intersection) + `OccupancyGrid` (log-odds updates via ray marching, tri-state query, footprint-wide spline frontier extraction).
* **`sim.py`:** Swap `compute_los_frontier()` for `sensor.scan()` $\rightarrow$ `occ_grid.update()` $\rightarrow$ `occ_grid.compute_spline_frontier()`.
* **`save_load.py`:** Store per-step LiDAR scans + resume grid state.
* **`visualize.py`:** Render 3-state occupancy grid (`imshow`), live LiDAR hits, and mapped-area / map-frontier HUD readouts.

---

## 4. Quick Decisions to Confirm Before Coding Stage 5
1. **Log-odds vs. deterministic tri-state:** Confirm log-odds floats (recommended).
2. **LiDAR FOV & ray count:** Pick `270° / 270 rays` (F1TENTH-like) or `360° / 360 rays` (RPLIDAR-like), and whether to include per-tick angular phase jitter.
3. **Visualization:** Confirm staying with blitted `matplotlib` for Stage 5.