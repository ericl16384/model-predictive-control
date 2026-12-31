# Stage 8 Plan — Deceptive Forked Tracks (`world.py`)

## Goal & Design Intent

Introduce two selectable forked tracks while keeping `"wide_circuit"` intact for Stage 7 regression comparisons:
- **`simple_forked_track`** *(renamed from `deceptive_fork`, Phase 1)*: Uniform 12.0 m width, evenly spaced horizontal legs, smooth circular arcs, and unobstructed roads — serves as the clean geometric baseline.
- **`forked_track`** *(Phase 2)*: Visually varied version of the same two-branch deceptive-fork topology with a strictly horizontal bottom starting straight, smoothly curving/angled non-horizontal and non-vertical remaining paths, smooth width variation, interior circular obstacles (toggleable via `add_obstacles`), and visible interior island walls (minimum thickness ≥ 1.0 m).

The track is designed to contain two paths connecting the bottom straightaway back to the top horizontal straight:
- One path appears optimistically faster/shorter from early line-of-sight inspection, yet hides extra distance/switchbacks around blind hairpins.
- The other path forms a cleaner connector that becomes strategically relevant once **Stage 9 (Dual D\* Lite)** enables lap-2 exploration and **Stage 12 (Reverse Mode)** allows backing up / turning around to abandon a less promising branch mid-exploration.

To support this cleanly without introducing third-party geometry dependencies (only `numpy` and `matplotlib` are installed), Stage 8 generalizes track wall representation from a single `(left, right)` ribbon to a **multi-spline definition compiled into unified wall polylines and linear wall segments**.

### Phasing Note
- **Phase 1 — `simple_forked_track` *(Done, renamed from `deceptive_fork`)*:** Uniform-width (12.0 m), evenly spaced, smooth-arc baseline.
- **Phase 2 — `forked_track` *(Active)*:** Smooth $C^2$ cubic B-spline variant with varied road width, non-horizontal/non-vertical paths (except the bottom starting straight), circular obstacles, and ≥ 1.0 m visible island walls.

---

## Track Geometry — Phase 1: `simple_forked_track` (Two Unioned Spline Branches)

### Uniform Path Width, Spacing & Radii
- **Path width:** Entire track uses **12.0 m wide paths** (`hw_left = 6.0 m`, `hw_right = 6.0 m` on both branches).
- **Horizontal leg spacing:** All 4 horizontal straights are **evenly distributed** in `y` at `y = 0, 24, 48, 72 m` (centerline spacing `Δy = 24.0 m`, leaving a uniform **12.0 m edge-to-edge island gap** between adjacent horizontal straights).
- **Corner & hairpin radius:** All 180° hairpins and 90° turns use a uniform centerline radius `R = 12.0 m` (inner wall radius `6.0 m`, outer wall radius `18.0 m`).

### Branch 1 — Primary Loop / Reference Spline (Long Path, 3-Hairpin Switchback Circuit)
**Reference Spline Designation:** Branch 1 (the **long path**, *not* the shortcut) is the primary reference spline (`track["center"]`, `track_length`, `periodic = True`).

Total loop length ≈ **582.8 m** (fork-to-merge distance along Branch 1 ≈ **281.1 m**):
1. **Bottom Straightaway (East, `y = 0`):** From SW corner `(12, 0)` East to the fork / East hairpin entry `(120, 0)` (108.0 m). Start pose placed ~1/3 down the bottom straightaway heading East (`x ≈ 48, y = 0`).
2. **East Hairpin (180° left turn, `y = 0 → 24`):** Centered at `(120, 12)`, `R = 12.0 m` (outer East wall at `x = 138`).
3. **Lower-Infield Straightaway (West, `y = 24`):** From `x = 120` West to `x = 36` (84.0 m).
4. **West-Infield Hairpin (180° right turn, `y = 24 → 48`):** Centered at `(36, 36)`, `R = 12.0 m` (outer West wall at `x = 18`, preserving the same **12.0 m** island gap to the West straight's East wall at `x = 6`).
5. **Upper-Infield Straightaway (East, `y = 48`):** From `x = 36` East to `x = 120` (84.0 m).
6. **Upper-Infield East Hairpin (180° left turn, `y = 48 → 72`):** Centered at `(120, 60)`, `R = 12.0 m` (outer East wall at `x = 138`).
7. **Top Straightaway (West, `y = 72`):** From `x = 120` West to NW corner `(12, 72)` (108.0 m).
8. **NW Corner, West Straight, and SW Corner:** NW 90° left turn (`R = 12.0 m`) onto `x = 0`, West straight heading South from `y = 60 → 12` (48.0 m), and SW 90° left turn (`R = 12.0 m`) closing smoothly back to `(12, 0)`.

### Branch 2 — Vertical Shortcut Connector (Non-Reference Branch)
Branch 2 is pushed East of both East hairpins so it avoids any 4-way crossing with Leg 2 (`y = 24`) and preserves the exact same **12.0 m edge-to-edge island gap** between the East hairpins' outer walls (`x = 138`) and the shortcut's West wall (`x = 150`).

Fork-to-merge distance along Branch 2 ≈ **133.7 m** (full shortcut lap ≈ **435.4 m**):
1. **Bottom Fork (`(120, 0)`):** Continues tangentially straight East along `y = 0` from `x = 120` to `x = 144` (24.0 m).
2. **SE 90° Left Turn:** Centered at `(144, 12)`, `R = 12.0 m`, turning North onto `(156, 12)`.
3. **Vertical Straight (North, `x = 156`):** From `y = 12` to `y = 60` (48.0 m; West wall at `x = 150`, East wall at `x = 162`, preserving the exact **12.0 m** island gap to both East hairpins' outer walls at `x = 138`).
4. **NE 90° Left Turn:** Centered at `(144, 60)`, `R = 12.0 m`, turning West onto `(144, 72)`.
5. **Top Merge (`(120, 72)`):** Runs West along `y = 72` from `x = 144` to merge tangentially into Branch 1's top straightaway at `(120, 72)` (24.0 m).

*Junction & bounds summary:* Two clean Y-junction island tips occur at `(136.97, 6.0)` and `(136.97, 66.0)` with zero 4-way intersections. Overall wall bounding box is `x ∈ [-6, 162]`, `y ∈ [-6, 78]` (closely matching `wide_circuit`'s footprint).

---

## Track Geometry — Phase 2: `forked_track`

A visually varied version of `simple_forked_track` preserving the same two-branch deceptive-fork topology:
- **Bottom starting straight (strictly horizontal):** Authored with collinear, equally spaced cubic B-spline control points along `y = 0.0` heading East, with the start pose placed ~1/3 down the straightaway.
- **All other paths non-horizontal / non-vertical:** Branch 1 (primary reference spline, periodic, long 3-hairpin switchback loop) and Branch 2 (non-reference East shortcut connector, open) are evaluated from $C^2$ uniform cubic B-splines whose remaining legs wave/tilt smoothly across the infield, top return, West return, and East shortcut so no path except the bottom starting straight is strictly horizontal or vertical.
- **Smooth width variation:** Nominal `12.0 m` road width modulated smoothly (both symmetric and asymmetric shifts) with half-widths clamped to `[4.8, 7.2] m` (total road width ~`9.6–14.4 m`), keeping fork/merge overlaps clean.
- **Interior circular obstacles (`add_obstacles = True`):** Off-center circular obstacles (`r ≈ 1.6–1.9 m`) placed in wide sections directly from spline-normal offsets so every obstacle stays cleanly inside the road, well clear of the start pose, and leaves generous passable width on the opposite side.
- **Visible island walls:** Minimum wall/island thickness ≥ `1.0 m` everywhere (targeting ≥ `3.0 m` between adjacent ribbons away from the two Y-junction tips).

---

## Visualization Update (Map Legend Placement)

Move the map legend vertically **above** the topmost rendered cells of the map axes so it never obscures occupancy grid cells, track walls, or trajectories:
- **Single-car dashboard (`animate_results`):** `loc="lower center"`, `bbox_to_anchor=(0.5, 1.02)`, compact multi-column layout (`ncol=4`, `fontsize=6.8`).
- **Multi-car Overlay dashboard (`animate_comparison`):** `loc="lower center"`, `bbox_to_anchor=(0.5, 1.01)`, `ncol=min(n_cars + 1, 4)`, `fontsize=7.2`.
- Verify HUD/legend/map vertical spacing via offscreen renders so nothing overlaps or clips.

---

## Multi-Spline Representation & Wall Union Architecture (`world.py`)

Keep track definitions authoring-friendly as **sets of splines**, then compile them into unified wall geometry:

1. **Authoring Representation (Branch Specs):**
   - Each branch is defined by `(waypoints, hw_left, hw_right, periodic)` (matching the existing `world.py` ribbon format).
   - **Branch 1 (the long path, not the shortcut)** remains the primary reference spline (`track["center"]`, `track_length`, `periodic = True`) so the existing Stage 7 zero-rebuild MPCC stack can drive and map the track immediately before Stage 9 Dual D\* Lite exists.
   - Store all branch splines (including Branch 2, the shortcut) in `track["branches"]` (optional list of dicts) so visualization can optionally draw secondary centerlines and Stage 9 can query/benchmark against them.

2. **Compiling Spline Ribbons → Unified Wall Polylines / Segments:**
   - Convert each spline branch into its closed left/right ribbon boundary (polygon).
   - Compute the **2D union** of the branch ribbons to produce a general list of wall polylines `track["wall_polylines"]` (outer perimeter loop + interior island loops) and flatten them into linear segments `(wall_P, wall_Q)`:
     - **Primary approach (exact 2D ribbon-boundary trimming):** Compute segment-segment intersections across ribbon boundaries, discard segments/sub-segments falling strictly inside another branch's ribbon interior (using vectorized signed-distance / point-in-polygon checks), and chain remaining exterior segments into closed polylines.
     - **Fallback option (`contourpy` SDF union):** Evaluate each branch's signed distance field on a fine grid, take `min(sdf_1, sdf_2)`, and extract the zero-level contour loops using `matplotlib`'s bundled `contourpy` (cleanly handles arbitrary overlaps and rounded fillets with zero extra dependencies).

---

## Downstream Integration Points

| File | Planned Update |
|---|---|
| `world.py` | Rename `generate_deceptive_fork()` → `generate_simple_forked_track()` and add `generate_forked_track()` (both returning Branch 1 as primary spline + `branches` + compiled `wall_polylines`). Update `build_track()` for `simple_forked_track` and `forked_track`. Keep `track_wall_points()`, `build_wall_segments(track)`, and `OccupancyGrid.from_track()` supporting `wall_polylines` with `left`/`right` fallback. |
| `sim.py` | No multi-branch collision hacks needed: `LidarSensor` and `compute_min_clearance()` already operate directly on `(wall_P, wall_Q)` from `build_wall_segments(track)`. Verify start pose placement on the bottom straightaway and initial footprint clearing. |
| `save_load.py` | Serialize/deserialize optional `wall_polylines` and secondary `branch_centers` in `.npz` checkpoints with backward compatibility for Stage 7 checkpoints. |
| `viz_components.py` | `MapContextArtists` renders every polyline in `wall_polylines` when `show_track_outline = True` (falling back to `left`/`right` when absent), and secondary branch centerlines when `show_track_spline = True`. |
| `visualize.py` | Compute map `xlim`/`ylim` across all `wall_polylines` (falling back to `left`/`right`). Move map legend vertically above the topmost rendered cells in both `animate_results()` and `animate_comparison()`. Update `--track` CLI help string for `forked_track` and `simple_forked_track`, and `--obstacles` help for `wide_circuit` / `forked_track`. |
| `config.py` | Document `"forked_track"` and `"simple_forked_track"` in `WorldConfig.track_type` comment (keep `"wide_circuit"` as default). |

---

## Verification Plan

1. **Geometric Sanity Checks (scripted, no MPCC solve required):**
   - Confirm `simple_forked_track` retains all Phase 1 checks (3 closed loops, 290 segments, uniform 12.0 m width/gaps, `(120, 0)` fork and `(120, 72)` merge clear, Branch 1 ≈ `582.8 m`, Branch 2 ≈ `133.7 m` / `435.4 m` lap).
   - Confirm `forked_track` compiles into 3 closed, finite `wall_polylines` (outer perimeter + 2 interior islands), with zero stray walls blocking the fork or merge junctions.
   - Verify `forked_track` bottom starting straight (`x ∈ [32, 96]`) stays strictly horizontal (`max(|y|) < 1e-6`) while every other path exhibits non-trivial transverse variation (not strictly horizontal or vertical).
   - Verify `forked_track` smooth width variation, visible island wall thickness (≥ `1.0 m` everywhere away from the Y-junction tips), circular obstacle placement/clearance, 3-circle centerline clearance, and Branch 1 > Branch 2 length.
2. **Visual Inspection:**
   - Render `forked_track` geometry + obstacles + centerlines + initial LiDAR scan to inspect curvature, width variation, obstacle placement, and visible island walls.
   - Render single-car (`animate_results`) and multi-car Overlay (`animate_comparison`) dashboard frames offscreen to verify the map legend sits cleanly vertically above the topmost rendered cells with zero overlap on the map or HUD.
3. **Live Simulation Check:**
   - Run a short headless simulation on `forked_track` (with `add_obstacles = True`) confirming `0` collisions and clean solver convergence.

---

## Phase 2 Status (Verified)

Completed alongside the track rename (`deceptive_fork` → `simple_forked_track`) and map legend repositioning. Final implemented/measured code decisions:
- **Track generators (`world.py`):** `generate_simple_forked_track()` (renamed from `generate_deceptive_fork()`) and `generate_forked_track()`. Both return 3 closed, finite `wall_polylines` (outer perimeter + 2 interior islands).
- **`simple_forked_track`:** 290 wall segments; uniform `12.0 m` width and gaps; Branch 1 = `582.79 m`, Branch 2 = `133.70 m` (`435.40 m` implied full shortcut lap).
- **`forked_track`:** 535 wall segments; bounding box `x ∈ [-8.67, 172.85]`, `y ∈ [-6.68, 86.80]`.
  - **Bottom starting straight:** collinear cubic B-spline control points along `y = 0.0` (`max |y| = 0.000e+00 m` across `x ∈ [35, 95]`), start at `(64.00, 0.00)`, `psi = 0.000 deg`.
  - **Non-horizontal / non-vertical remaining legs:** lower-infield `y_ptp = 3.35 m`, upper-infield `y_ptp = 3.62 m`, top `y_ptp = 2.26 m`, West return `x_ptp = 3.03 m`, East shortcut `x_ptp = 3.21 m`.
  - **Branch lengths:** Branch 1 (primary reference spline) = `586.20 m` (fork-to-merge `305.69 m`); Branch 2 (East shortcut) = `167.76 m` (`448.27 m` implied full shortcut lap).
  - **Exact junction matching:** Branch 2 evaluates on `u2 ∈ [0, M2 - 3]` with `±12 m` tangent control arms at `p_fork` and `p_merge` and blends its `hw_left`/`hw_right` linearly between Branch 1's exact junction half-widths to eliminate outer-wall notches.
  - **Smooth width variation:** Branch 1 `hw_left ∈ [4.90, 7.10] m`, `hw_right ∈ [5.01, 6.93] m` (total width `10.79–13.71 m`); Branch 2 `hw_left ∈ [5.34, 6.70] m`, `hw_right ∈ [4.97, 6.15] m` (total width `11.05–11.75 m`).
  - **Island wall thickness:** Minimum thickness (skip 8 m along perimeter) = `5.88 m` (Island A) and `4.81 m` (Island B); minimum gap between the two islands = `10.79 m` (skip 2 m near Y-junction tips = `1.99 m` / `1.45 m`, exceeding the `1.0 m` requirement everywhere).
  - **Circular obstacles (`add_obstacles = True`):** 5 off-center obstacles (`r = 1.70–1.90 m`) placed along Branch 1 and Branch 2 via spline-normal offsets (`edge-to-nearest-wall = 0.89–1.21 m`; start-pose 3-circle clearance = `4.47 m`).
  - **Centerline 3-circle wall clearance:** Branch 1 = `3.725 m`, Branch 2 = `3.932 m`.
- **Map legend placement (`visualize.py`):**
  - Single-car `animate_results()`: `loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.8, ncol=4, framealpha=0.90, columnspacing=0.9, handletextpad=0.45`.
  - Comparison Overlay `animate_comparison()`: `loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2, ncol=min(n_cars + 1, 4), framealpha=0.90`.
  - Visually verified offscreen on both dashboards with zero overlap against the map cells or HUD.

