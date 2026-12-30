# Stage 8 Plan — Deceptive Forked Track (`world.py`)

## Goal & Design Intent

Introduce a new selectable `track_type = "deceptive_fork"` while keeping `"wide_circuit"` intact for Stage 7 regression comparisons.

The track is designed to contain two paths connecting the bottom straightaway back to the top horizontal straight:
- One path appears optimistically faster/shorter from early line-of-sight inspection, yet hides extra distance/switchbacks around blind hairpins.
- The other path forms a cleaner connector that becomes strategically relevant once **Stage 9 (Dual D\* Lite)** enables lap-2 exploration and **Stage 12 (Reverse Mode)** allows backing up / turning around to abandon a less promising branch mid-exploration.

To support this cleanly without introducing third-party geometry dependencies (only `numpy` and `matplotlib` are installed), Stage 8 generalizes track wall representation from a single `(left, right)` ribbon to a **multi-spline definition compiled into unified wall polylines and linear wall segments**.

### Phasing Note (Simple Smooth Default First)
- **Phase 1 — Simple Smooth Default:** Implement and visualize the uniform-width (12.0 m), evenly spaced, smooth-arc layout defined below first.
- **Phase 2 — Curvy / Less-Uniform Refinement *(Deferred)*:** Only **after** the simple smooth default map is completed and visually verified, update the splines to make the track a little more curvy and less uniform. Do not apply curvy or non-uniform edits until Phase 1 is ready.

---

## Track Geometry (Two Unioned Spline Branches)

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
| `world.py` | Add `generate_deceptive_fork()` returning Branch 1 as primary spline + `branches` + compiled `wall_polylines`. Update `build_track()` for `track_type = "deceptive_fork"`. Update `build_wall_segments(track)` to consume `wall_polylines` when present (preserving `left`/`right` fallback for existing single-ribbon tracks). Update `OccupancyGrid.from_track()` to compute bounding boxes over all `wall_polylines`. |
| `sim.py` | No multi-branch collision hacks needed: `LidarSensor` and `compute_min_clearance()` already operate directly on `(wall_P, wall_Q)` from `build_wall_segments(track)`. Verify start pose placement on the bottom straightaway and initial footprint clearing. |
| `save_load.py` | Serialize/deserialize optional `wall_polylines` (and secondary branch centerlines if needed) in `.npz` checkpoints with backward compatibility for Stage 7 checkpoints. |
| `viz_components.py` | Update `MapContextArtists` to render every polyline in `wall_polylines` when `show_track_outline = True` (falling back to `left`/`right` when absent), and optionally render secondary branch centerlines when `show_track_spline = True`. |
| `visualize.py` | Compute map `xlim`/`ylim` across all `wall_polylines` (falling back to `left`/`right`). Update `--track` CLI help string to include `deceptive_fork`. |
| `config.py` | Document `"deceptive_fork"` in `WorldConfig.track_type` comment (keep `"wide_circuit"` or switch default only after verification). |

---

## Verification Plan

1. **Geometric Sanity Checks (scripted, no MPCC solve required):**
   - Confirm all compiled `wall_polylines` form properly closed loops with finite coordinates.
   - Verify no stray interior wall segments block either junction (raycast across both the `(120, 0)` fork opening and the `(120, 72)` top merge).
   - Verify uniform `12.0 m` path width (`hw_left = hw_right = 6.0 m`) everywhere on both branches.
   - Verify uniform `12.0 m` edge-to-edge island gaps between all horizontal straights (`y = 0, 24, 48, 72`), between the West straight (`x = 6`) and West-infield hairpin (`x = 18`), and between both East hairpins (`x = 138`) and the vertical shortcut (`x = 150`), with zero self-intersecting or pinched ribbons.
   - Verify 3-circle vehicle footprint clearance along both Branch 1 and Branch 2 centerlines.
   - Verify the primary reference spline (`track["center"]`, `track_length`) follows **Branch 1 (long path, ≈ `582.8 m`)** rather than Branch 2 (shortcut lap, ≈ `435.4 m`).
2. **Visual Inspection:**
   - Render `deceptive_fork` with `--track deceptive_fork --show-track-outline --show-track-spline` to visually inspect all 3 hairpins, the `(120, 0)` bottom fork, the `(120, 72)` top merge, the Y-junction island tips at `(136.97, 6.0)` and `(136.97, 66.0)`, uniform 12 m island walls, and LiDAR rays seeing into both openings.
3. **Live Simulation Check:**
   - Run Stage 8 live simulation on `deceptive_fork` (with `"wide_circuit"` still passing unchanged) confirming the car traverses Branch 1 cleanly, maps both fork openings via LiDAR wedge rasterization, and logs clean event diagnostics.

---

## Post-Visualization Follow-Up (Phase 2)

Only **after** the simple smooth default `deceptive_fork` map (Phase 1) is implemented and visually verified:
- Update the branch splines to make the track a little more curvy and less uniform.
- Do **not** begin those edits before the uniform smooth default version is ready and reviewed.

