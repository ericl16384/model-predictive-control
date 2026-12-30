# Stage 8 Plan — Deceptive Forked Track (`world.py`)

## Goal & Design Intent

Introduce a new selectable `track_type = "deceptive_fork"` while keeping `"wide_circuit"` intact for Stage 7 regression comparisons.

The track is designed to contain two paths connecting the bottom straightaway back to the top horizontal straight:
- One path appears optimistically faster/shorter from early line-of-sight inspection, yet hides extra distance/switchbacks around blind hairpins.
- The other path forms a cleaner connector that becomes strategically relevant once **Stage 9 (Dual D\* Lite)** enables lap-2 exploration and **Stage 12 (Reverse Mode)** allows backing up / turning around to abandon a less promising branch mid-exploration.

To support this cleanly without introducing third-party geometry dependencies (only `numpy` and `matplotlib` are installed), Stage 8 generalizes track wall representation from a single `(left, right)` ribbon to a **multi-spline definition compiled into unified wall polylines and linear wall segments**.

---

## Track Geometry (Two Unioned Spline Branches)

### Branch 1 — Primary Loop (3-Hairpin Switchback Circuit)
1. **SW Corner & Bottom Straightaway:** Keep the `wide_circuit` SW corner near `(0, 0)` and the long bottom straightaway heading East along `y = 0` toward the East end (~`x = 144`).
2. **East Hairpin:** Keep the 180° hairpin on the right side turning from East (`y = 0`) back West.
3. **Mirrored West-Infield Hairpin (~`(30, 30)`):** Head West into a mirrored 180° hairpin near `(30, 30)` turning back East along an infield straightaway.
4. **Infield East Hairpin (~`(100, 60)`):** Head East into another 180° hairpin near `(100, 60)` turning back West onto the top horizontal straight.
5. **Top & West Return:** Follow the top horizontal straight West back to `x = 0`, then South back to the SW corner near `(0, 0)`.

*(Implementation check: verify corridor half-widths and vertical `y`-spacing between all parallel horizontal legs so adjacent ribbons leave clean island walls with zero unintended overlap. For example, at `hw = 6.0–7.5 m`, parallel centerline spacing should exceed `2 * hw + min_island_thickness`.)*

### Branch 2 — Vertical Shortcut Connector
1. **Fork near `(130, 0)`:** Branch off the bottom straightaway around `x = 130, y = 0` heading vertically North (`+y`), staying East of the `(100, 60)` hairpin.
2. **90° Left Turn & Merge:** Turn 90° left (heading West) at the top elevation to merge cleanly into the top horizontal straight of Branch 1.

*(Note: Branch 2 intersects Branch 1 at both the bottom fork and the top merge. Because Branch 2 also passes near the East hairpin near `(144, 0..24)`, junction placement/radius will be checked so the East hairpin wall and the vertical shortcut maintain a clean physical island or intended merge geometry.)*

---

## Multi-Spline Representation & Wall Union Architecture (`world.py`)

Keep track definitions authoring-friendly as **sets of splines**, then compile them into unified wall geometry:

1. **Authoring Representation (Branch Specs):**
   - Each branch is defined by `(waypoints, hw_left, hw_right, periodic)` (matching the existing `world.py` ribbon format).
   - **Branch 1** remains the primary reference spline (`track["center"]`, `track_length`, `periodic = True`) so the existing Stage 7 zero-rebuild MPCC stack can drive and map the track immediately before Stage 9 Dual D\* Lite exists.
   - Store all branch splines in `track["branches"]` (optional list of dicts) so visualization can optionally draw secondary centerlines and Stage 9 can query/benchmark against them.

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
   - Verify no stray interior wall segments block either junction (raycast across both the `(130, 0)` fork opening and the top horizontal merge).
   - Verify 3-circle vehicle footprint clearance along both Branch 1 and Branch 2 centerlines and confirm the two branches differ meaningfully in total arc length.
   - Verify adjacent switchback legs retain positive island wall thickness (no self-intersecting/pinched ribbons).
2. **Visual Inspection:**
   - Render `deceptive_fork` with `--track deceptive_fork --show-track-outline --show-track-spline` to visually inspect all 3 hairpins, the `(130, 0)` vertical fork, the top 90° merge, island walls, and LiDAR rays seeing into both openings.
3. **Live Simulation Check:**
   - Run Stage 8 live simulation on `deceptive_fork` (with `"wide_circuit"` still passing unchanged) confirming the car traverses Branch 1 cleanly, maps both fork openings via LiDAR wedge rasterization, and logs clean event diagnostics.

---

## Open Questions to Confirm Before Coding

1. **Leg spacing & corridor width:** Because fitting 3 stacked horizontal legs between `y = 0` and `y ≈ 74` is tight if `hw = 7.5 m` (15 m road width) is used everywhere, should the switchback legs use a narrower corridor (e.g., 10–12 m width, `hw = 5.0–6.0 m`), or expand the top horizontal straight higher (e.g., `y ≈ 85–90`) to preserve full 15 m width?
2. **East hairpin vs. `(130, 0)` fork interaction:** Since the `wide_circuit` East hairpin spans `x ≈ 144 ± 12` (so its inner edge is around `x ≈ 137` at `hw = 7.5 m`), does `(130, 0)` heading straight North stay cleanly clear of the East hairpin (leaving a narrow island between them), or do you want the East hairpin pushed slightly farther East (e.g., `x = 155–160`) to give comfortable room around the fork?
3. **Top-straight elevation & Branch 2 merge:** Should the `(100, 60)` hairpin return West *onto* the top straight at `y = 74` (around `y = 60`→`74`), or sit one tier lower so the top straight cleanly receives both the hairpin return and the Branch 2 90° merge?

