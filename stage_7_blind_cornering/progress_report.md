# Stage 7 Progress & Diagnostic Report

> **Scope:** Orderly summary of all changes since commit `d5b7941f4a14c6ef522f9ddbff572ce1c240a3b0` and a theoretical root-cause analysis of why Stage 7 slows down, shrinks its planning horizon, and hugs the inside wall on corners—even with SFCs (`use_sfcs = False`), spline smoothing (`bspline_smooth_iters = 0`), and the cubic wall cushion (`w_wall = 0.0`) disabled.
>
> **Note:** No simulations were run and no source files were modified for this report.

---

## 1. Executive Summary

Even with SFCs, spline smoothing, and the cubic wall cushion turned off, Stage 7 behaves fundamentally differently from Stage 6 because of **four interacting mathematical/geometric mechanisms**:

1. **Primary (All Laps) — Centerline-Curvature `v_cap(theta)` Speed Cap & Optimal-Line Inversion:**
   `compute_kamm_vcap()` caps speed across every knot $k = 1 \dots N$ using the *unsmoothed centerline* curvature $\kappa_{\text{center}}$ with a $0.7\times$ friction derating ($a_{\text{fric,safe}} = 0.7 \mu g \approx 5.49\text{ m/s}^2$). On `wide_circuit`, this hard-caps corner speed at **$8.12\text{ m/s}$** (East hairpin, $R = 12\text{ m}$) and **$8.77\text{ m/s}$** (90° turns, $R = 14\text{ m}$), compared to Stage 6's friction-limited racing-line speeds of **$11.5\text{–}15\text{ m/s}$**. Because $v_{\text{cap}}(\theta_k)$ is independent of lateral offset, swinging wide gives zero speed gain while hugging the inside wall multiplies centerline progress rate $v_\theta = (R_{\text{center}} / R_{\text{car}}) v_{\text{cap}}$ by **$1.43\times\text{–}1.87\times$**.
2. **Critical Geometric Bug (Lap 1 / Blind Corners) — World-Frame `g_vis · (p_k - p_0)` Sign Inversion:**
   In [`mpc.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/mpc.py#L375-L387) (`apply_vcap_constraint`), `P_g_vis` points perpendicular to the spline at `x_0` (toward the *outside* of the upcoming turn), but it is dotted with raw world displacement `p_k - p_0`. For future knots $k > k_{\text{safe}}$ curving *into* the turn, `p_k - p_0` bends toward the inside (opposite `P_g_vis`), driving `d_theta_vis` negative down to `-vis_shift_max = -15.0 m`. That evaluates `v_cap(theta_k + 15.0 m)`, falsely pulling the unmapped frontier 15 m closer and collapsing speed on every blind corner.
3. **Secondary (All Laps) — Tight Terminal Alignment Box (`e_c_term_max = 2.5 m`, `e_psi_term_max = 25°`):**
   On a 15 m wide track ($\text{hw} = 7.5\text{ m}$, usable $\approx \pm 6.5\text{ m}$), enforcing $|e_{c,N}| \le 2.5\text{ m}$ with exact-penalty slack weight `w_term_align_lin = 30,000` forces the car back into the central 5 m band at knot $N$. Because the speed cap shrinks the 4.0 s horizon to $\sim 34\text{ m}$ (shorter than the $37.7\text{ m}$ hairpin arc), knot $N$ lands inside turns and prevents wide outside–in–outside lines.
4. **Amplifier (All Laps) — Disabled Wall Cushion (`w_wall = 0.0`) & Envelope Derating:**
   With `w_wall = 0.0`, there is zero cost to riding $0.05\text{ m}$ off the inside wall. Simultaneously, `a_brake_safe = 0.7 * 6.0 = 4.2 m/s^2`, the failsafe latency shift `t_delay = 0.4 s`, and the `ds_vcap = 3.0 m` Schoenberg B-spline representation (plus the `- ds_vcap` shift in `s_stop`) further compress corner-entry and braking speeds.

---

## 2. Orderly Account of Changes Since Commit `d5b7941f4a14c6ef522f9ddbff572ce1c240a3b0`

There are **14 commits** between `d5b7941f` and `HEAD` (`2955e6f`), affecting 7 files (`+242 / -151` lines).

### Chronological Summary

| Commit | Files | Summary |
| --- | --- | --- |
| `c30ce78` | `visualize.py` | Fixed literal newline syntax error inside HUD f-string. |
| `2406273` | `sim.py`, `visualize.py` | Fixed missing `.T` transpose on `last_valid_X[:2, -1:]` when building `seed_xy`; restored `\n` escape in HUD string. |
| `2fd5404` | `world.py` | Removed dead/redundant `lat_min`/`lat_max` assignments in `build_local_bspline()`. |
| `1b52bb3` | `README.md` | Added TODO to review SFC expansion order. |
| `7e3b286` | `config.py`, `mpc.py`, `sim.py` | Added `use_sfcs = False` diagnostic toggle; replaced hand-coded `SX` `_sx_bspline3_basis_and_deriv` in `build_bspline2d_fn`/`build_bspline1d_fn` with native CasADi `ca.bspline` (`MX`); added `P_s_start` and Stage 6 `hw_left_fn`/`hw_right_fn` corridor fallback; switched `seed_headings` from previous vehicle heading to B-spline tangent heading. |
| `459aca6` | `config.py` | Disabled spline smoothing (`bspline_smooth_iters: 18 -> 0`); disabled cubic wall cushion (`w_wall: 40.0 -> 0.0`); re-enabled `use_sfcs = True`; replaced `sfc_max_long_fwd = 8.0` with a `@property` using `sfc_long_fwd_margin = 20.0` ($\approx 29.4\text{ m}$ forward reach). |
| `04ec664` | `world.py`, `README.md` | Replaced 3-step lateral-then-longitudinal SFC expansion with iterative alternating expansion (`du_step = 1.0 m`, `dv_step = 0.5 m`) and a `0.5 * res` inward lateral trim. |
| `fe90275` | `AGENTS.md`, `README.md` | Added `AGENTS.md` TODO tracking rule and reorganized `README.md` `## TODO`. |
| `d2c008d` | `README.md` | Added TODO for bright-red `EBRAKE` trail visualization. |
| `cda6676` | `sim.py`, `README.md` | Updated `SHIFTED` (`fail_count == 1`) SFC seeding to shift by 2 ticks and added deceleration-profile `EBRAKE` (`fail_count >= 2`) SFC seeding along the B-spline; added initial-tick SFC seeding TODO. |
| `099b29f` | `config.py`, `README.md` | Set `use_sfcs = False` again; added historical `g_vis` visualization TODO. |
| `47edf93` | `README.md` | Added TODO asking why Stage 7 corners slow and tight even with SFCs disabled. |
| `7d00e65` | `visualize.py` | Added bright-red double-width `ebrake_trail_line` (`zorder=5.5`) and historical green `vis_grad_line` (`zorder=3.6`) drawn across all driven steps underneath the blue path. |
| `2955e6f` | `README.md` | Updated Stage 7 roadmap status and consolidated `## TODO` items. |

### Phase Breakdown

1. **Syntax & Cleanup Fixes (`c30ce78`, `2406273`, `2fd5404`):** Fixed a broken HUD f-string, a `np.vstack` shape mismatch in `seed_xy`, and redundant assignments in `build_local_bspline`.
2. **Solver Refactor & Diagnostic SFC Bypass (`1b52bb3`, `7e3b286`):** Refactored `build_bspline2d_fn` and `build_bspline1d_fn` from hand-coded `SX` basis functions to native CasADi `ca.bspline` (`MX`), and added `use_sfcs = False` to fall back to Stage 6's `hw_left_fn`/`hw_right_fn` corridor constraints while keeping all other Stage 7 components active (`P_ctrl`, `P_vcap`, `P_g_vis`, terminal alignment bounds).
   - *Basis check:* The knot vector `knots = [np.arange(-3, M + 1, dtype=float).tolist()]` in `ca.bspline` matches the support $[i-3, i+1]$ used in [`world.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/world.py#L64-L85)'s `eval_uniform_cubic_bspline_2d()` and `eval_uniform_cubic_bspline_1d()`, so the refactor itself does not introduce a basis mismatch.
3. **SFC Debugging & Feature Toggles (`459aca6`, `04ec664`, `fe90275`, `d2c008d`, `cda6676`, `099b29f`, `47edf93`):** Disabled `bspline_smooth_iters` (`0`) and `w_wall` (`0.0`), greatly expanded `sfc_max_long_fwd` (`8.0 -> ~29.4 m`), switched SFC extraction to alternating growth (`du_step = 1.0`, `dv_step = 0.5`), added `SHIFTED`/`EBRAKE` SFC seeding, and finally disabled `use_sfcs` again once slow/tight cornering persisted without SFCs.
4. **Visualization & Status Updates (`7d00e65`, `2955e6f`):** Added `EBRAKE` and historical `g_vis` map overlays and updated `README.md`.

---

## 3. Theoretical Analysis: Why the Car Stays Slow, Loses Horizon Length, and Hugs the Inside Wall

### 3.1 Why It Cannot Accelerate & Loses Horizon Length (`v_cap` Centerline Bottleneck)

In **Stage 6**, Anti-ICS ([`stage_6_racing_track_improvements/mpc.py`](file:///c:/git/ericl16384_model_predictive_control/stage_6_racing_track_improvements/mpc.py#L316-L319)) was only a single scalar terminal braking bound to the frontier:

$$v_N t_{\text{delay}} + \frac{v_N^2}{2 a_{\text{brake,safe}}} \le \theta_{\text{frontier}} - (\theta_N + \text{front\_reach}) + s_{\text{ics}}$$

Once a corner was mapped, cornering speed was limited **only** by the actual vehicle's Kamm friction circle ($\mu g = 0.80 \times 9.81 = 7.85\text{ m/s}^2$) along the car's *chosen* racing line. On `wide_circuit`:

- **Stage 6 racing line (approx.):** $R_{\text{race}} \approx 17\text{ m}$ in the hairpin and $25\text{–}30\text{ m}$ in the 90° turns $\implies$ corner speeds $v \approx \sqrt{\mu g R_{\text{race}}} \approx 11.5\text{–}15\text{ m/s}$, straight speeds $20\text{–}25\text{ m/s}$.
- **Stage 6 horizon length ($N \Delta t = 4.0\text{ s}$):** $56\text{–}100\text{ m}$ ahead, easily spanning **1–2 turns**.

In **Stage 7**, [`compute_kamm_vcap()`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/world.py#L1142-L1203) enforces a strict upper bound $v_k \le v_{\text{cap}}(\theta_k) + s_{\text{ics}, k}$ at **every knot $k = 1 \dots N$** with exact-penalty slack weight:

$$w_{\text{ics,lin}} = 5.0 \times 20 \times 10.0 \times 30.0 = 30{,}000$$

Because `bspline_smooth_iters = 0`, `compute_kamm_vcap()` computes curvature $\kappa$ on the **unsmoothed geometric centerline** and caps speed with $a_{\text{fric,safe}} = 0.7 \mu g = 5.49\text{ m/s}^2$:

| `wide_circuit` Feature | $R_{\text{center}}$ | Arc Length | Stage 7 $v_{\text{lat}} = \sqrt{a_{\text{fric,safe}} R_{\text{center}}}$ | Stage 6 Approx. $v_{\text{race}}$ |
| --- | --- | --- | --- | --- |
| East 180° hairpin | $12\text{ m}$ | $37.7\text{ m}$ | **$8.12\text{ m/s}$** | $\sim 11.5\text{ m/s}$ |
| 90° turns | $14\text{ m}$ | $22.0\text{ m}$ | **$8.77\text{ m/s}$** | $\sim 14\text{–}15\text{ m/s}$ |

This creates a **self-reinforcing short-horizon trap**:
- At $v \approx 8.5\text{ m/s}$, the fixed $4.0\text{ s}$ MPC horizon covers only **$34\text{ m}$**—literally **shorter than the $37.7\text{ m}$ hairpin itself**.
- The optimizer never sees the exit straight while entering the turn, eliminating the lookahead incentive to carry entry speed or set up a wide exit line.
- **Compounding envelope conservatism:**
  - `a_brake_safe = 0.7 * 6.0 = 4.2 m/s^2` (brakes from $20\text{ m/s}$ to $8.12\text{ m/s}$ over **$39.8\text{ m}$** instead of $27.8\text{ m}$ at physical $6.0\text{ m/s}^2$).
  - Latency shift `t_delay = 0.4 s` pulls the `v_cap` drop backward by an additional $0.4 v$ ($3.2\text{–}8.0\text{ m}$).
  - `v_cap` is represented with `ds_vcap = 141 / 47 = 3.0 m` uniform cubic B-spline spacing and shifts `s_stop` back by `-ds_vcap = -3.0 m` ([`world.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/world.py#L1172-L1174)), smoothing the envelope further downward around corners and frontiers.

---

### 3.2 Why It Hugs the Inside Wall (Optimal-Line Inversion Under a Speed Cap)

In Cartesian MPCC, the objective maximizes centerline progress rate $v_\theta$, not raw vehicle speed $v$. On a circular arc of centerline radius $R_{\text{center}}$, a car traveling at speed $v$ on a concentric radius $R_{\text{car}}$ achieves:

$$v_\theta = \frac{R_{\text{center}}}{R_{\text{car}}} \, v$$

- **Without an external speed cap (Stage 6):** On a straight–turn–straight sequence, swinging wide increases $R_{\text{car}}$ so the car carries higher friction-limited speed $v \propto \sqrt{\mu g R_{\text{car}}}$ and accelerates earlier onto the next straight—winning overall time/progress across the horizon.
- **With Stage 7's centerline-locked $v_{\text{cap}}(\theta_k)$:** Because $v_k$ is hard-capped independently of lateral offset $e_c$, swinging wide gives **zero speed benefit**. Meanwhile, the $0.7\times$ derating leaves $30\%$ unused tire grip:

$$R_{\min,\text{fric}} = \frac{v_{\text{cap}}^2}{\mu g} = \frac{0.7 \mu g R_{\text{center}}}{\mu g} = 0.7 \, R_{\text{center}}$$

  So the car is physically capable of taking a much tighter radius than the centerline at $v_{\text{cap}}$:
  - **Hairpin ($R_{\text{center}} = 12\text{ m}$):** $R_{\min,\text{fric}} = 8.4\text{ m}$ $\implies$ cutting inside boosts $v_\theta$ by **$12 / 8.4 = 1.43\times$** (and theoretically up to $12 / 5.5 = 2.18\times$ near the inner wall at $R \approx 5.5\text{ m}$ if speed drops slightly).
  - **90° turns ($R_{\text{center}} = 14\text{ m}$):** Usable inner radius is $14 - 6.5 = 7.5\text{ m}$ $\implies$ hugging the inner wall boosts $v_\theta$ by up to **$14 / 7.5 = 1.87\times$**.
- **Amplifier:** With `w_wall = 0.0`, there is zero cubic cushion pushing the car off the $0.05\text{ m}$ hard pad, so the optimizer pins the footprint directly against the inner wall.

---

### 3.3 Critical Bug on Blind Corners: `g_vis · (p_k - p_0)` Sign Inversion

In [`mpc.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/mpc.py#L375-L387), active perception computes the frontier shift for knots $k > k_{\text{safe}}$ as:

```python
dp_x = x_k[0] - self.P_x0[0]
dp_y = x_k[1] - self.P_x0[1]
raw_shift = cfg.vis_shift_gamma * (self.P_g_vis[0] * dp_x + self.P_g_vis[1] * dp_y)
d_theta_vis = ca.fmin(ca.fmax(raw_shift, -cfg.vis_shift_max), cfg.vis_shift_max)
theta_eff = theta_k - d_theta_vis
vcap_k = self.bspline1d_fn(self.P_vcap, theta_eff / self.ds_vcap)
```

`P_g_vis = [g_n * nx, g_n * ny]` is estimated in [`estimate_visibility_gradient()`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/world.py#L1206-L1275) strictly along the **lateral normal at `x_0`**. When approaching a blind left turn (e.g., East hairpin heading East):

1. Moving to the **outside** (right/South, $-n$) reveals more road around the apex, so `g_vis` points **South**: $(0, -|g_n|)$.
2. Future knots $\mathbf{p}_k$ that follow the road **around** the left turn curve **North**, so $\Delta p_y = y_k - y_0 \gg 0$ (easily $+15\text{ to }+25\text{ m}$).
3. The raw world-frame dot product is strongly **negative**:
   $$\mathbf{g}_{\text{vis}} \cdot (\mathbf{p}_k - \mathbf{p}_0) = -|g_n| \, \Delta p_y < 0$$
4. With `vis_shift_gamma = 0.5`, `d_theta_vis` hits its negative clamp **`-15.0 m`**.
5. Therefore `theta_eff = theta_k - (-15.0) = theta_k + 15.0 m`, which **pulls the frontier 15 m closer** for all future knots $k > 2$ and triggers aggressive premature braking on every blind corner during Lap 1—even if the car is driving down the centerline or swinging wide!

---

### 3.4 Secondary Factor: Tight Terminal Alignment Box

At knot $k = N$, [`mpc.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/mpc.py#L430-L433) enforces:

$$|e_{c,N}| \le 2.5\text{ m} + s_{\text{term},ec}, \qquad e_{\psi,N} \le (1 - \cos 25^\circ) + s_{\text{term},e\psi}$$

with exact-penalty weight `w_term_align_lin = 30,000`.

- On `wide_circuit` ($\text{hw} = 7.5\text{ m}$, usable lateral width $\approx \pm 6.5\text{ m}$), $|e_{c,N}| \le 2.5\text{ m}$ forces the car back into the central **38%** of the track width at the end of every horizon.
- Because the $v_{\text{cap}}$ ceiling shrinks the horizon to $\sim 34\text{ m}$, knot $N$ frequently lands inside or just past a corner, penalizing wide outside entries and exits (even when moving far from the frontier on Lap 2+).

---

### 3.5 Note on Earlier SFC Pinching (`459aca6` / `04ec664`)

When `use_sfcs = True`, [`config.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/config.py#L154-L164) sets `sfc_long_fwd_margin = 20.0`, producing `sfc_max_long_fwd ≈ 29.4 m` (with `w_wall = 0.0`). In [`world.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/world.py#L1047-L1107), growing oriented rectangles forward at `du_step = 1.0 m` vs. laterally at `dv_step = 0.5 m` causes a rectangle seeded on an $R = 12\text{–}14\text{ m}$ curve to shoot tangentially into the outer wall and **pinch laterally** across the road, cutting off the inner racing line. This explains why SFCs exacerbated instability earlier, though it is *not* the cause of the current slow/tight behavior with `use_sfcs = False`.

---

## 4. Recommended Direction (Conceptual, No Code Changes Yet)

1. **Decouple mapped-track racing speed from blind-corner Anti-ICS:**
   - Either compute `v_cap` curvature from a **minimum-curvature smoothed path** (re-enabling `bspline_smooth_iters` once width constraints are accounted for), and/or
   - Only enforce the conservative curvature/braking envelope against the *unmapped frontier* (raising `a_lat_safe_ratio` or letting Kamm's circle govern well-mapped segments so Lap 2+ is purely time-optimal).
2. **Fix `d_theta_vis` to be spline-local instead of world-frame:**
   - Replace `g_vis · (p_k - p_0)` with the lateral displacement relative to the spline normal (e.g., `g_n * (e_c_k - e_c_0)` or projected onto the local normal at `theta_k`), and verify whether `d_theta_vis` should be clamped to $\ge 0$ so track curvature can never artificially pull the frontier closer.
3. **Scale terminal alignment bounds to track width:**
   - Tie `e_c_term_max` to local corridor half-width (or relax it when far from `theta_frontier`) so the car is not squeezed into $\pm 2.5\text{ m}$ on a 15 m wide circuit.
4. **Restore `w_wall > 0` after fixing `v_cap` and `g_vis`:**
   - Once the optimal line is speed-driven again, re-enabling the cubic wall cushion restores smooth clearance margins without masking the underlying speed cap.

---

## 5. User Verification & Observations

Direct inspection of the existing dashboard confirmed the primary findings:

1. **Lap 2+ corners (`v_cap` ceiling):** Confirmed — `v_cap` actively caps corner speed to about **$8\text{ m/s}$**.
2. **Lap 1 blind corners (`g_vis` visual cue):** When the green `Active vis grad` line appears, it pulls the car away from the blind corner to open sightlines (no obvious pull into the corner was observed visually). The mathematical grounding of world-frame `g_vis · (p_k - p_0)` on curving paths has been recorded as a `README.md` TODO for further investigation.
3. **Lap 2+ bottom straight (130 m):** Peak speed reaches about **$20\text{ m/s}$**, where the car is still accelerating before getting capped by `v_cap(0)`.

---

## 6. Decisions & Cleanup Actions Taken

To close out loose ends before starting the next context session:

### Code Changes Applied
- **Disabled `v_cap` cleanly via config (`use_vcap: bool = False`):**
  - [`config.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/config.py): Added `use_vcap: bool = False` so the upcoming **braking-spline** Anti-ICS replacement can be implemented without hindrance.
  - [`mpc.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/mpc.py): `apply_vcap_constraint()` returns `0` immediately when `not cfg.use_vcap`, and `S_ics` is pinned to `0.0` (avoiding unconstrained free variables in IPOPT).
  - [`sim.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/sim.py): Skips `compute_kamm_vcap()` when `not cfg.use_vcap`, passing a flat `cfg.max_speed` profile and `vcap_0 = cfg.max_speed`.
- **Removed hardcoded terminal contouring bound (`e_c_term_max`):**
  - Removed `e_c_term_max = 2.5` from [`config.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/config.py) and removed `S_term_ec` / its two constraints, cost term, initialization, and log contribution from [`mpc.py`](file:///c:/git/ericl16384_model_predictive_control/stage_7_blind_cornering/mpc.py). Lateral safety at $k = N$ is already enforced by the 3-circle wall/SFC constraints; heading alignment (`e_psi_term_max`) remains intact.

### Documentation & Next-Session Roadmap (`README.md`)
Updated [`README.md`](file:///c:/git/ericl16384_model_predictive_control/README.md) with:
- **Config Hygiene policy:** Keep tunable and geometric constants in `config.py` (or derive them programmatically) rather than hardcoding literals in solver/world code.
- **Stage 7 Feature Reactivation Checklist:** Organized under Stage 7 in the roadmap (`use_vcap`, `use_sfcs`, `bspline_smooth_iters`, `w_wall`, `add_obstacles`).
- **Stage 7 TODOs:**
  - Design and implement the **"braking spline"** Anti-ICS replacement for centerline `v_cap(theta)`.
  - Investigate the mathematical grounding of `g_vis · (p_k - p_0)` on curving blind corners.
  - Ground `sfc_long_fwd_margin` in vehicle kinematics (replacing `20.0 m`) and prioritize lateral expansion over the tight chassis core on curves.
  - Derive `circle_offsets` and `circle_radius` programmatically in `config.py` from chassis dimensions.
  - Decide initial-tick SFC seeding when no prior path exists.
  - Track reactivation of all 5 currently disabled Stage 7 toggles.

