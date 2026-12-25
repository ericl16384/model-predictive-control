# Project Handoff: Learning NMPC for Autonomous Exploration

## High-Level Goal
Build a Model Predictive Controller (MPC) in simulation (later transferring to hardware) for a car exploring unknown mixed open/closed environments using line-of-sight mapping, ICP-SLAM, and EKF/UKF sensor fusion. The vehicle must drive at maximum *safe* speed and never crash or enter an Inevitable Collision State (ICS).

## Key Architectural Decisions
- **Cartesian MPCC (No Frenet):** Stay in Cartesian `(x, y, psi)` coordinates rather than Frenet frames to avoid curvature singularities and support pathfinders (A*, Hybrid A*, RRT*) in mixed open/closed spaces (and eventual reversing/cusps).
- **Plant vs. Solver Separation:** Keep the simulated plant strictly 5-state `[px, py, psi, v, delta]` for hardware parity; keep virtual progress `(theta, v_theta)` solver-only.
- **3-Layer Safety Architecture:**
  1. **Hard Geometry & 2-Circle Footprint:** Enforce strict obstacle/corridor clearance. Currently single-point rear-axle offset (`effective_corridor_half_width = 1.55 m`); upgrade to **2-circle collision detection** (rear axle + front axle circles) in Stage 4/5 so the front bumper cannot clip apexes or tight corners when yawed.
  2. **Speed-Dependent Soft Wall Cushion:** Normalized cubic penalty inside a dynamic lateral buffer `d_margin(v) = d_0 + tau_lat * v` (replaces heavy centerline tracking so centering in narrow spaces is emergent).
  3. **Longitudinal Safety Envelope (Anti-ICS, Stage 4):** Terminal braking constraint `v_N^2 / (2 * a_brake_max) <= d_visible` (with unseen space treated as occupied) so the car never outdrives its line of sight.
- **Obstacle Avoidance Plan (Stage 4):** A* generates a path through known free space -> smooth cubic B-spline provides the MPCC progress rail -> overlapping convex Safe Flight Corridors (linear half-spaces `Ax <= b`) replace the symmetric corridor, with 2-circle clearance and speed-dependent cushions applied per corridor face.
- **Tech Stack:** Python, `CasADi` + `IPOPT` (prototyping -> `acados` in Stage 5), `numpy`, `matplotlib`.
- **Code Structure:**
  1. `sim_mpc.py` — Vehicle dynamics (RK4), path generators (`generate_rectangle`, `generate_figure8`), `ReferenceSpline` (periodic CasADi cubic B-spline + local projection), `KinematicMPCC` solver, and simulation loop.
  2. `visualize.py` — Imports `sim_mpc.py`; animates 2D track + real corridor walls + live horizon + spline projection, telemetry (`v` vs `v_theta`, `delta`, `a_long` + power ceiling), and live Kamm's circle (G-G diagram).

## Current Completed State (End of Stage 3)
Working **Cartesian MPCC** with RK4 integration (`dt=0.1 s`, `horizon=25`, `sim_duration=25.0 s`) running on a counter-clockwise rounded 40 m × 10 m rectangle (`rect_corner_radius=4.0 m`, perimeter `93.13 m`).

- **Plant State (5D):** `x = [px, py, psi, v, delta]` | **Plant Controls (2D):** `u = [a, delta_dot]`
- **Solver Virtual Vars:** `theta` (`theta_{k+1} = theta_k + v_theta * dt`), `v_theta` (`0 <= v_theta <= max_speed`), friction slack `S >= 0`.
- **Spline & Wrap-Around:** `ReferenceSpline` builds a CasADi cubic `bspline` tiled across `[-10 m, L + horizon_reach + 20 m]` with exact symbolic derivatives (`dx_fn`, `dy_fn`) and unit-tangent heading error `1 - (cos(psi)*cos(phi) + sin(psi)*sin(phi))` (no `atan2` branch cuts). `theta_0` is initialized via closed-loop local projection each step and wrapped modulo `L`; warm-starts align across the lap seam.
- **Vehicle & Corridor Config (`SimConfig`):**
  - `wheelbase=2.5 m`, `car_half_width=0.8 m` (polygon `3.2 m × 1.6 m`), `wall_hard_pad=0.15 m`
  - `corridor_half_width=2.5 m` -> `effective_corridor_half_width=1.55 m`
  - `max_steer=35.0 deg`, `max_steer_rate=500.0 deg/s` *(kept high for visual inspection)*
  - `max_accel=4.5 m/s^2`, `max_brake=-6.0 m/s^2`, `power_to_mass=22.0 W/kg`
  - `mu=0.80`, `g=9.81 m/s^2`, `min_speed=0.0 m/s`, `max_speed=15.0 m/s`
  - **Placeholder Cushion Params (TODO — calibrate with sim noise/latency):** `wall_margin_base=0.15 m`, `wall_margin_tau=0.08 s`.
- **MPCC Cost Weights:** `w_c=0.05`, `w_l=50.0`, `w_prog=10.0`, `w_wall=40.0`, `w_psi=0.0`, `w_a=0.05`, `w_delta_dot=2.0`, `w_da=0.3`, `w_dv_theta=0.01`, `w_slack_lin=500.0`, `w_slack_quad=2000.0`.
- **Active Constraints:**
  - Strict effective corridor: `-1.55 <= e_c <= 1.55` for `k = 1..N`.
  - Speed-dependent normalized cubic wall cushion: `w_wall * (pen_left^3 + pen_right^3)` where `pen = max(0, ±e_c - (w_eff - d_margin(v))) / d_margin(v)`.
  - Kamm's circle (with slack `S >= 0`): `a^2 + a_lat^2 <= (mu * g)^2 + S`.
  - Smooth motor power curve: `a * (v + 0.1) <= P_max / m`.
  - Warm-starting with shifted previous `(X, U, Theta, V_theta)` and `opti.debug.value` fallback.

## Updated Roadmap
1. **Core NMPC** *(Done)*: Kinematic bicycle tracking a fixed path in CasADi/IPOPT.
2. **Physics & Limits** *(Done)*: Promoted `delta` to state; added steering rate limits, Kamm's circle (with slack), and motor power curve.
3. **Cartesian MPCC** *(Done)*: Removed fixed `ref_speed`; added periodic CasADi cubic B-spline, virtual progress `(theta, v_theta)`, contouring/lag error, strict footprint-offset corridor, and speed-dependent normalized cubic wall cushion.
4. **Blind Exploration** *(NEXT — START HERE)*: 2D occupancy grid, limited-FOV LiDAR raycasting (unseen space = obstacle), A* pathfinder -> smooth spline, Safe Flight Corridors with **2-circle collision detection** (rear + front axle) and per-face speed-dependent cushions, plus the **Longitudinal Safety Envelope** (anti-ICS terminal braking constraint `v_N^2 / (2 * a_brake_max) <= d_visible`).
5. **Sim-to-Real Prep**: F1TENTH Gym, sensor noise + EKF/UKF, actuation latency (calibrate `wall_margin_base` and `wall_margin_tau`), port solver to `acados`.