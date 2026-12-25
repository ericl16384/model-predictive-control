# Project Handoff: Learning NMPC for Autonomous Exploration

## High-Level Goal
Build a Model Predictive Controller (MPC) in simulation (later transferring to hardware) for a car exploring unknown mixed open/closed environments using line-of-sight mapping, ICP-SLAM, and EKF/UKF sensor fusion. The vehicle must drive at maximum *safe* speed and never crash or enter an Inevitable Collision State (ICS).

## Key Architectural Decisions
- **Cartesian Space (No Frenet):** Stay in Cartesian `(x, y, psi)` coordinates rather than Frenet frames to avoid curvature singularities and support pathfinders (A*, Hybrid A*, RRT*) in mixed open/closed spaces (and eventual reversing/cusps).
- **Obstacle Avoidance Plan (Later Stages):** Pathfinder generates waypoints; MPC stays convex via Safe Flight Corridors (overlapping convex polygons/circles) + terminal braking constraint for unseen space.
- **Tech Stack:** Python, `CasADi` + `IPOPT` (prototyping -> `acados` later), `numpy`, `matplotlib`.
- **Code Structure:** Two files:
  1. `sim_mpc.py` — Vehicle dynamics, reference path generators, CasADi NMPC solver, and simulation loop.
  2. `visualize.py` — Imports `sim_mpc.py` and animates the 2D track, live MPC horizon rollout, telemetry, power-curve ceiling, and live Kamm's circle (G-G diagram).

## Current Completed State (End of Stage 2)
Working 5-state Cartesian NMPC with RK4 integration (`dt=0.1s`, `horizon=25`, `sim_duration=25.0s`), currently tracking an arc-length-uniform **rectangle** (`generate_rectangle`, `rect_a=40.0m`, `rect_b=10.0m`, counter-clockwise, centered at origin; `generate_figure8` with `fig8_a=12.0m`, `fig8_b=6.0m` is also kept in `sim_mpc.py`).

- **States:** `x = [px, py, psi, v, delta]` (steering angle `delta` promoted to a state).
- **Controls:** `u = [a, delta_dot]` (acceleration + steering rate).
- **Vehicle/Physics Config (`SimConfig`):**
  - `wheelbase=2.5 m`
  - `max_steer=35.0 deg`, `max_steer_rate=500.0 deg/s` *(intentionally set very high right now for easier visual inspection)*
  - `max_accel=4.5 m/s^2`, `max_brake=-6.0 m/s^2`, `power_to_mass=22.0 W/kg`
  - `mu=0.80`, `g=9.81 m/s^2`, `min_speed=0.0 m/s`, `max_speed=15.0 m/s`
- **Current Cost Weights:** `w_pos=15.0`, `w_psi=8.0`, `w_v=2.5`, `w_a=0.05`, `w_delta_dot=2.0`, `w_da=0.3`, `w_slack_lin=500.0`, `w_slack_quad=2000.0`.
- **Constraints Already Implemented:**
  - **Kamm's Circle (with feasibility slack `S >= 0`):** `a^2 + a_lat^2 <= (mu * g)^2 + S`, where `a_lat = (v^2 * tan(delta)) / L`.
  - **Smooth Motor Power Curve:** `a * (v + 0.1) <= P_max / m`.
  - **Heading Wrapping:** `1 - cos(psi - psi_ref)` in cost.
  - **Warm-starting** with shifted previous `X`, `U` solutions and IPOPT debug fallback.
- **Known Limitation to Fix Next:** Stage 2 uses a constant `ref_speed` (`9.5 m/s`) and time-spaced waypoints, which fights natural acceleration on straights and braking into corners.

## Updated Roadmap
1. **Core NMPC** *(Done)*: Kinematic bicycle tracking a fixed path in CasADi/IPOPT.
2. **Physics & Limits** *(Done)*: Promoted `delta` to state, added steering rate limits, Kamm's circle (with slack), and motor power curve.
3. **Cartesian MPCC** *(NEXT — START HERE)*: Remove `ref_speed`; maximize progress `theta` along a continuous spline path using contouring/lag error.
4. **Blind Exploration**: 2D occupancy grid, A* pathfinder, limited-FOV LiDAR raycasting (unseen space = obstacle), and anti-ICS terminal braking constraint (`v_N^2 / (2 * a_brake_max) <= d_visible`).
5. **Sim-to-Real Prep**: F1TENTH Gym, sensor noise + EKF/UKF, actuation latency, port solver to `acados`.

## Immediate Task for This Chat (Stage 3: Cartesian MPCC)
Refactor `sim_mpc.py` (and update `visualize.py` as needed) from time-indexed tracking to **Cartesian MPCC**, using the **40 m × 10 m rectangle** (`generate_rectangle`) as the active test track:
- Represent the reference path as a CasADi-differentiable periodic spline/interpolant `(x_ref(theta), y_ref(theta))` parameterized by arc length `theta`, deriving tangent heading `phi(theta) = atan2(dy_dtheta, dx_dtheta)` smoothly from the spline derivatives. *(Note: the rectangle has sharp 90° corners, so ensure the spline/interpolant is smooth enough for IPOPT's derivatives—which is also good prep for sharp A\* paths in Stage 4.)*
- Add virtual progress state `theta` (`theta_{k+1} = theta_k + v_theta * dt`) and virtual control `v_theta` (`0 <= v_theta <= max_speed`).
- Replace `(ex, ey)` and `ref_speed` with:
  - **Contouring error:** `e_c = sin(phi) * (x - x_ref) - cos(phi) * (y - y_ref)`
  - **Lag error:** `e_l = -cos(phi) * (x - x_ref) - sin(phi) * (y - y_ref)`
  - **Progress reward:** `-w_prog * v_theta`
- Keep all Stage 2 physics and `SimConfig` values (including `max_steer_rate=500.0 deg/s`, `rect_a=40.0`, `rect_b=10.0`, Kamm's circle with slack, and motor power curve) intact.