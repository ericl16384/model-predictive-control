# Learning MPC in simulation to be applied later to hardware

## Challenge statement

High level challenge: Model predictive control (MPC) of a kinematic bicycle model will allow a car explore an unknown system of roads using line-of-sight mapping. Since the environment is unknown, we can't plan to drive around corners fast, since we don't know that the road extends around the bend in the road, and we need to use SLAM with an iterative closest point solver (ICP) to maintain current knowledge of the state. To fuse the lidar-derived location with the vehicle sensors, we will use a Kalman filter. The goal is to safely and efficiently explore in both new and known environments. The vehicle must never crash, nor enter a state where there is insufficient information to select a non-crashing path.

## Simplifications, constraints, for easier problem

However, since this a complicated problem to tackle, I will make some initial simplifications for initial work:
- The map is known
- The current vehicle state (position, velocity, heading, etc.) is known
- The vehicle dynamics are known and true

So how do we find the fastest path around a corner in a car? This depends on the forces in the wheels, so we will need a wheel friction estimation function, with which we will constrain the MPC to trajectories that don't cause wheel slip.

How do we make a plan to drive forward when the road ahead is largely unknown? Assume that wherever there is no data for road conditions is an obstacle. This adds another constraint for the MPC.

Also, the wheel in the kinematic bicycle model must be constrained to a minimum and maximum angle. The acceleration from the back wheel must also be constrained to its power curve and the corresponding braking must also be constrained. The acceleration, braking, and turning must all be limited by the friction estimation function.

## AI feedback

### MPC Architecture & Implementation Notes

#### Core Formulation Refinements
- **Dynamics:** Start with a **kinematic bicycle model** (avoids low-speed singularities of dynamic tire models). Keep the plant strictly 5-state `[px, py, psi, v, delta]` and isolate virtual planning variables inside the solver for hardware parity.
- **Friction Limit (Kamm's Circle):** Enforce combined acceleration limit without full slip dynamics (softened with an exact-penalty slack `S >= 0` for solver feasibility):
  - `a_long^2 + a_lat^2 <= (mu * g)^2 + S`, where `a_lat = (v^2 * tan(delta)) / L`
  - Power curve: smooth velocity-dependent bound `a_long * (v + 0.1) <= P_max / m`
- **Steering Rate Limit:** Promote steering angle `delta` to a **state** and steering rate `delta_dot` to a **control input**. Bound `|delta_dot| <= delta_dot_max` and penalize `delta_dot^2` (plus `delta_a^2` and `delta_v_theta^2`) for smooth commands.
- **Path Formulation (Cartesian MPCC, No Frenet):** Stay in Cartesian `(x, y, psi)` coordinates rather than Frenet frames to avoid curvature singularities and support general pathfinders (A*, Hybrid A*, RRT*) and reversing. Fit a smooth $C^2$ periodic CasADi cubic B-spline `(x_ref(theta), y_ref(theta))` parameterized by arc length `theta`, maximize progress via `-w_prog * v_theta`, and lock `theta` to the vehicle via heavy lag error `e_l` and minimal contouring error `e_c`.
- **Lateral & Collision Safety (2-Circle Footprint + Speed-Dependent Cushion):**
  - **Hard Clearance (2 Circles):** Offset walls by vehicle half-width + hard pad, upgrading from a single rear-axle point to **2-circle collision detection** (rear axle + front axle circles) so the front bumper cannot clip apexes or tight corners when yawed.
  - **Dynamic Soft Cushion:** Avoid heavy centerline tracking so centering in narrow corridors is emergent. Apply a $C^2$-smooth normalized cubic penalty inside a speed-dependent buffer `d_margin(v) = d_0 + tau_lat * v` (calibrate `d_0` and `tau_lat` once sensor noise and actuation latency are modeled).
  - **Complex Geometry (Stage 4):** Use overlapping convex Safe Flight Corridors (`Ax <= b`) derived from free space so wall distances and cushions remain convex and smooth around arbitrary obstacles.
- **Longitudinal Safety Envelope (Anti-ICS):** Treating unknown space as occupied is insufficient alone. Enforce a **terminal braking constraint** at horizon end `N` to prevent Inevitable Collision States:
  - `v_N^2 / (2 * a_brake_max) <= d_visible` (or `v_N = 0` at the frontier)
- **State Estimation (Stage 5):** Use **EKF or UKF** (not linear KF) for nonlinear vehicle kinematics when fusing ICP/LiDAR SLAM with onboard sensors.

#### Tech Stack
- **Solver (Prototype -> Hardware):** `CasADi` + `IPOPT` (Python) -> port to `acados` for 50–100 Hz real-time execution.
- **Simulation:** Custom `numpy`/`matplotlib` loop first (avoid ROS 2/Gazebo overhead early) -> graduate to **F1TENTH Gym** (2D LiDAR + realistic dynamics + ROS 2 bridge).

#### Staged Roadmap
1. **Core NMPC *(Done)*:** Kinematic bicycle tracking a fixed path in CasADi/IPOPT with steering and acceleration bounds.
2. **Physics & Limits *(Done)*:** Promoted `delta` to state; added steering rate limits, Kamm's circle (with feasibility slack), and motor power curve.
3. **Cartesian MPCC *(Done)*:** Removed fixed target speed; embedded a smooth periodic cubic B-spline in CasADi to maximize progress `theta` subject to Kamm's circle, the power curve, a strict footprint-offset corridor, and a speed-dependent normalized cubic wall cushion.
4. **Blind Exploration *(Next)*:** Add 2D occupancy grid, limited-FOV LiDAR raycasting (unseen space = obstacle), A* pathfinder -> smooth spline, convex Safe Flight Corridors with **2-circle collision detection**, and the **Longitudinal Safety Envelope** (terminal braking constraint).
5. **Sim-to-Real Prep:** Move to F1TENTH Gym; add sensor noise, EKF/UKF, and actuation latency (calibrating `d_0` and `tau_lat`); port solver to `acados`.