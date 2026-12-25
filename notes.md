# Learning MPC in simulation to be applied later to hardware

### Challenge statement

High level challenge: Model predictive control (MPC) of a kinematic bicycle model will allow a car explore an unknown system of roads using line-of-sight mapping. Since the environment is unknown, we can't plan to drive around corners fast, since we don't know that the road extends around the bend in the road, and we need to use SLAM with an iterative closest point solver (ICP) to maintain current knowledge of the state. To fuse the lidar-derived location with the vehicle sensors, we will use a Kalman filter. The goal is to safely and efficiently explore in both new and known environments. The vehicle must never crash, nor enter a state where there is insufficient information to select a non-crashing path.

### Simplifications, constraints, for easier problem

However, since this a complicated problem to tackle, I will make some initial simplifications for initial work:
- The map is known
- The current vehicle state (position, velocity, heading, etc.) is known
- The vehicle dynamics are known and true

So how do we find the fastest path around a corner in a car? This depends on the forces in the wheels, so we will need a wheel friction estimation function, with which we will constrain the MPC to trajectories that don't cause wheel slip.

How do we make a plan to drive forward when the road ahead is largely unknown? Assume that wherever there is no data for road conditions is an obstacle. This adds another constraint for the MPC.

Also, the wheel in the kinematic bicycle model must be constrained to a minimum and maximum angle. The acceleration from the back wheel must also be constrained to its power curve and the corresponding braking must also be constrained. The acceleration, braking, and turning must all be limited by the friction estimation function.

### AI feedback

#### MPC Architecture & Implementation Notes

##### Core Formulation Refinements
- **Dynamics:** Start with a **kinematic bicycle model** (avoids low-speed singularities of dynamic tire models).
- **Friction Limit (Kamm's Circle):** Enforce combined acceleration limit without full slip dynamics:
  - `a_long^2 + a_lat^2 <= (mu * g)^2`, where `a_lat = (v^2 * tan(delta)) / L`
  - Power curve: velocity-dependent bound `a_long <= f_motor(v)`
- **Steering Rate Limit:** Promote steering angle `delta` to a **state** and steering rate `delta_dot` to a **control input**. Bound `|delta_dot| <= delta_dot_max` and penalize `delta_dot^2` to prevent bang-bang servo commands.
- **Convexity / Path Formulation:** Use **Frenet coordinates** `(s, e_y, e_psi)` or **MPCC** (Model Predictive Contouring Control) so road boundaries become simple box constraints on `e_y(s)` and the objective maximizes progress `s`.
- **Safe Exploration (Anti-ICS):** Treating unknown space as occupied is insufficient alone. Enforce a **terminal braking constraint** at horizon end `N` to avoid Inevitable Collision States:
  - `v_N^2 / (2 * a_brake_max) <= d_visible` (or `v_N = 0`)
- **State Estimation (Phase 2):** Use **EKF or UKF** (not linear KF) for nonlinear vehicle kinematics when fusing ICP/LiDAR SLAM with onboard sensors.

##### Tech Stack
- **Solver (Prototype -> Hardware):** `CasADi` + `IPOPT` (Python) -> port to `acados` for 50–100 Hz real-time execution.
- **Simulation:** Custom `numpy`/`matplotlib` loop first (avoid ROS 2/Gazebo overhead early) -> graduate to **F1TENTH Gym** (2D LiDAR + realistic dynamics + ROS 2 bridge).

##### Staged Roadmap
1. **Core NMPC:** Kinematic bicycle tracking a fixed path (e.g., figure-8) in CasADi/IPOPT with angle and accel bounds.
2. **Racing & Physics:** Switch to MPCC; add friction circle, power curve, and steering rate constraints.
3. **Cartesian MPCC:** *maximize progress $\theta$ along the pathfinder's spline, subject to Kamm's circle, the power curve, and the terminal braking constraint for unseen space.*
4. **Blind Exploration:** Add 2D raycasting (limited FOV), mark unseen space as obstacles, enforce terminal braking constraint.
5. **Sim-to-Real Prep:** Move to F1TENTH Gym; add sensor noise, EKF, actuation latency, and port solver to `acados`.
