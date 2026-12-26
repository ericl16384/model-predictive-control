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
- **Friction Limit (Kamm's Circle):** Enforce combined acceleration limit without full slip dynamics (softened with an exact-penalty slack $S \ge 0$ for solver feasibility):
  - $a_{\text{long}}^2 + a_{\text{lat}}^2 \le (\mu g)^2 + S$, where $a_{\text{lat}} = \frac{v^2 \tan(\delta)}{L}$
  - Power curve: smooth velocity-dependent bound $a_{\text{long}} (v + 0.1) \le P_{\max} / m$
- **Steering Rate Limit:** Promote steering angle $\delta$ to a **state** and steering rate $\dot{\delta}$ to a **control input**. Bound $|\dot{\delta}| \le \dot{\delta}_{\max}$ and penalize $\dot{\delta}^2$ (plus $\Delta a^2$ and $\Delta v_\theta^2$) for smooth commands.
- **Path Formulation (Cartesian MPCC, No Frenet):** Stay in Cartesian $(x, y, \psi)$ coordinates rather than Frenet frames to avoid curvature singularities and support general pathfinders (A*, Hybrid A*, RRT*) and reversing.
  - **Dynamic Parameterized B-Spline (Stage 4):** Upgrade from Stage 3's static `ca.interpolant` to a uniform cubic B-spline evaluated directly from $M$ control points passed as `opti.parameter(2, M)` (zero solver rebuilds, `acados`-ready). Maximize progress via $-w_{\text{prog}} v_\theta$ and lock $\theta$ via heavy lag error $e_l$ and minimal contouring error $e_c$.
  - **Planning & Reversing:** Run 2D Grid A* on an obstacle-inflated occupancy grid (0.25 m/cell) at **2 Hz + immediate invalidation interrupts** with **path hysteresis** to prevent jitter. Split backtracking cusps into separate forward and reverse spline segments (`[-v_rev, 0]`) to back out of dead ends.
- **Lateral & Collision Safety (SFCs + Speed-Dependent Cushion + 2-Circle Footprint):**
  - **Safe Flight Corridors (Stage 4):** Enforce per-knot linear half-spaces $A_k \mathbf{p}_k \le \mathbf{b}_k$ passed as fixed-size `opti.parameter` arrays `(K_max, 2)` and `(K_max,)` (unused faces padded with $0 \cdot p_x + 0 \cdot p_y \le 1$). Start with axis-aligned inflated boxes (`K_max = 4`) behind a swappable interface in `planner.py` *(future upgrade: path-aligned oriented boxes or 6–8 face convex polygons with zero solver changes)*.
  - **Dynamic Soft Cushion:** Avoid heavy centerline tracking so centering in narrow corridors is emergent. Feed per-face clearance $d_i = b_i - \mathbf{a}_i^T \mathbf{p}_k$ into a $C^2$-smooth normalized cubic penalty inside a speed-dependent buffer $d_{\text{margin}}(v) = d_0 + \tau_{\text{lat}} v$ (calibrate $d_0$ and $\tau_{\text{lat}}$ once sensor noise and actuation latency are modeled).
  - **Hard Clearance (2 Circles — Deferred Stage 4 Polish):** Offset walls by vehicle half-width + hard pad, then upgrade from a single rear-axle point to **2-circle collision detection** (rear axle + front axle circles) so the front bumper cannot clip apexes or tight corners when yawed.
- **Longitudinal Safety Envelope (Anti-ICS) & Failsafes:**
  - **Terminal Braking Constraint:** Treating unknown space as occupied is insufficient alone. Enforce a delay-adjusted terminal braking envelope at horizon end $N$:
    $$v_N \cdot t_{\text{delay}} + \frac{v_N^2}{2 \, a_{\text{brake,safe}}} \le d_{\text{visible}}$$
    where $d_{\text{visible}} = \theta_{\text{frontier}} - \theta_N$ is the remaining known-free spline arc length and $a_{\text{brake,safe}} = 0.7 \cdot |a_{\text{brake,max}}|$ as a baseline *(future upgrades: refine via static/kinetic friction margin, Contingency MPC with branching escape paths, and minimum-KE crash-mitigation mode if an ICS is ever entered)*.
  - **Solver Failsafe:** Never command `opti.debug.value`. On IPOPT failure, execute shifted controls from the last valid plan for 1–2 steps, then trigger emergency braking until recovery or full stop.
- **State Estimation (Stage 5):** Use **EKF or UKF** (not linear KF) for nonlinear vehicle kinematics when fusing ICP/LiDAR SLAM with onboard sensors.

#### Remaining Decisions
frontier/goal-selection policy for path planning

#### Tech Stack
- **Solver (Prototype -> Hardware):** `CasADi` + `IPOPT` (Python) -> port to `acados` for 50–100 Hz real-time execution.
- **Simulation:** Custom modular `numpy`/`matplotlib` stack (`world.py`, `planner.py`, `mpc.py`, `sim.py`, `visualize.py`) -> graduate to **F1TENTH Gym** (2D LiDAR + realistic dynamics + ROS 2 bridge).

#### Staged Roadmap
1. **Core NMPC *(Done)*:** Kinematic bicycle tracking a fixed path in CasADi/IPOPT with steering and acceleration bounds.
2. **Physics & Limits *(Done)*:** Promoted `delta` to state; added steering rate limits, Kamm's circle (with feasibility slack), and motor power curve.
3. **Cartesian MPCC *(Done)*:** Removed fixed target speed; embedded a smooth periodic cubic B-spline in CasADi to maximize progress `theta` subject to Kamm's circle, the power curve, a strict footprint-offset corridor, and a speed-dependent normalized cubic wall cushion.
4. **Anti-ICS**: Delay-adjusted Anti-ICS braking envelope + emergency-brake failsafe. Verify the result using 2-circle collision footprint.
5. **LiDAR**: Build a map from LiDAR data as the car drives. Make sure that we differentiate between safe areas, blocked areas, and unknown areas.
6. **A\*:** Branching road network with dead ends, 2D A* with hysteresis, zero-rebuild parameterized cubic B-spline, axis-aligned Safe Flight Corridors (`A_k p_k <= b_k`).
7. **Hybrid A\* and/or RRT\***: kinematically exact paths, 3-point turns, and tight recovery maneuvers.
8. **Reverse mode option**: cusp-splitting reverse mode
9. **Sim-to-Real Prep:** Move to F1TENTH Gym; add sensor noise, EKF/UKF, and actuation latency (calibrating `d_0` and `tau_lat`); port solver to `acados`.