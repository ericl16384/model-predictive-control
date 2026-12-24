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
