# Brainstorming & Future Ideas

> **Purpose:** Collect unimplemented ideas, open experiments, and future upgrades here so that [`README.md`](README.md) stays focused on the actual current implementation.

---

## Active Perception — Empirical Validation, Near-Field Weighting & Spline-Free Hardware Parity
- **Empirical A/B Testing:** Verify experimentally whether the blind-corner visibility gradient (`g_vis`) that pulls the car wider actually improves lap time, speed, and safety compared to running without it.
- **Near-Field Information Weighting:** Factor in that nearer unseen information around a corner matters more than distant unseen information. Explore how to weight or discount visibility gain by distance along the path / range from the vehicle.
- **Hardware Parity (No Ground-Truth Reference Spline):** Remove the exploration incentive's reliance on a ground-truth reference spline, which will not exist on real hardware. Potential directions include probing directly against `OccupancyGrid` frontiers or the Stage 8 online Dual D\* Lite path.

---

## Multi-Car Side-by-Side Benchmarking & Config Split
- **Separate World vs. Car Configs:** Split the unified `SimConfig` into a simulation/world config and a car config so multiple car configurations/controllers can be instantiated and compared side-by-side in the same world.
- **Per-Car Hue Matching (Optional Visualization Mode):**
  - Give each car a distinct color defined in the new car config.
  - Add a config option to match both the driven path and the predicted MPC horizon solutions to the car's color.
  - Match **hue** while varying **value (luminance)** so the path behind (driven trail) and the path ahead (MPC horizon) remain visually distinct. *(Note: keep this as an optional toggle so it does not overwrite the default Red/Yellow/Orange friction/accel horizon color-coding.)*

---

## "Braking Spline" for Anti-ICS Verification
- Explore using a dedicated **"braking spline"** to verify that a given MPC solution does not enter an Inevitable Collision State (ICS), as an alternative to Stage 7's centerline-curvature `v_cap(theta)` envelope.

---

## Simulation Event Text Log
- Log notable simulation events (crashes/collisions, `FAILSAFE_BRAKE` activations, Emergency Braking (ICS), solver failures, failsafe transitions, etc.) to a text file for clear post-run review and debugging.

---

## Steering Angle Plot — Velocity-Dependent Safe Steering Band
- On the steering angle telemetry plot, display the minimum and maximum valid steering angles for the instantaneous vehicle velocity $v$:
  $$|\delta| \le \min\!\left(\delta_{\max},\; \arctan\!\left(\frac{\mu g L}{v^2}\right)\right)$$
- Grey out the invalid regions above the maximum and below the minimum safe steering angle curves so it is immediately clear when the vehicle approaches the friction-limited steering envelope.

