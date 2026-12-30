We will smooth the curvature of the reference spline for easy adaptation to the braking spline. (MPC will probably use the smoothed spline to match the braking spline).


Critical difference: we use MPC to seek an optimal​ racing line, but we don't need an optimal solution to find a safe braking path; we just need one that works.


Select a section of the smoothed reference spline starting as close as possible to the end of the MPC horizon (or otherwise a natural connection point, in terms of curvature). Then, connect it to the end of the MPC horizon such that the curvature is C^2 continuous.


How to find velocity on the braking spline: start at the beginning with the starting velocity and iterate with maximum braking condition until the velocity is zero or negative. When friction is insufficient ("over friction") then longitudinal braking is considered to be near zero at that point (e.g. 1000 times less or perhaps identically zero).

Passes should be made over the braking spline in order to minimize the sum of squares of "over friction" on the spline. "Over friction" is the amount that the required friction exceeds the minimum centripetal acceleration for the curvature. The braking spline must never involve the car crashing.

When all the squared "over friction" terms are zero, then the MPC solution is considered safe. If it doesn't converge fast enough to zero, then the MPC solution is considered unsafe and will be penalized with a large slack cost (and with a scaled multiple of the over friction cost?). This braking spline can be used as a warm start for future MPC braking verifications.

This braking spline corresponds to just one section of the smoothed reference spline, and can be stored in a circular array. The last point in the above calculations must always be identically shared with the reference spline, without causing a wall collision.

Adding or removing braking spline points is allowed as needed (look up good algorithms for this online).

Change of terminology: in the repo we have meant "emergency braking" as the state in which MPC fails and so we try to brake along the last MPC line while retrying MPC. We will now call this "failsafe braking." Emergency braking is when the car is in an ICS and MPC is used only to reduce crash damage and nothing else.

When failsafe braking is activated (when MPC fails) the points of the MPC solution can be used as the initial braking spline points and are guaranteed to safely stop the car. During this mode we can lightly apply spline smoothing for faster energy dissipation while nudging the spline away from walls (also enforce "over friction" to be identically zero and there to be zero crashes).

In the event of an Inevitable Collision State (ICS), there is a state of emergency braking. MPC will be set to eliminate as much kinetic energy (KE) as possible and the braking spline will look beyond the range of MPC to estimate KE at impact, informing MPC.




Todo considerations:
- Is my cost function (sum of squares of "over friction") good or would another cost function be better? I want a cost function based in the on the physical kinematics.
- How to cheaply minimize the cost function by manipulating spline points? I know that spline points can be cheaply manipulated to promote overall spline curvature smoothness.
- Why do we use SFCs generated on a knot by knot basis? Instead we could use a shared set of convex hulls, based on the spline, and organized according to their spline position. Then they could fit the walls very snugly with more complex convex polygons. In the MPC, a given knot would characterized by it's position along the spline, and checked to see if it is inside the corresponding convex hull. (Or check the one it's in, then also one of the two adjacent ones if needed. And do that intelligently based on the normal vector of the first failed half space. In that regard, the order the half spaces for these polygons could also be sorted and organized for less checks.)



Also: has this already been implemented in the literature? Maybe braking splines could be an interesting research direction. TODO search the literature.


Also, we can convert select sections of the code to Rust (such as the MPC solver).



However, why use a spline for this? I only thought to use a spline because of I heard that it is cheap to smooth the curvature of a spline and I wanted to adapt that functionality to this use case. Do the current project splines match the physical kinematics very well? Maybe we should choose an alternative smooth function that is still cheap to adapt?

---

### Backward Integration Alternative (Added Idea)
Instead of forward-integrating from $v_N$ with an artificial "braking = 0 when over-friction" rule (which can keep speed high past a kink and leave residual speed at $\theta_{\text{frontier}}$), **backward-integrate** from $v(\theta_{\text{frontier}}) = 0$ along the braking spline under Kamm's circle to compute the maximum safe entry speed $v_{\text{entry,max}}$. This avoids the zero-braking edge case and yields a clean violation metric: $\max(0,\; v_N - v_{\text{entry,max}})$.

---

---

Update the track so there's an optimistically faster path that turns out to be longer. That way with D* there will be exploration on lap 2 also. And when the car is allowed to go into reverse, it will back up / turn around to terminate exploration of the first path because the second path is so promising.

Compare a unified racing + braking line with the current configuration. See if we can also do it with less solver timesteps. Also, try keeping the 0.2 s initial spacing for a few points, then use a longer spacing for upcoming points.

Importantly, try to finish stage 7 ASAP so we can move on and dedicate whole stages to improvements for good documentation.
