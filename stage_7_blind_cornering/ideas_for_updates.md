How do we know that the gradient that prefers wider corners actually improves things? I would like to test this empirically. Also, I think that this pull to peek around turns should factor in that nearer information is more important. How might be implement this reality that nearer information is more important? And also, the desire to explore is dependent on a reference spline, which we can't have in a real hardware test.

I would like to test implementations side by side. In the future I want the simulation/world config to be separate from the car config, so that we can instantiate multiple cars to compare the results side by side. The cars should be different colors, as indicated in the new config, and there should be a config to make the path match the color of the car and make the mpc solutions also match the car color. However, these color matches should match hue, but not value, so that we can differentiate the path ahead from the path behind.

Also, I have an idea for a "braking spline" to verify that a given mpc solution is not entering an ICS.

Also, add to todo that we should log the events of the simulation to a text file for review (and to have a clear record of crashes, emergency braking, etc.).

Also, we should show on the steering angle plot what the minimum and maximum steering angles are that are valid for the instantaneous velocity. (Grey out the region above and below the safe steering angle region.)
