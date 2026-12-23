# Ideas for later versions

Not planned for a release yet.

## Extended poses, SE_2(3)

An extended pose is a pose together with a velocity. The group of extended poses is
called SE_2(3). Some authors argue that it describes the uncertainty of inertial
odometry better than SE(3), because it keeps the correlation between orientation,
velocity, and position when IMU measurements are integrated. See Barrau & Bonnabel on
the invariant extended Kalman filter, and Brossard, Barrau, Chauchat & Bonnabel,
"Associating Uncertainty to Extended Poses for on Lie Group IMU Preintegration with
Rotating Earth".

### What works today

The pose part of an SE_2(3) belief is an SE(3) belief. The velocity error does not
affect the pose, in either perturbation convention (checked numerically). A filter
that uses SE_2(3) can therefore write a `gaussian` file now: drop the velocity
rows and columns of its covariance and keep the other entries. The position scores
lose nothing by this.

SE_2(3) can still make a filter better calibrated, and the current scores would
show it. What they cannot show is whether the stated velocity uncertainty is right.

### What support would add

- A new `REPRESENTATION` with the velocity and a 9x9 covariance, which has 45
  entries on and below the diagonal.
- NEES, coverage, and proper scores for the velocity.
- For smoothers, scores of the motion between two poses that include the velocity
  change (see the plan for version 0.6).

### Open questions

1. Where does the reference velocity come from? Most reference trajectories only have
   poses. Differentiating them adds an error that has to be estimated too.
2. Is the velocity expressed in the world frame or the body frame? Filters differ, so
   the file would have to say.
3. smfeval turns the covariance into a position covariance to first order. The
   argument for SE_2(3) concerns the curved distributions that appear with large
   orientation errors, which this approximation does not show. Would scoring samples
   from the stated belief be needed to see the difference?
4. Which system publishes such a covariance and could be tested first?

## Tutorial paper on scoring SLAM uncertainty

A paper that explains the terms needed to score the uncertainty of a SLAM system, and
why each one matters. We have not found a paper or book that covers this well; a
literature search is needed before claiming that.

Each term could be introduced by the mistake it prevents, shown on one real sequence.
Several of these mistakes were made in smfeval or its exporters, so the examples
exist:

| Term | What goes wrong without it |
|---|---|
| Gauge freedom | FAST-LIO2 on `christ-church-03` has a median position error of 0.03 m, or 3.3 m if the tilt of its world frame is not fitted. |
| Perturbation convention | A covariance in the world frame, labelled as body frame, changes the result although the filter is the same. |
| NEES and calibration | An estimate within centimetres of the reference can still state a far too small covariance. |
| Effective sample size | Treating correlated errors as independent called honest filters miscalibrated in half of the simulations. |
| Proper scoring rules | Relative CRPS from two separate pose covariances rewarded overconfidence. |
| Time synchronization | The distance moved during a timestamp gap looks like overconfidence. |

Open questions: how it relates to the smfeval paper, and whether it should cover
orientation, which smfeval does not score.
