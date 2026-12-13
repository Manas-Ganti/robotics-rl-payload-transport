# Findings

Read this before quoting a result or re-running an evaluation.
Last updated: 2026-12-13. **Status: preliminary, one RL training seed (42).**

## Current results

Success rate, 100 episodes per cell, evaluation seed 1234. **Bold** = outside the
training range.

| Axis | Value | RL (seed 42) | Classical baseline |
|---|---|---|---|
| Obstacle density | 0.2 / 0.4 / 0.6 | 97 / 93 / 88 | 96 / 91 / 94 |
| Obstacle density | **0.7 / 0.8 / 0.9** | 92 / 91 / 88 | 86 / 90 / 84 |
| Slope (deg) | 0 / 5 / 10 | 90 / 96 / 98 | 94 / 75 / 9 |
| Slope (deg) | **12 / 15** | 59 / 3 | 2 / 0 |
| Friction | 0.9 / 0.7 / 0.4 | 92 / 89 / 96 | 95 / 94 / 71 |
| Friction | **0.3 / 0.2 / 0.1** | 97 / 95 / 70 | 43 / 42 / 26 |
| Payload (kg) | 10 / 25 / 45 | 95 / 97 / 86 | 96 / 98 / 95 |
| Payload (kg) | **55 / 70 / 90** | 83 / 79 / 75 | 92 / 90 / 97 |

Mean over the out-of-range cells:

| Axis | RL | Baseline | Reading |
|---|---|---|---|
| Friction | 87 | 37 | RL ahead |
| Slope (12, 15) | 31 | 1 | RL ahead; both fail at 15 |
| Obstacle density | 90 | 87 | about even |
| Payload | 79 | 93 | **baseline ahead** |

A random policy succeeds in 0% of episodes in every cell. 20 deg slope is excluded:
it needs more wheel torque than the 37.2 N*m cap (see `configs/robot.yaml`).

Sources: `reports/r2_fix/eval/` (`rl_r2_s42`, `nav2_nav2_fix`, `random_random`).

## What the policies are

- **RL:** PPO, `r2_slope_s42`, 3000 iterations (about 1 h 17 min on one L40S),
  `phases.enable_slope=true`, `entropy_coef=0.001`. Inputs: 64-ray forward lidar,
  goal direction and distance, velocities, payload mass. No slope or friction input.
- **Baseline:** in-process A* + pure pursuit (`baselines/nav2_runner.py`). It gets
  the true obstacle map and ignores slope, friction and payload.
  **It is NOT ROS 2 Nav2**, despite the `nav2` in file and tag names.

## Do not use

- `nav2_nav2` results (in `reports/r2/` and `reports/r2_fix/`): produced with a bug.
  Action ranges are asymmetric, so raw 0 meant 0.5 m/s and the baseline never
  stopped or turned in place. Fixed in commit `d5d6cc0`; use `nav2_nav2_fix`.
- The 70 kg at 15 deg video clip as evidence: that condition is above the torque cap.
- Any model or number from before the December 2026 rerun: the models were lost to
  storage limits.

## Open questions

1. **15 deg: physical limit or generalization failure?** The smoke test's climb
   probe (mu 0.7, commanded 1.0 m/s) shows the wheels slipping:

   | Slope (deg) | 0 | 5 | 10 | 12 | 15 |
   |---|---|---|---|---|---|
   | Body speed (m/s) | 1.00 | 0.98 | 0.73 | 0.53 | 0.17 |
   | Wheel speed (rad/s), target 4.17 | 4.19 | 4.09 | 4.11 | 3.97 | 4.17 |

   Wheels stay on target, so this is traction, not motor power. Not yet known:
   whether it is real (too little weight on the two driven wheels) or a contact /
   friction modelling problem. Until then, do not describe 15 deg as a policy
   generalization failure. The probe's torque reading (37.2 N*m at every slope,
   flat included) is not a real measurement.
   Next step: repeat the climb at mu 0.7 / 1.0 / 1.5 and compute the centre of
   mass relative to the drive axle. Source: `reports/r2_fix/rtn-train-1082604.log`.
2. **Do the margins hold across seeds?** Seeds 43 and 44 have no eval results yet.
3. **Why does RL lose to the baseline on heavy payloads?** Not investigated.
4. **Parked robots creep at 15 deg** (median 0.07 m in 1 s). The only smoke-test
   FAIL; outside the training range.

## Publishing rule

Not ready for a resume or website. Needs 3 seeds and an answer to question 1.
A fair summary today: "In early single-seed results, the RL policy handles low
friction and slopes much better than a classical planner, but degrades more under
heavy payloads."
