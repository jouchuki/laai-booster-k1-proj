# Robot test 2026-12-03: `laai_push` on the Puky

First real-robot runs of the push policies under `laai_push_ankle_kd15`, speed typed with the
keyboard (`w` five times: 0.15 m/s). Times in the log names are the robot's clock, 7 hours
ahead of local time. The morning `laai_sit` logs (21:19-21:21) are kept here too.

| Policy | Runs (log names) | What was seen |
|---|---|---|
| `no-step-symmetry/s42` (md5 `12b6df21`) | 220447, 220603, 220905, 221005, 221211 | Pushed a few steps, legs behind the body, tiny steps, backside lifting off the saddle, then fell over |
| `no-both_feet_off-s42` (md5 `2c98c1b9`) | 222920, 223031, 223141, 223504, 223627 | Shuffled backwards, no knee lift (the simulation lifts the knees) |

Every run ended in a safety stop: left ankle roll above 8 rad/s (6 runs), left elbow yaw or
right shoulder pitch off its target (4), shaking (1). Dry runs: 220228-222652.

## What the logs show

**The robot follows the policy.** Target minus actual joint angle averages at most 0.08 rad on
every leg joint, and the ranges of motion match. Motors, gains and the deploy code are not the
problem: the policy asks for a different gait than in simulation.

Leg motion over each stop log's last 4.5 s, against the MuJoCo rehearsal at 0.15 m/s
(`experiments/sit/check_hold.py`, bike released):

| | Left knee range (rad) | Hip pitch from seated (rad) | Trunk pitch (deg) |
|---|---|---|---|
| s42, simulation | 0.41, steady 1.2 Hz | +0.40 / +0.49 | 13.3 |
| s42, robot 220447 / 220905 | 0.20 / 0.21 | +0.11 / +0.07, +0.31 / +0.42 | 13.8 / 13.4 |
| no-both-feet-off, simulation | 0.38, 1.8 Hz | -0.37 / -0.37 | 13.6 |
| no-both-feet-off, robot 222920 / 223031 | 0.12 / 0.09 | -0.10 / -0.17, -0.17 / -0.23 | 9.8 / 10.2 |

## What the simulation reproduces

Rehearsals with one thing changed (10 s, 0.15 m/s; "saddle" is the share of the weight on it):

| Change | s42: knee range, distance, saddle | no-both-feet-off: knee range, distance, saddle |
|---|---|---|
| None | 0.41, 2.0 m, 72% | 0.38, 4.0 m, 72% |
| Saddle 3 cm lower | 0.35, 2.1 m, 49% | 0.24, 3.8 m, 63% |
| Saddle 4.5 cm lower | 0.30, 2.1 m, 41% | 0.15, 2.3 m, 54% |
| Wheels 0.5 Nm friction each | 0.42, 1.1 m, 70% | 0.40, 0.9 m, 84% |
| Wheels 1.0 Nm | 0.41, 0.3 m, 73% | 0.44, 0.2 m, 86% |
| Saddle 3 cm lower + wheels 0.5 Nm | 0.38, 0.7 m, 22% | 0.23, 0.9 m, 61% |
| Saddle 4.5 cm lower + wheels 1.0 Nm | 0.35, 0.3 m, 0% | 0.22, 0.2 m, 57% |
| Bike held | 0.04, -, elbow yaw stop | 0.29, -, - |
| Saddle 3 cm forward or back; foot friction 0.3 | no change | no change |

- **Rolling resistance** stops the bike but does not change the gait: the model's wheels roll
  almost freely (damping 0.002), and both policies push the model 1.5-3x faster than commanded.
- **A lower saddle** shrinks the knee swing, most for no-both-feet-off (0.38 -> 0.15 rad at
  4.5 cm, the robot showed 0.09-0.12). Training moves the saddle by at most 1.5 cm.
- **Both together** take the weight off the saddle (s42: 72% -> 0-22%), as seen on the robot.
- Not reproduced: the backward travel, and the robot's hip angles (no simulated change moves
  them). The trunk of no-both-feet-off sat 3.5 deg more upright on the robot than simulated.

## Changes after this test

- Training now randomizes the wheels' friction loss per episode, 0-0.6 Nm
  (`WHEEL_FRICTION_NM` in `experiments/push/task.py`).
- To measure on the bike before the next test: the saddle height (lowest point of the saddle
  top; the model has 40.4 cm, after 2026-11-19 it was about 39.4 cm), and how easily the bike
  rolls with the robot on it.
