# Walk the bike in a straight line: simple versus shaped rewards

Both policies completed training and simulation evaluation on Hex on 2026-11-24.
Robot testing is pending.

The K1 sits on the unsupported Puky (the free bike of [sit_free](../sit_free/README.md)) and
pushes it along with its feet at a commanded forward speed, on the line it started on. Three
tasks train on exactly the same scene and command, and differ only in their rewards:

| Task | Rewards |
|---|---|
| `LAAI-K1-Push-Puky-Simple` | 5 terms: only the task |
| `LAAI-K1-Push-Puky-Shaped` | The same 5, plus 10 terms for the gait, the posture and the motor load |
| `LAAI-K1-Push-Puky-Form` | The shaped 15, plus 4 terms for the riding form (not trained yet) |
| `LAAI-K1-Push-Puky-Steer` | The form 19, with `on_line` swapped for turn-rate tracking; the command also carries a turn rate ([Steering](#steering); not trained yet) |

| File | What |
|---|---|
| `task.py` | The four mjlab tasks |
| `evaluate.py` | The final test, identical for all tasks |
| `runner.py` | Runs that test at the last checkpoint and logs it (with the turning cases for Steer) |
| `sweep.py` | The reward sweep: reward sets, stages, pass/fail gates and ranking ([below](#reward-sweep)) |
| `export.py` | Export to booster_deploy's policy format (all tasks have the same interface) |
| `deploy/laai_push.py` | Robot tasks `laai_push`, `laai_push_ankle_kd15` and `laai_push_soft_arms`: the sit robot task with a forward speed from the remote's stick ([Robot task](#robot-task)) |

## Robot task

`laai_push_no_step_symmetry` uses the Form sweep's seed-42 actor with a 0.2 m/s forward cap
and the seated controller's 4 rad/s joint-speed stop. The installer bundles its
[exported actor](runs/no-step_symmetry-s42/policy.pt) and launcher. See the
[rehearsal and deployment commands](../../docs/commands.md#robot-test-puky-push-without-step-symmetry)
and [rollout video](runs/no-step_symmetry-s42/demo.mp4).

`laai_push` runs an exported push policy on the robot. It is `laai_sit`
(experiments/sit/deploy/laai_sit.py): the seated pose and gains, X and A, its safety stops and
damping after any stop. It adds one thing, the speed command:

- Full stick forward asks for 0.3 m/s. Below 0.15 m/s, the slowest speed trained, the policy is
  told 0 (sit still). Backward, sideways and turning are always 0.
- The joint-speed stop is 8 rad/s instead of laai_sit's 4: pushing swings the knees at
  3.2-5.5 rad/s.

`laai_push_soft_arms` is `laai_push_ankle_kd15` with the eight arm joints at half stiffness
(20 -> 10 Nm/rad; damping x 0.71, the same damping ratio), for X too. On the 2026-12-03 robot
test the arms held about twice the simulated torque, the left shoulder up to a third of its
limit without pause, and the left arm overheated ([notes](robot_tests/2026-12-03/notes.md)).
Half the stiffness halves that holding torque for the same hand offset. The arms' tracking stop
widens to 0.6 rad, so it still trips at the same torque. In rehearsal (both policies, 0 and 0.15
m/s, joints 0.15 rad off, 40 N push) the legs and the bike speed hardly change and the stops
are the same.
Policies trained before 2026-12-03 never saw arms this soft (training scaled them by at least
0.85); training now does (`ARM_KP_RANGE`).

`robot/install.sh push POLICY.pt` installs it together with `laai_sit.py`, whose classes it
reuses; `robot/setup_robot.sh ROBOT_IP push POLICY.pt` also copies it to the robot.

Rehearsed in simulation (`experiments/sit/check_hold.py --task laai_push_ankle_kd15`,
no-step_symmetry seeds 42 and 43, 10-20 s, bike released, 2026-12-03):

| Case | Result |
|---|---|
| Speed 0 | Sits still: bike 0.02 m in 10 s, joints under 0.4 rad/s |
| 0.15, 0.2, 0.3 m/s | Pushes, no stop: bike 0.23, 0.27-0.30 and 0.39-0.40 m/s. Trunk within 4.5 deg, torque at most 65% |
| 0.2 m/s, bike held | No stop; the bike stays put |
| 0.2 m/s, joints 0.15 rad off before X | No stop |
| 0.2 m/s, 40 N sideways push on the trunk | Tilt stop (15 deg) as the rolling bike tips: damping, as intended |

The bike runs 35-50% faster than commanded here, while the training evaluation tracks within
0.02 m/s; the difference between the two simulations is not yet understood. Start the robot at
the low end of the stick.

## Shared by all tasks

| Item | Setting |
|---|---|
| Scene | K1 seated on the Puky, hands welded to the grips. The bike is free: nothing holds it upright or on course, and the steering turns under the robot's hands |
| Policy interface | The walk policy's: 690 inputs, 20 joints, seated default pose. The velocity command slot carries the forward speed; sideways speed is always zero, and so is the turn rate except in the Steer task |
| Command | 20% zero (sit still); otherwise 0.15-0.3 m/s forward, widened to 0.15-0.6 m/s at iteration 1500. A new command every 3-8 s |
| Straight line | The line the bike starts on (not in the Steer task). The policy cannot sense its offset from it; the critic can |
| Saddle | Per episode, the saddle's collision surface moves as one piece by up to 2 cm forward or back and 1.5 cm up or down (`SADDLE_SHIFT_X`, `SADDLE_SHIFT_Z`). The visible saddle does not move |
| Wheels | Per episode, both wheels get the same friction loss, 0-0.6 Nm (`WHEEL_FRICTION_NM`): from free rolling to about a carpet (rolling-resistance coefficient about 0.05). Before 2026-12-03 the wheels rolled almost freely, and the policies barely moved the real Puky ([robot test](robot_tests/2026-12-03/notes.md)) |
| Episode | 20 s. Ends early when the bike tilts more than 20 deg or the trunk more than 35 deg from seated |
| Pushes, motor and body randomization, torque limits, PPO | As [sit_free](../sit_free/README.md) (pushes of at most 0.2 m/s) |
| Arm stiffness | Per world, the eight arm motors' stiffness is scaled by 0.5-1.15 (`ARM_KP_RANGE`) instead of sit's 0.85-1.15, down to the robot task `laai_push_soft_arms`. Legs keep 0.85-1.15; damping keeps 0.6-1.6 |
| Training | 3,000 iterations by default, logged to `logs/laai_push/` and W&B group `laai_push` |

Holding the seated pose with zero actions, the moved saddle alone leans the bike by up to
12 deg (4 deg on average, 32 worlds, 10 s, no pushes) without a fall; with the nominal saddle
it is at most 4 deg.

## Steering

`LAAI-K1-Push-Puky-Steer` follows a forward speed **and** a turn rate, the way the walk policy
follows a joystick (`experiments/walk/task.py`). Sideways speed stays zero. Everything else
is the Form task's, except:

| Item | Setting |
|---|---|
| Command | As above, plus a turn rate: +-0.15 rad/s, widened to +-0.3 rad/s with the speed at iteration 1500 (`STEER_STAGES`). Capped at 0.5/m x the commanded speed (`MAX_CURVATURE`: a 2 m radius), so sitting still never turns |
| `track_bike_turn_rate` (+1.0, core) | exp(-((command - yaw rate) / 0.1 rad/s)^2), on the bike's yaw rate averaged over about 0.5 s, as for the speed. Replaces `on_line` |
| Critic | The bike's heading against the commanded heading (the turn-rate command integrated since the episode began), instead of the line offset and heading |
| Metrics | `bike_yaw_rate_rad_s`, `turn_rate_error_rad_s` (all push tasks), `commanded_heading_error_deg` (instead of the line metrics) |

**What limits the turn rate** (CPU rollouts, 2026-11-26, 4 worlds, no pushes). The bike turns
like a kinematic bicycle: yaw rate = speed x tan(steer x cos 18 deg) / 0.5 m (wheelbase 0.5 m,
steering axis 18 deg from vertical). With the bike rolling at 0.15-0.2 m/s, the measured yaw
rate matched that within 0.01-0.02 rad/s from 3 to 17.5 deg of steering. Three limits follow:

* The bike only turns while it rolls. With zero actions the bike stays put, and so does its
  heading (0.000 rad/s on a 0.2 m/s, 0.2 rad/s command), so the turn rate is capped by the speed.
* The arms. The hands are welded to the grips, so only the arms turn the bar. Opposite
  shoulder-pitch actions (1 rad each way) turn it 14-18 deg, with a shoulder at 76-81% of its
  torque limit. Shoulder roll and the elbows turn it at most 5 deg before reaching 90-100%. The
  steering joint itself allows 45 deg. At 17 deg the cap is about 0.6/m x speed: 0.12 rad/s at
  0.2 m/s. `MAX_CURVATURE` = 0.5/m (about 15 deg) leaves a margin.
* A tight turn at low speed is out of reach: 0.2 rad/s at 0.2 m/s would need about 28 deg.
  So the evaluation's turning cases are on the 2 m radius: 0.2 m/s at +-0.1 rad/s and 0.4 m/s
  at +-0.2 rad/s.

## Rewards

Weights are per second (mjlab multiplies them by the 0.02 s control step). They are starting
values and have not been tuned.

**Simple** (also part of the shaped task, with the same weights):

| Term | Weight | What it rewards |
|---|---|---|
| `track_bike_speed` | +2.0 | exp(-((command - speed) / 0.15 m/s)^2), on the bike's forward speed averaged over about 0.5 s (each push-off surges and fades) |
| `on_line` | +1.0 | exp(-(offset / 0.3 m)^2 - (heading / 0.3 rad)^2): on the starting line, heading along it |
| `saddle_load` | +1.0 | Seated: full from 50% of the body weight resting vertically on the saddle |
| `failure` | -5 per fall | Episode ended by a fall |
| `action_rate_l2` | -0.2 | Action change between steps |

The 0.15 m/s tolerance is why non-zero commands start at 0.15 m/s: standing still earns 2% of
the tracking reward at a 0.3 m/s command, but 37% at 0.15 m/s.

**Shaped** adds:

| Term | Weight | What it targets |
|---|---|---|
| `feet_air_time` | +0.5 | Real steps instead of shuffling (moving only) |
| `foot_slip` | -0.25 | A foot sliding on the floor while it is down (moving only) |
| `both_feet_off` | -1.0 | Both feet in the air: one foot down is the safety net |
| `feet_on_floor` | +0.5 | Both feet down while the command is zero |
| `posture` | +0.5 | Near the seated pose: strict when still, loose hips, knees and ankles when moving |
| `trunk_orientation` | +1.0 | Trunk as when seated, no rocking |
| `bike_upright` | +1.0 | exp(-(bike tilt / 10 deg)^2) |
| `arm_effort` | -1e-3 | Arm torque: the hands only rest on the bar |
| `action_acc_l2` | -0.02 | Oscillating actions |
| `torque_near_limit` | -1.0 | Torque above 80% of a motor's limit; one motor at its limit costs 1 |

**Form** adds to the shaped terms (2026-11-26; untested in training):

| Term | Weight | What it targets |
|---|---|---|
| `trunk_to_bike` | +1.0 | exp(-(yaw / 0.15 rad)^2 - (pitch / 0.25 rad)^2), the trunk's forward axis in the bike's frame against the seated one: facing along the bike, pitched as seated. Roll is left to `trunk_orientation`, because leaning the trunk against the bike's lean is how a rider balances |
| `leg_band` | -0.5 | Each knee 0-4 cm and each foot 0-8 cm outward of its hip, across the bike (seated: 1.3 and 3.4 cm). Free inside the band; squared distance outside it, per 2 cm. Inward risks hitting the bike; wider is splayed |
| `bike_collision` | -1.0 | Any contact between the robot and the bike outside the saddle (1 per step), plus the force as a share of the body weight (at most 1 more). Holding the bar is free: the forearm-fork contacts are excluded because the hands are welded to the grips. A side effect is that the forearms touching the fork elsewhere is not seen either |
| `step_symmetry` | +0.5 | Left and right steps alike and half a step apart, while moving: compares each foot's latest step (air time, mean floor force during stance, range of the hip, knee and ankle pitch over the swing) and when each foot lands as a share of its step period after the other foot's landing (0.5 = alternating). 0 until both feet have stepped within the last 2 s, so a still or one-footed robot earns nothing |

**Stride** (2026-12-03; in the Form and Steer tasks, untested in training). No-step_symmetry
s42 paddled with both feet 11-19 cm behind its hips and lifted them 5-6 cm (rehearsal at
0.15 m/s); on the robot that became a shuffle with the legs behind. Both terms hold the latest
step's value for 1 s after its touchdown, while moving only:

| Term | Weight | What it targets |
|---|---|---|
| `foot_reach` | +0.5 | Feet landing ahead of their hips: each foot's distance ahead of its hip along the bike at its latest touchdown, over 8 cm (`REACH_TARGET_M`), capped at 1 and down to -1 behind the hip; mean of both feet |
| `swing_height` | +0.5 | Steps that clear the floor: exp(-((lift - 10 cm) / 4 cm)^2) on each foot's latest swing (`SWING_HEIGHT_M`, `SWING_HEIGHT_STD`), the peak height above where the foot left the floor; mean of both feet |

Metrics `foot_reach_m` and `swing_lift_cm` (all tasks) show both.

The symmetry term compares whole steps, not instantaneous states, because one foot pushing
harder at a given moment is often the correct balancing move. A mirror-symmetry loss in PPO
(rsl_rl's `symmetry` extension) would be the other way to enforce this; it is not used.

Not used in any task: `alive`, `joint_acc_l2`, `joint_torques_l2`, `bike_tilt_rate` (they
added little in the free-bike runs) and a swing-foot clearance term (mjlab's needs a terrain
height sensor this scene does not have; a dragging foot is already penalized as slip).

## Comparing the two

Their returns are not comparable: the reward sums differ. Compare the task metrics both log
(`Episode_Metrics/*`) and the final evaluation.

| Metric | Meaning |
|---|---|
| `speed_error_m_s`, `bike_speed_m_s`, `bike_distance_m` | Speed against the command; distance along the line at the end of the episode |
| `lateral_deviation_m`, `heading_error_deg` | Distance from the line and angle to it |
| `saddle_load`, `feet_on_floor`, `both_feet_off`, `foot_slip_m_s` | Seat and gait |
| `bike_tilt_deg`, `bike_tilt_deg_max`, `trunk_tilt_deg` | Balance |
| `action_change` | Step-to-step action change: high means shaking |
| `torque_ratio_max`, `torque_above_90` | Largest torque as a share of its limit; share of time above 90% (the robot's stop is 90% for 0.5 s) |
| `trunk_bike_yaw_deg`, `trunk_bike_pitch_deg` | Trunk against the bike, from its seated orientation |
| `knee_out_cm`, `foot_out_cm` | Knee and foot outward of the hip across the bike, mean of both legs |
| `bike_collision`, `bike_collision_force` | Share of time touching the bike outside the saddle; that force as a share of the weight |
| `step_air_asymmetry`, `step_force_asymmetry`, `step_swing_asymmetry_deg`, `step_phase_asymmetry` | Left against right on the latest steps: relative air time and force differences, pitch-range difference, phase distance from 0.5. They hold their last value; `steps_tracked` is the share of time both feet have a current step, so read them with it |

**Final evaluation** (`evaluation.json`, W&B `Evaluation/*`): 32 worlds, one 10 s episode at
each command of 0, 0.2 and 0.4 m/s, deterministic actions, no pushes, no sensor noise, the
nominal saddle; measured after the first 2 s. It reports the metrics above plus steps per
second and `step_length_m`, for the policy and for zero actions. Zero actions do not move the
bike, so a policy has learned to push only where its speed error is below the command itself.
`step_length_m` is a foot's mean horizontal travel from lift-off to its next touchdown, over
all steps of all worlds; a foot sliding along the floor takes no step, and the field is empty
when no foot stepped.

Every row also has `command_yaw_rate_rad_s`, `mean_yaw_rate_rad_s`, `yaw_rate_error_rad_s`
(mean of |command - yaw rate|) and `heading_drift_deg` (heading against the commanded one at
the end). The Steer task adds four turning rows (0.2 m/s at +-0.1 rad/s, 0.4 m/s at
+-0.2 rad/s; W&B tags such as `0.2mps_+0.1radps`), whose line metrics are empty.

## Reward sweep

Goal: the simplest reward that still works. `scripts/sweep_push.py` trains the Form task
(or, with `--task LAAI-K1-Push-Puky-Steer`, the Steer task) with reward terms switched off
(weight 0, which mjlab skips) or rescaled on the command line, so every configuration runs
the same code. Each run's weights are in its `params/env.yaml`.

| Stage | Configurations (default 2 seeds each) |
|---|---|
| `groups` | All 21 terms; Simple; all minus one group; Simple plus one group (14 configs, 28 runs). `all-no-form-stride` is the Shaped task |
| `terms --base <set>` | Leave-one-out of each term in the base set, except the core |
| `weights --base <set>` | Each term of the base set at 0.5x and 2x (not `failure`) |
| `sets --base <name>=<set>,...` | One config per set, named `name` (or after the set) |

Start each stage from the simplest set that passed the one before, for example
`--base simple+gait+motors` or `--base all-form-arm_effort`. Sets: `core`
(`track_bike_speed`, `failure`, and for Steer `track_bike_turn_rate`: never removed), `task`
(`on_line` for Form, `saddle_load`, `action_rate_l2`), `simple` (core + task), `all`, and the
groups `gait`, `posture`, `balance`, `motors`, `form`, `stride` as in the tables above. Term names work
too. Each task uses only the terms it has, so the Steer task's `all` has 21 terms as well.

**Passing** is fixed gates on the final evaluation, on every seed:

| Gate | Limit |
|---|---|
| Episodes without a fall, at every speed | at least 95% |
| Mean speed error while moving | at most 30% of the command |
| Bike speed when told to sit still | at most 0.05 m/s |
| Distance from the line, straight rows | at most 0.3 m |
| Mean yaw rate, turning rows | within 30% of the commanded turn rate |
| Time above 90% of a motor's torque limit | at most 2% (the robot stops at 90% for 0.5 s) |
| Time with both feet off the floor | at most 10% |
| Time touching the bike outside the saddle | at most 5% |

`collect` ranks the configurations: passing on every seed first, then fewest active terms,
then tracking (`quality`: 1 - error / command, averaged over the moving rows; a turning row
averages its speed and turn-rate scores). It
writes `results.md` and `results.json` next to the manifest in `logs/laai_push/sweeps/<sweep>/`.
The table also gives each configuration's step length and steps per second, averaged over the
moving rows and the seeds. They do not affect the ranking: they show the gait, for example
whether a reward change gives longer steps (runs evaluated before step length was measured
show "-").

The gates matter. Re-evaluated on CPU (16 worlds, 2026-11-26), the archived Simple run tracks
the speed (error 0.05-0.07 m/s) but spends all of its moving time above 90% of a torque
limit and has both feet off the floor 39-45% of it. Shaped passes every gate. The Form sweep
only tests the straight line; run the stages again with `--task LAAI-K1-Push-Puky-Steer` to
check whether its result carries over to steering.

## Commands

[docs/commands.md](../../docs/commands.md#train-the-bike-walking-tasks).

## Runs

The final checkpoints are available below. The original checkpoints and `evaluation.json`
are in the listed Hex run directories, relative to the training checkout.

| Task | Final checkpoint | Hex job | Hex run directory |
|---|---|---:|---|
| Simple | [model_2999.pt](runs/simple/model_2999.pt) | 56366 | `logs/laai_push/2026-11-24_17-07-08_simple` |
| Shaped | [model_2999.pt](runs/shaped/model_2999.pt) | 56367 | `logs/laai_push/2026-11-24_17-33-56_shaped` |
