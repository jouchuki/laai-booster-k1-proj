# Walk the bike in a straight line: simple versus shaped rewards

Both policies completed training and simulation evaluation on Hex on 2026-11-24
([results](#runs)). Robot testing is pending. `LAAI-K1-Push-Puky-Simple-Symmetric` and
`LAAI-K1-Push-Puky-Simple-Weight-On-Saddle` and `LAAI-K1-Push-Puky-Simple-Mirror` (added
2026-11-26) have not been trained yet.

The K1 sits on the unsupported Puky (the free bike of [sit_free](../sit_free/README.md)) and
pushes it along with its feet at a commanded forward speed, on the line it started on. Six
tasks train on exactly the same scene and command, and differ only in their rewards or, for
Mirror, in how PPO uses its samples; a seventh (Steer) also commands a turn rate:

| Task | Rewards |
|---|---|
| `LAAI-K1-Push-Puky-Simple` | 5 terms: only the task |
| `LAAI-K1-Push-Puky-Shaped` | The same 5, plus 10 terms for the gait, the posture and the motor load |
| `LAAI-K1-Push-Puky-Simple-Symmetric` | Built on Simple: the same 5, plus 1 term, both feet on the floor for similar shares of time |
| `LAAI-K1-Push-Puky-Simple-Weight-On-Saddle` | Built on Simple: the same 5, with the saddle reward full only from 75% of the body weight on the saddle (Simple: 50%) |
| `LAAI-K1-Push-Puky-Simple-Mirror` | Built on Simple: the same 5 rewards; PPO also trains on the left-right mirror image of every sample |
| `LAAI-K1-Push-Puky-Form` | The shaped 15, plus 4 terms for the riding form (not trained yet) |
| `LAAI-K1-Push-Puky-Steer` | The form 19, with `on_line` swapped for turn-rate tracking; the command also carries a turn rate ([Steering](#steering); not trained yet) |

| File | What |
|---|---|
| `task.py` | All seven mjlab tasks |
| `david.py` | David's tasks: higher speeds, the lift button, riding on from a glide |
| `glide.py` | Glide only: start rolling, feet up, coast as far as possible |
| `symmetry.py` | Left-right mirror of the observations and actions (Simple-Mirror) |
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

**Simple-Symmetric** is the simple task plus one term, because the simple policy
(`2026-11-24_17-07-08_simple`) pushed with one foot, on its toes, and held the other leg up:

| Term | Weight | What it rewards |
|---|---|---|
| `foot_balance` | +1.0 | exp(-((left share - right share) / 0.3)^2), each foot's share of time on the floor averaged over about 2 s |

One foot held up while the other pushes earns about 0. Alternating steps at one per second earn
about 0.85; both feet down earns 1, so sitting still costs nothing. The term does not ask for
a particular gait (pushing off with both feet together also earns 1) and does not address
tiptoeing.

**Simple-Weight-On-Saddle** is the simple task with one setting changed: `saddle_load` pays in
full only from 75% of the body weight resting vertically on the saddle, instead of 50%. Same
weight (+1.0); below the target it falls linearly to 0 with no weight on the saddle. The
simple run already rested 0.80 of its weight on the saddle in training (0.87 in the final
evaluation), so this tests whether a stricter target changes the gait, not whether the robot
sits down.

**Simple-Mirror** keeps the simple rewards and changes the training instead: rsl_rl's symmetry
extension (Mittal et al., "Symmetry Considerations for Learning Task Symmetric Robot Policies",
ICRA 2024) adds the left-right mirror image of every sample to each PPO mini-batch, so the policy
and the critic learn that a situation and its mirror image call for mirrored actions. Unlike
`foot_balance`, it adds no reward term. The mirror (`symmetry.py`) swaps left and right joints,
flips the sign of roll and yaw joints and of every sideways quantity (sideways velocity,
roll and yaw rates, the sideways gravity component, the line offset and heading), and swaps the
feet contacts. Joint positions and actions are mirrored as deviations from each side's seated
pose: the legs' seated pose is exactly symmetric, the arms' differs by up to 0.18 rad because
the hands are welded to the scanned grips, and the bike scan need not be exactly symmetric, so
the mirrored situations are close to, not exactly, physically mirrored. `Loss/symmetry` in the
training logs measures how far the policy is from symmetric (it is logged, not trained on).

**Form** adds to the shaped terms (2026-11-26; untested in training):

| Term | Weight | What it targets |
|---|---|---|
| `trunk_to_bike` | +1.0 | exp(-(yaw / 0.15 rad)^2 - (pitch / 0.25 rad)^2), the trunk's forward axis in the bike's frame against the seated one: facing along the bike, pitched as seated. Roll is left to `trunk_orientation`, because leaning the trunk against the bike's lean is how a rider balances |
| `leg_band` | -0.5 | Each knee 0-4 cm and each foot 0-8 cm outward of its hip, across the bike (seated: 1.3 and 3.4 cm). Free inside the band; squared distance outside it, per 2 cm. Inward risks hitting the bike; wider is splayed |
| `bike_collision` | -1.0 | Any contact between the robot and the bike outside the saddle (1 per step), plus the force as a share of the body weight (at most 1 more). Holding the bar is free: the forearm-fork contacts are excluded because the hands are welded to the grips. A side effect is that the forearms touching the fork elsewhere is not seen either |
| `step_symmetry` | +0.5 | Left and right steps alike and half a step apart, while moving: compares each foot's latest step (air time, mean floor force during stance, range of the hip, knee and ankle pitch over the swing) and when each foot lands as a share of its step period after the other foot's landing (0.5 = alternating). 0 until both feet have stepped within the last 2 s, so a still or one-footed robot earns nothing |

The symmetry term compares whole steps, not instantaneous states, because one foot pushing
harder at a given moment is often the correct balancing move. Mirroring the samples in PPO
(rsl_rl's `symmetry` extension) is the other way to encourage this; Simple-Mirror tests it
on the simple rewards.

**David-8-Terms-Fast, David-8-Terms-Lift-Button, David-Shaped-Fast-Lift-Button** (`david.py`, 2026-12-03; untested in training)
go faster, and two of them have a lift button: one press takes both feet off the floor for a
set time, after which the robot pushes on.

| Task | Rewards | Commanded speeds (m/s) | Button |
|---|---|---|---|
| `LAAI-K1-Push-Puky-David-8-Terms-Fast` | 8 terms | 0.15-0.6, to 1.0 at iteration 1000, to 1.5 at 2000 | no |
| `LAAI-K1-Push-Puky-David-8-Terms-Lift-Button` | The same 8 | 0.15-0.6, to 1.0 at iteration 1000 | yes |
| `LAAI-K1-Push-Puky-David-Shaped-Fast-Lift-Button` | The Shaped task's 15, two of them changed | As David-8-Terms-Fast | yes |

All three train for 4,000 iterations. The two changed terms, in all three tasks:

| Term | Weight | Change |
|---|---|---|
| `track_bike_speed` | +2.0 | The tolerance is 20% of the command (at least 0.15 m/s), on the speed averaged over about 1 s, so pushing off and coasting is not punished. While the button is on, the bike coasts and the term pays for lifted feet instead: the lower foot's sole height over 5 cm (at most 1), and 0 while a foot touches the floor |
| `both_feet_off` | -1.0 | In full up to a 0.6 m/s command, fading to nothing at 1.0 m/s (at riding speed both feet are off the floor between pushes), and off while the button is on |

The 8 terms are the simple ones with these two changes, plus the Shaped task's `posture` and:

| Term | Weight | What it targets |
|---|---|---|
| `effort` | -0.5 | Sum of (torque / limit)^2 over all motors, the arm motors counted 4 times: motor heat grows with the torque squared, and the arms got hot on the robot. It stands in for `torque_near_limit` and `arm_effort` |

The button is a 0/1 flag in the command's sideways-speed value, which is otherwise always
zero, so the actor keeps its 690 inputs. In training the flag comes on at random (about a
quarter of the time, for 0.5-2 s) while the commanded speed is at least 0.5 m/s; below that a
press does nothing, because a bike that slow cannot be balanced with the feet up. A lift also
ends when the command drops below 0.5 m/s. When watching (`scripts/play.py`, native viewer), L
holds the button until the next L. The 0.5 m/s, the fade speeds and the effort weights are starting
values, not measured.

Their final evaluation uses each task's own speeds (0, 0.4, 0.8, 1.2, 1.5 m/s; David-8-Terms-Lift-Button: 0,
0.4, 0.8, 1.0) and adds rows with one press at 5 s for 2 s (tags such as `1mps_lift`):
`lift_feet_off_share` and `lift_lower_foot_height_cm` during the press, and
`speed_error_after_lift_mps` from 1 s after it. The left-right mirror of `symmetry.py` does not
know the flag, so these tasks do not combine with mirrored training yet.

**First runs (2026-12-03, one seed, 4,000 iterations; `logs/laai_push/2026-12-03_*david*`):**

- `david-8-terms-fast-run1`: rides at every evaluated speed up to 1.5 m/s (speed error 0.04-0.10
  m/s, no falls), with both feet off the floor 57-69% of the time from 1.2 m/s. Feet 10-15 cm
  outward of the hips while moving (seated: 3.4 cm); a motor reaches its limit at 1.5 m/s.
- `david-8-terms-lift-button-run1`: learned to push up to 1.0 m/s by iteration 2000, then lost
  it: at the end it sits still on every command of 0.8 m/s or more (it pushes at 0.4 m/s).
  Likely cause, not verified: the lift reward pays for raised feet whether or not the bike
  moves, and lifts only come at commands of 0.5 m/s or more.
- `david-shaped-fast-lift-button-run1`: rides at every speed up to 1.5 m/s. **It ignores the
  lift button in practice.** At 1.0 m/s it already has both feet off the floor about 76% of the
  time between pushes, with the legs cycling. When the button is pressed it keeps the same leg
  motion, only without touching the floor (feet 5-20 cm up instead of 3-12 cm), so the press is
  hard to see; the evaluation's 91-95% feet-off share during a press is met that way. The lift
  term asks only for the lower foot 5 cm up and no contact, not for still or tucked legs.

**Second set** (2026-12-04; untested in training): faster, and a stricter lift ("Lift-Hold"),
because the first Shaped run met the lift with its legs still swinging.

| Task | Rewards | Top speed | Iterations | Button |
|---|---|---|---|---|
| `LAAI-K1-Push-Puky-David-8-Terms-Up-To-2-5mps` | The 8 terms | 2.5 m/s | 5,000 | no |
| `LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Hold` | The Shaped task's 15 | 2.5 m/s | 5,000 | yes |
| `LAAI-K1-Push-Puky-David-Elena-18-Terms-Up-To-2-5mps-Lift-Hold` | The Form task's without `step_symmetry` (18: the base of Elena's weight sweep) | 2.5 m/s | 5,000 | yes |

The speed range starts at 0.15-0.6 m/s and its top rises by 0.5 m/s every 1,000 iterations (1.0,
1.5, 2.0, 2.5), with 1,000 iterations at the top speed. `track_bike_speed` and
`both_feet_off` are as in the first set, except that with Lift-Hold the lift pays the product of
three shares, so all three are needed:

| Share | Full from |
|---|---|
| Feet up | The lower foot's sole 10 cm above the floor, and no foot touching it |
| Legs still | Leg joint speed (root mean square of the 12) well below 1 rad/s: exp(-(speed / 1 rad/s)^2) |
| Bike rolling | The bike at half the commanded speed or more (so sitting still with the feet up earns nothing) |

With Lift-Hold the lift lasts as long as the button is held: training lifts last 0.5 to 5 s
(about a quarter of the time). The bike slows while it coasts, so a lift held much longer than
that is untrained. In the viewer, L holds the button and the next L lets it go (in every task
with the button; the viewer reports presses only, not releases).

Two more tasks change one thing each in the Shaped Lift-Hold task (same speeds, iterations and
evaluation):

| Task | Change |
|---|---|
| `LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Tucked-Pose` | The lift pays for a set leg pose instead of for raised, still legs: knees up and feet tucked under the body (hips 0.6 rad more flexed than seated, knees 0.9 rad more bent, ankles -0.2 rad; by kinematics the soles are 12 cm up and within 6 deg of level). exp(-mean((joint error / 0.2 rad)^2)) over the 12 leg joints, times no foot on the floor, times the bike rolling as above |
| `LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Rolling-Start` | Half of the moving episodes start at the commanded speed (robot, bike and wheels), so the higher speeds and lifting at them get more practice. Watching and the evaluation always start from rest |

Whether the K1 can push the bike to 2.5 m/s is not known: nothing above 1.5 m/s has been
trained. Their evaluation runs 15 s episodes, measured after the first 5 s, with the button held
from 8 s for 4 s, at 0, 0.5, 1.0, 1.5, 2.0 and 2.5 m/s, and presses at 1.0, 2.0 and 2.5 m/s.

Every push evaluation now also reports `arm_torque_ratio_mean` and `arm_torque_ratio_max` (the
8 shoulder and elbow motors' torque as a share of the limit; the arms got hot on the robot) and
`leg_joint_speed_rad_s`; a press row adds `lift_leg_joint_speed_rad_s` and
`lift_bike_speed_mps`. The David tasks log the first and third in training too
(`Episode_Metrics/arm_torque_ratio`, `leg_joint_speed_rad_s`).

**Third set (trained 2026-12-04): glide and ride as two policies.** What the
second set's runs showed (`logs/laai_push/2026-12-04_*`):

- Every run lost its riding when the speed range went past 1.5 m/s at iteration 3,000: at the end
  they sit still or creep on commands of 1.0 m/s or more. The iteration-2,900 checkpoints ride.
- No run learned the Lift-Hold or the pose lift: during a press the feet were 2-5 cm up and the
  legs still cycled. The first Shaped run's simpler lift (8-10 cm, legs cycling) stayed the best.
- Rolling starts kept riding at speed alive: with them the Shaped Lift-Hold run rode to 1.5 m/s
  at iteration 2,900, without them only to 0.8 m/s.
- The bike does not balance itself: rolling with the legs tucked and no steering, it falls
  within 1.1-1.5 s at any speed from 1.0 to 2.5 m/s. It also slows by about 0.4 m/s every second
  with free wheels, and by 0.9 with 0.6 Nm of wheel friction (measured 0.2-0.6 s after the
  start, upright), so a glide from 1.5 m/s is over within 2-4 s.

So the glide is trained alone (`glide.py`), as a second policy to switch to while riding, and
the ride policy learns to catch a glide.

Glide tasks: every episode starts rolling at 0.8-2.0 m/s with the button held, a foot on the
floor ends it after a 1 s grace period (so does slowing below 0.3 m/s), and the reward is the
metres coasted with the feet up, the leg pose, still legs, and the Shaped task's balance and
motor terms. 3,000 iterations. Their evaluation starts seated and rolling at 1.0, 1.5 and
2.0 m/s with 0.3 Nm of wheel friction and reports `distance_m`, `glided_m`, `longest_glide_m`
and how the episodes ended.

| Task (`LAAI-K1-Push-Puky-David-Glide-...`) | Against the base |
|---|---|
| `Tucked` | The base: legs in the tucked pose; half of the episodes start already tucked, half seated |
| `Tucked-Start-Tucked` | Every episode starts tucked: only balance |
| `Still-Legs` | No set pose: feet 10 cm up and legs still; every start seated |
| `Legs-Forward` | Legs stretched forward instead of tucked |
| `Tucked-Touch-Penalty` | A touch costs a penalty instead of ending the episode |
| `Tucked-Up-To-2-5mps` | Starts at up to 2.5 m/s |

Ride tasks, up to 1.5 m/s in 4,000 iterations (`david.py`): half of the moving episodes start
rolling at the commanded speed.

| Task | Rewards | Lift |
|---|---|---|
| `LAAI-K1-Push-Puky-David-Shaped-1-5mps-Ride-Catch` | Shaped's 15 | None; half of the rolling starts begin with the feet tucked up, to be caught |
| `LAAI-K1-Push-Puky-David-Elena-18-1-5mps-Ride-Catch` | Form's without `step_symmetry` | As above |
| `LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift` | Shaped's 15 | One policy with the button: raised feet earn 40% of the lift, still legs the rest |
| `LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift-Finetune` | As above | The same from 0.15-1.5 m/s at once, 2,000 iterations, to continue from a checkpoint |

**Fourth set (2026-12-05; untested in training): a glide that coasts, and the static lift
catching a glide.** What the third set's runs showed (`logs/laai_push/2026-12-0[45]_*glide*`,
`*ride-catch*`, `*static-lift*`; videos in `logs/laai_push/videos/compare/2026-12-05_*`):

- Six of the seven glide runs did not coast. With the feet 11 cm up for all 20 s of the
  evaluation they kept the bike at about 1.5 m/s (in the video, from 1.5 up to 2.4 m/s) and
  travelled about 30 m, by swinging the handlebar about +-25 deg at about 1 Hz, like a plasma
  car: steering speed 4.2 rad/s rms, against 0.9-1.3 rad/s for the riding policies' balance.
  Only `Still-Legs` coasted, 6-7 m before it rolled out (after a kick off the floor in the
  grace period: 1.5 m/s gained in the first second).
- `Static-Lift` gave the lift asked for: feet off the floor 88% of a 4 s press, 9.4 cm up,
  the bike slowing (from 1.5 to 0.6 m/s), and the speed command met within 0.1 m/s after it.
  `Static-Lift-Finetune` (from the first Shaped lift run) lifted less and nearly stopped.
- The ride-catch runs caught a glide from 1.5 m/s and rode on, but never saw the button: a
  press makes them fall within a second.

Glide tasks, second set: the base `Tucked-No-Steer-Push` is `Tucked` with a penalty of 0.1 on
the steering speed squared (the 4.2 rad/s swing costs 1.8 per second, more than the 1.5 the
glide earns; balance at 1 rad/s costs 0.1) and the episode ending once the bike is 0.2 m/s
faster than at the end of the grace period. The first `Tucked` policy, run in this task, ends
in 88% of the episodes after about 3.5 s; the first `Still-Legs` policy rolls out in 94%.
The evaluation adds `steer_rate_rms_rad_s`, `max_speed_gain_mps` (over the start speed) and
`sped_up_fraction`.

| Task (`LAAI-K1-Push-Puky-David-Glide-...`) | Against the base |
|---|---|
| `Tucked-No-Steer-Push` | The base |
| `Still-Legs-No-Steer-Push` | No set pose, as `Still-Legs` |
| `Legs-Forward-No-Steer-Push` | Legs stretched forward |
| `Tucked-No-Steer-Push-Soft` | A third of the steering penalty (0.03) |
| `Tucked-Steer-Penalty` | The steering penalty alone |
| `Tucked-No-Speed-Gain` | The speed-gain end alone |

Ride tasks, fourth set (`david.py`): `Static-Lift` where half of the rolling starts begin with
the legs tucked, as in the ride-catch tasks, so one policy rides, lifts on the button and picks
the ride up from a glide.

| Task (`LAAI-K1-Push-Puky-David-Shaped-1-5mps-...`) | Against `Static-Lift` |
|---|---|
| `Static-Lift-Catch` | Tucked rolling starts; 4,000 iterations |
| `Static-Catch-Finetune` | The same from 0.15-1.5 m/s at once, 2,000 iterations, from the `Static-Lift` run's last checkpoint |
| `Static-Lift-Catch-Steer` | `Static-Lift-Catch` with the glide's steering penalty |

Not used in any task: `alive`, `joint_acc_l2`, `joint_torques_l2`, `bike_tilt_rate` (they
added little in the free-bike runs) and a swing-foot clearance term (mjlab's needs a terrain
height sensor this scene does not have; a dragging foot is already penalized as slip).

## Comparing the tasks

Their returns are not comparable: the reward sums differ. Compare the task metrics all seven
log (`Episode_Metrics/*`) and the final evaluation.

| Metric | Meaning |
|---|---|
| `speed_error_m_s`, `bike_speed_m_s`, `bike_distance_m` | Speed against the command; distance along the line at the end of the episode |
| `lateral_deviation_m`, `heading_error_deg` | Distance from the line and angle to it |
| `saddle_load`, `feet_on_floor`, `both_feet_off`, `foot_slip_m_s` | Seat and gait |
| `left_foot_down`, `right_foot_down` | Each foot's share of time on the floor; far apart means one leg does the work |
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
second, `foot_imbalance` (the gap between the two feet's floor shares, per world, then
averaged) and `step_length_m`, for the policy and for zero actions. Zero actions do not move the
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
| `groups` | All 19 terms; Simple; all minus one group; Simple plus one group (12 configs, 24 runs). `all-no-form` is the Shaped task |
| `terms --base <set>` | Leave-one-out of each term in the base set, except the core |
| `weights --base <set>` | Each term of the base set at 0.5x and 2x (not `failure`) |

Start each stage from the simplest set that passed the one before, for example
`--base simple+gait+motors` or `--base all-form-arm_effort`. Sets: `core`
(`track_bike_speed`, `failure`, and for Steer `track_bike_turn_rate`: never removed), `task`
(`on_line` for Form, `saddle_load`, `action_rate_l2`), `simple` (core + task), `all`, and the
groups `gait`, `posture`, `balance`, `motors`, `form` as in the tables above. Term names work
too. Each task uses only the terms it has, so the Steer task's `all` has 19 terms as well.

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

Results: training numbers are `scripts/run_summary.py` (mean over the last 50 iterations);
the rest is the final evaluation at a 0.4 m/s command (0.2 m/s in brackets). Mean reward is not
comparable between tasks. Details, the 0 m/s results and conclusions are in each run's notes.

| Run | Date | Task | Iterations | Mean reward | Episode length (of 1000) | Speed error (m/s) | Left / right foot on the floor | Both feet off | Torque above 90% of limit | Booster MuJoCo | Robot | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [simple](runs/simple/notes.md) | 2026-11-24 | Simple | 3000 | 50.1 | 986.8 | 0.065 (0.046) | 0.00 / 0.55 (0.00 / 0.61) | 0.45 (0.38) | 100% of the time | Not done | Not done | - |
| [shaped](runs/shaped/notes.md) | 2026-11-24 | Shaped | 3000 | 112 | 997.6 | 0.015 (0.016) | 0.46 / 0.54 (0.51 / 0.48) | 0.01 (0.02) | 0% | Not done | Not done | - |

Both policies reach the commanded speed without falling. The simple one pushes with its right
foot only, holds its left leg in the air and runs a motor above 90% of its torque limit the
whole time, which would trigger the robot's safety stop. The shaped one alternates both feet
at under half of the torque limits.
