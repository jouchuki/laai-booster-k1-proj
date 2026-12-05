"""David's push tasks: higher speeds, and a button that lifts both feet off the floor.

Three tasks on the push scene (experiments/push/task.py), all untested in training:

  * LAAI-K1-Push-Puky-David-8-Terms-Fast: eight reward terms, speeds up to 1.5 m/s.
  * LAAI-K1-Push-Puky-David-8-Terms-Lift-Button: the same eight terms, speeds up to 1.0 m/s, plus the lift
    button.
  * LAAI-K1-Push-Puky-David-Shaped-Fast-Lift-Button: the Shaped task's 15 terms, speeds up to 1.5 m/s, plus
    the lift button. Only the two terms the speed and the button need are changed
    (`track_bike_speed`, `both_feet_off`).

The lift button: one press lifts both feet for a set time, then the robot pushes on. The policy
sees it as a 0/1 flag in the command's unused sideways-speed slot, so the actor keeps the walk
interface (690 inputs). In training the flag comes on at random while the commanded speed is at
least LIFT_MIN_SPEED; below that speed a press does nothing (a bike this slow cannot be balanced
with the feet up).

A second set (2026-12-04, untested in training) goes faster and has a stricter lift, because the
first Shaped run met the lift with its legs still swinging (experiments/push/README.md):

  * LAAI-K1-Push-Puky-David-8-Terms-Up-To-2-5mps: the eight terms, speeds up to 2.5 m/s.
  * LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Hold: the Shaped terms, up to 2.5 m/s.
  * LAAI-K1-Push-Puky-David-Elena-18-Terms-Up-To-2-5mps-Lift-Hold: the Form task's terms without
    `step_symmetry` (the base of Elena's weight sweep), up to 2.5 m/s.

"Lift-Hold": while the button is on, the term pays only with the feet 10 cm up, the legs held
still and the bike still rolling (lift_hold). The lift lasts as long as the button is held:
training lifts last 0.5 to 5 s.

Two more build on the Shaped Lift-Hold task, each changing one thing:

  * LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Tucked-Pose: the lift pays for a set leg
    pose (knees up, feet tucked under the body) instead of for raised, still legs.
  * LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Rolling-Start: half of the moving
    episodes start already rolling at the commanded speed, for more practice at speed.

A third set (2026-12-04, untested in training) uses what the second set showed: every run lost
its riding when the range went past 1.5 m/s, the product of three conditions was never learned
(feet 2-5 cm up, legs still cycling), and starting episodes rolling kept riding at speed alive.

  * LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift: the Shaped terms up to 1.5 m/s, rolling
    starts, and a lift that pays 40% for raised feet and the rest for still legs (lift_static).
  * LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift-Finetune: the same task at 0.15-1.5 m/s
    from the first iteration, to continue from the first Shaped run's checkpoint (which rides at
    1.5 m/s and lifts its feet 8-10 cm, legs cycling) with --agent.init-policy-from.

Two more, which only glide, are in experiments/push/glide.py.

mjlab's velocity terms (feet_air_time, feet_slip, variable_posture) read the command's first two
values as a speed, so the flag adds to it. That changes nothing here: the flag is only set while
the command is already "moving", and the posture tolerances are the same for walking and running.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields

import torch
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from experiments.push import task as push
from experiments.push.runner import PushRunner
from k1bike.robots.k1 import FOOT_SITES

FAST_TASK_ID = "LAAI-K1-Push-Puky-David-8-Terms-Fast"
LIFT_TASK_ID = "LAAI-K1-Push-Puky-David-8-Terms-Lift-Button"
SHAPED_LIFT_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-Fast-Lift-Button"
FAST_2_5_TASK_ID = "LAAI-K1-Push-Puky-David-8-Terms-Up-To-2-5mps"
SHAPED_HOLD_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Hold"
SHAPED_POSE_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Tucked-Pose"
SHAPED_ROLLING_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-Up-To-2-5mps-Lift-Rolling-Start"
STATIC_LIFT_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift"
STATIC_FINETUNE_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift-Finetune"
RIDE_CATCH_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-1-5mps-Ride-Catch"
ELENA_RIDE_CATCH_TASK_ID = "LAAI-K1-Push-Puky-David-Elena-18-1-5mps-Ride-Catch"
ELENA_HOLD_TASK_ID = "LAAI-K1-Push-Puky-David-Elena-18-Terms-Up-To-2-5mps-Lift-Hold"
STATIC_CATCH_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift-Catch"
STATIC_CATCH_FINETUNE_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Catch-Finetune"
STATIC_CATCH_STEER_TASK_ID = "LAAI-K1-Push-Puky-David-Shaped-1-5mps-Static-Lift-Catch-Steer"
MAX_ITERATIONS = 4000  # 1,000 more than the other push tasks: more speed stages

# --- Speeds --------------------------------------------------------------------------------------
# Widened at iterations 1000 and 2000 (24 environment steps per iteration).
FAST_STAGES = [
    {"step": 0, "lin_vel_x": (0.15, 0.6)},
    {"step": 1000 * 24, "lin_vel_x": (0.15, 1.0)},
    {"step": 2000 * 24, "lin_vel_x": (0.15, 1.5)},
]
LIFT_STAGES = FAST_STAGES[:2]
# The second set: 0.5 m/s more every 1,000 iterations, and 1,000 iterations at the top speed.
STAGES_2_5 = FAST_STAGES + [
    {"step": 3000 * 24, "lin_vel_x": (0.15, 2.0)},
    {"step": 4000 * 24, "lin_vel_x": (0.15, 2.5)},
]
# Speed reward: the tolerance grows with the command (never below the push tasks' 0.15 m/s), on
# the speed averaged over a longer time, so pushing off and coasting is not punished.
SPEED_STD_SHARE = 0.2  # of the commanded speed
SPEED_FILTER_S = 1.0
# "At least one foot on the floor" holds in full up to the first speed and not at all from the
# second: at riding speed both feet are off the floor between pushes.
FOOT_RULE_FADE = (0.6, 1.0)  # m/s, commanded

# --- The lift button -----------------------------------------------------------------------------
LIFT_MIN_SPEED = 0.5  # m/s, commanded: below this the button does nothing. A guess, not measured
LIFT_SECONDS = (0.5, 2.0)  # a lift in training lasts this long; a key press lasts the longest
LIFT_RATE = 0.25  # lifts started per second while not lifting: about a quarter of the time up
LIFT_CLEARANCE = 0.05  # m: full reward from this height of the lower foot's sole
LIFT_SLOT = 1  # the command's sideways-speed value, always zero in the push tasks
# Lift-Hold (the second set): the lift pays in full only with all three of these.
HOLD_CLEARANCE = 0.10  # m: the lower foot's sole this high
HOLD_LEG_SPEED = 1.0  # rad/s: leg joints (root mean square) well below this; at it, 37% is left
# Held as long as the button: training lifts last up to 5 s, about a quarter of the time.
HOLD_LIFT_SECONDS = (0.5, 5.0)
HOLD_LIFT_RATE = 0.12
HOLD_ROLLING_SHARE = 0.5
# Static lift (the third set): raised feet earn STATIC_BASE of the lift, still legs the rest.
STATIC_LEG_SPEED = 0.5  # rad/s: leg joints (root mean square) at this speed leave 37% of it
STATIC_BASE = 0.4
# Lift-Tucked-Pose: the leg pose to hold during a lift, as changes from the seated pose (rad).
# Knees up and feet tucked under the body: by kinematics the soles are 12 cm above the floor
# and within 6 deg of level, 2 cm outward of the hips. The other leg joints stay as seated.
LIFT_POSE = {"hip_pitch": -0.6, "knee_pitch": 0.9, "ankle_pitch": -0.2}
LIFT_POSE_STD = 0.2  # rad: every leg joint this far off leaves 37%
# Rolling start: the share of moving episodes that begin at the commanded speed.
ROLLING_START_SHARE = 0.5
WHEEL_RADIUS = 0.11  # m, the bike's wheel collision geoms  # the bike at this share of the commanded speed or more

# --- Effort (the eight-term tasks) ---------------------------------------------------------------
# Sum of (torque / limit)^2 over all motors, the arms counted ARM_EFFORT_WEIGHT times: motor
# heat grows with the torque squared, and the arms got hot on the robot. Starting values.
EFFORT_WEIGHT = -0.5
ARM_EFFORT_WEIGHT = 4.0

# --- Evaluation ----------------------------------------------------------------------------------
EVAL_LIFT_START_S = 5.0
EVAL_LIFT_SECONDS = 2.0
EVAL_AFTER_LIFT_S = 1.0  # the speed error "after the lift" is measured from this long after it


class LiftCommand(UniformVelocityCommand):
    """mjlab's velocity command, with a lift flag (0 or 1) in the sideways-speed slot."""

    cfg: LiftCommandCfg

    def __init__(self, cfg: LiftCommandCfg, env):
        super().__init__(cfg, env)
        self.lift_left = torch.zeros(self.num_envs, device=self.device)  # s of lift remaining
        # Watching with a speed held from the keyboard (scripts/play.py): the lift is allowed
        # by that speed, not by the resampled one.
        self.held_speed: float | None = None

    def _start_rolling(self, env_ids: torch.Tensor) -> None:
        """Some of these freshly reset worlds begin at their commanded speed: robot, bike and
        wheels. Every episode starts heading along the world's x axis."""
        moving = env_ids[~self.is_standing_env[env_ids]]
        chosen = moving[torch.rand(len(moving), device=self.device) < self.cfg.rolling_start_share]
        if len(chosen) == 0:
            return
        speed = self.vel_command_b[chosen, 0]
        if self.held_speed is not None:  # watching at a speed held from the keyboard
            speed = torch.full_like(speed, self.held_speed)
        velocity = torch.zeros(len(chosen), 6, device=self.device)
        velocity[:, 0] = speed
        bike = self._env.scene["bike"]
        self.robot.write_root_link_velocity_to_sim(velocity, env_ids=chosen)
        bike.write_root_link_velocity_to_sim(velocity, env_ids=chosen)
        wheels = bike.find_joints(("front_wheel", "rear_wheel"))[0]
        spin = (speed / WHEEL_RADIUS).unsqueeze(-1).expand(-1, len(wheels))
        bike.write_joint_velocity_to_sim(spin, joint_ids=wheels, env_ids=chosen)
        # Some of the rolling worlds start with the legs already in the lifted pose.
        if self.cfg.start_pose and self.cfg.start_pose_share > 0.0:
            posed = chosen[torch.rand(len(chosen), device=self.device) < self.cfg.start_pose_share]
            if len(posed) > 0:
                ids, target = leg_pose_target(self._env, self.cfg.start_pose)
                self.robot.write_joint_position_to_sim(target[posed], joint_ids=ids, env_ids=posed)

    def hold_lift(self, on: bool) -> None:
        """The button held down (`on`) or let go: the lift lasts until it is let go, in every
        world whose commanded speed allows it."""
        if on:
            self.start_lift(float("inf"))
        else:
            self.lift_left[:] = 0.0

    def start_lift(self, seconds: float | None = None) -> None:
        """The button: lift for `seconds` (default: the longest trained) in every world whose
        commanded speed allows it."""
        seconds = self.cfg.lift_seconds[1] if seconds is None else seconds
        allowed = self.vel_command_b[:, 0] >= self.cfg.lift_min_speed
        self.lift_left = torch.where(allowed, seconds, self.lift_left)

    def write_lift_flag(self) -> None:
        """End lifts the commanded speed no longer allows, then write the flag."""
        self.lift_left[self.vel_command_b[:, 0] < self.cfg.lift_min_speed] = 0.0
        self.vel_command_b[:, LIFT_SLOT] = (self.lift_left > 0.0).float()

    def reset(self, env_ids) -> dict[str, float]:
        self.lift_left[env_ids] = 0.0
        extras = super().reset(env_ids)
        if self.cfg.rolling_start_share > 0.0:
            self._start_rolling(env_ids)
        if self.cfg.always_lift:
            self.lift_left[env_ids] = float("inf")
        return extras

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        super()._update_command(env_ids)
        if self.held_speed is not None:
            self.vel_command_b[:, 0] = self.held_speed
            self.vel_command_b[:, 2] = 0.0
        if env_ids is None:  # the per-step update: timers run, new lifts start at random
            dt = self._env.step_dt
            resting = self.lift_left <= 0.0
            self.lift_left = (self.lift_left - dt).clamp(min=0.0)
            if self.cfg.lift_rate > 0.0:
                start = resting & (torch.rand_like(self.lift_left) < self.cfg.lift_rate * dt)
                seconds = torch.empty_like(self.lift_left).uniform_(*self.cfg.lift_seconds)
                self.lift_left = torch.where(start, seconds, self.lift_left)
        self.write_lift_flag()


@dataclass(kw_only=True)
class LiftCommandCfg(UniformVelocityCommandCfg):
    lift_min_speed: float = LIFT_MIN_SPEED
    lift_seconds: tuple[float, float] = LIFT_SECONDS
    lift_rate: float = LIFT_RATE  # 0: lifts only through start_lift (watching, evaluation)
    rolling_start_share: float = 0.0  # of moving episodes that begin at the commanded speed
    always_lift: bool = False  # the button is held for the whole episode (the glide tasks)
    # Of the rolling starts, the share that begin with the legs in this pose (changes from the
    # seated pose per leg pitch joint, as LIFT_POSE): gliding already, feet off the floor.
    start_pose: dict | None = None
    start_pose_share: float = 0.0

    def build(self, env) -> LiftCommand:
        return LiftCommand(self, env)


def lifting(env) -> torch.Tensor:
    """Whether the lift flag is on; never in a task without the button."""
    return env.command_manager.get_command(push.COMMAND)[:, LIFT_SLOT] > 0.5


def steer_rate(env) -> torch.Tensor:
    """The bike's steering speed (rad/s). Balancing while riding takes about 1 rad/s rms; the
    first glide policies swung the handlebar at 4 rad/s to drive the bike forward."""
    bike = env.scene["bike"]
    return bike.data.joint_vel[:, bike.joint_names.index("steer")].abs()


def steer_rate_l2(env) -> torch.Tensor:
    return steer_rate(env).square()


def foot_height(env) -> torch.Tensor:
    """Height of each foot's sole centre above the floor (m), [worlds, left and right]."""
    robot = env.scene["robot"]
    ids = getattr(env, "_laai_foot_site_ids", None)
    if ids is None:
        ids = env._laai_foot_site_ids = robot.find_sites(FOOT_SITES)[0]
    return robot.data.site_pos_w[:, ids, 2] - env.scene.env_origins[:, 2:3]


def lift_clearance(env, target: float) -> torch.Tensor:
    """0 to 1: the lower foot's height as a share of `target`; 0 while any foot touches the
    floor (a tilted foot can touch with its sole centre in the air)."""
    height = foot_height(env).min(-1).values
    clear = (~push._feet_down(env).any(-1)).float()
    return (height / target).clamp(0.0, 1.0) * clear


def lift_hold(env, clearance: float, leg_speed: float, rolling_share: float) -> torch.Tensor:
    """0 to 1, the product of three: the lower foot `clearance` up and no foot on the floor
    (lift_clearance), the legs held still (exp(-(leg joint speed / `leg_speed`)^2)), and the
    bike rolling at `rolling_share` of the commanded speed or more (less in proportion)."""
    still = torch.exp(-torch.square(push.leg_joint_speed(env) / leg_speed))
    wanted = (rolling_share * push.speed_command(env).abs()).clamp(min=1e-3)
    rolling = (push.bike_speed(env) / wanted).clamp(0.0, 1.0)
    return lift_clearance(env, clearance) * still * rolling


def leg_pose_target(env, pose: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The 12 leg joints' ids and their angles in `pose` (changes from the seated pose, by part
    of the joint name), [worlds, 12]. Cached per pose."""
    cache = env.__dict__.setdefault("_laai_leg_pose_targets", {})
    key = tuple(sorted(pose.items()))
    if key not in cache:
        robot = env.scene["robot"]
        ids = robot.find_joints(r".*(hip|knee|ankle).*")[0]
        target = robot.data.default_joint_pos[:, ids].clone()
        names = [robot.joint_names[i] for i in ids]
        for part, change in pose.items():
            target[:, [i for i, name in enumerate(names) if part in name]] += change
        cache[key] = (torch.tensor(ids, device=env.device), target)
    return cache[key]


def leg_pose_match(env, pose: dict, std: float) -> torch.Tensor:
    """0 to 1: exp(-mean((joint error / `std`)^2)) over the 12 leg joints against `pose`."""
    ids, target = leg_pose_target(env, pose)
    error = env.scene["robot"].data.joint_pos[:, ids] - target
    return torch.exp(-torch.square(error / std).mean(-1))


def lift_static(env, clearance: float, leg_speed: float, base: float) -> torch.Tensor:
    """0 to 1: lift_clearance (the lower foot `clearance` up, no foot on the floor) times
    (`base` + the rest for still legs: exp(-(leg joint speed / `leg_speed`)^2)). Raised feet
    alone already earn `base`, so the lift can be found first and the stillness after."""
    still = torch.exp(-torch.square(push.leg_joint_speed(env) / leg_speed))
    return lift_clearance(env, clearance) * (base + (1.0 - base) * still)


def lift_pose(env, std: float, rolling_share: float) -> torch.Tensor:
    """0 to 1, the product of three: the leg joints at the lift pose (seated plus LIFT_POSE;
    exp(-mean((error / `std`)^2)) over the 12), no foot on the floor, and the bike rolling at
    `rolling_share` of the commanded speed or more."""
    posed = leg_pose_match(env, LIFT_POSE, std)
    clear = (~push._feet_down(env).any(-1)).float()
    wanted = (rolling_share * push.speed_command(env).abs()).clamp(min=1e-3)
    return posed * clear * (push.bike_speed(env) / wanted).clamp(0.0, 1.0)


class track_speed_or_lift:
    """Button off: exp(-((command - bike speed) / std)^2) on the speed averaged over about `tau`
    s, where std is `std_share` of the command and at least `std`. Button on: the bike coasts,
    so the speed does not count and the term pays for both feet off the floor: lift_clearance,
    or with `hold` (leg_speed, rolling_share) the stricter lift_hold, or with `pose` (std,
    rolling_share) the set leg pose of lift_pose.
    """

    def __init__(self, cfg: RewardTermCfg, env):
        self.filtered = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        self.filtered[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env,
        std: float,
        std_share: float,
        tau: float,
        clearance: float,
        hold: tuple[float, float] | None = None,
        pose: tuple[float, float] | None = None,
        static: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        self.filtered += min(1.0, env.step_dt / tau) * (push.bike_speed(env) - self.filtered)
        command = push.speed_command(env)
        tolerance = (std_share * command.abs()).clamp(min=std)
        tracking = torch.exp(-torch.square((command - self.filtered) / tolerance))
        if static is not None:
            lifted = lift_static(env, clearance, *static)
        elif pose is not None:
            lifted = lift_pose(env, *pose)
        elif hold is None:
            lifted = lift_clearance(env, clearance)
        else:
            lifted = lift_hold(env, clearance, *hold)
        return torch.where(lifting(env), lifted, tracking)


def foot_rule_strength(env, fade: tuple[float, float]) -> torch.Tensor:
    """1 up to the first commanded speed, falling to 0 at the second; 0 during a lift."""
    slow, fast = fade
    strength = ((fast - push.speed_command(env).abs()) / (fast - slow)).clamp(0.0, 1.0)
    return strength * (~lifting(env)).float()


def both_feet_off_when_slow(env, fade: tuple[float, float]) -> torch.Tensor:
    """Both feet in the air, counted in full at low commanded speeds only (foot_rule_strength)."""
    return push.both_feet_off(env) * foot_rule_strength(env, fade)


def effort(env, arm_weight: float) -> torch.Tensor:
    """Sum over the motors of (torque / limit)^2, the arm motors counted `arm_weight` times."""
    weights = getattr(env, "_laai_effort_weights", None)
    if weights is None:
        names = env.scene["robot"].actuator_names
        arm = [("shoulder" in name or "elbow" in name) for name in names]
        weights = torch.where(torch.tensor(arm, device=env.device), arm_weight, 1.0)
        env._laai_effort_weights = weights
    return (push.torque_ratio(env).square() * weights).sum(-1)


def _speed_and_feet(
    hold: bool = False, pose: bool = False, static: bool = False
) -> dict[str, RewardTermCfg]:
    """The two terms the higher speeds and the button change, in every David task. `hold`: the
    stricter lift of the second set."""
    lift = {"clearance": LIFT_CLEARANCE}
    if hold:
        lift = {"clearance": HOLD_CLEARANCE, "hold": (HOLD_LEG_SPEED, HOLD_ROLLING_SHARE)}
    if pose:
        lift = {"clearance": HOLD_CLEARANCE, "pose": (LIFT_POSE_STD, HOLD_ROLLING_SHARE)}
    if static:
        lift = {"clearance": HOLD_CLEARANCE, "static": (STATIC_LEG_SPEED, STATIC_BASE)}
    return {
        "track_bike_speed": RewardTermCfg(
            func=track_speed_or_lift,
            weight=2.0,
            params={
                "std": push.SPEED_STD,
                "std_share": SPEED_STD_SHARE,
                "tau": SPEED_FILTER_S,
                **lift,
            },
        ),
        "both_feet_off": RewardTermCfg(
            func=both_feet_off_when_slow, weight=-1.0, params={"fade": FOOT_RULE_FADE}
        ),
    }


def eight_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The simple rewards plus the foot rule, the Shaped task's posture term and effort."""
    return {
        **push.simple_rewards(control_dt),
        **_speed_and_feet(),
        "posture": push.shaped_rewards(control_dt)["posture"],
        "effort": RewardTermCfg(
            func=effort, weight=EFFORT_WEIGHT, params={"arm_weight": ARM_EFFORT_WEIGHT}
        ),
    }


def shaped_lift_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The Shaped task's 15 terms, with only the speed and both-feet-off terms replaced."""
    return {**push.shaped_rewards(control_dt), **_speed_and_feet()}


def shaped_hold_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """As shaped_lift_rewards, with the stricter lift."""
    return {**push.shaped_rewards(control_dt), **_speed_and_feet(hold=True)}


def shaped_pose_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """As shaped_lift_rewards, with the lift paid for the tucked leg pose."""
    return {**push.shaped_rewards(control_dt), **_speed_and_feet(pose=True)}


def shaped_static_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """As shaped_lift_rewards, with the lift paid for raised feet and, mostly, still legs."""
    return {**push.shaped_rewards(control_dt), **_speed_and_feet(static=True)}


def shaped_ride_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The Shaped task's terms with the David speed and both-feet-off terms; no lift."""
    return {**push.shaped_rewards(control_dt), **_speed_and_feet()}


def elena_ride_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The Form task's terms without step_symmetry, with the David speed and both-feet-off
    terms; no lift."""
    rewards = push.form_rewards(control_dt)
    del rewards["step_symmetry"]
    return {**rewards, **_speed_and_feet()}


def elena_hold_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The Form task's terms without step_symmetry (18: the base of Elena's weight sweep), with
    the speed and both-feet-off terms replaced and the stricter lift."""
    rewards = push.form_rewards(control_dt)
    del rewards["step_symmetry"]
    return {**rewards, **_speed_and_feet(hold=True)}


@dataclass(frozen=True)
class Variant:
    task_id: str
    rewards: object  # control_dt -> reward terms
    stages: tuple
    button: bool
    eval_speeds: tuple[float, ...]
    eval_lifts: tuple[float, ...] = ()  # commanded speeds of the rows with a button press
    iterations: int = MAX_ITERATIONS
    # The evaluation's episode length, the start-up left out of the means, and the press.
    eval_seconds: float = 10.0
    eval_warmup_s: float = 2.0
    eval_lift_start_s: float = EVAL_LIFT_START_S
    eval_lift_seconds: float = EVAL_LIFT_SECONDS
    # Lifts in training: how long each lasts and how many start per second while not lifting.
    lift_seconds: tuple[float, float] = LIFT_SECONDS
    lift_rate: float = LIFT_RATE
    rolling_start_share: float = 0.0
    start_pose_share: float = 0.0  # of the rolling starts, with the legs already tucked up
    steer_penalty: float = 0.0  # weight on the steering speed squared (glide.STEER_PENALTY)


VARIANTS = {
    "fast": Variant(
        FAST_TASK_ID, eight_rewards, tuple(FAST_STAGES), False, (0.0, 0.4, 0.8, 1.2, 1.5)
    ),
    "lift": Variant(
        LIFT_TASK_ID, eight_rewards, tuple(LIFT_STAGES), True, (0.0, 0.4, 0.8, 1.0), (0.8, 1.0)
    ),
    "shaped_lift": Variant(
        SHAPED_LIFT_TASK_ID,
        shaped_lift_rewards,
        tuple(FAST_STAGES),
        True,
        (0.0, 0.4, 0.8, 1.2, 1.5),
        (1.0, 1.5),
    ),
    # The second set. Longer evaluation episodes: the bike needs time to reach these speeds.
    "fast_2_5": Variant(
        FAST_2_5_TASK_ID,
        eight_rewards,
        tuple(STAGES_2_5),
        False,
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        iterations=5000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
    ),
    "shaped_hold": Variant(
        SHAPED_HOLD_TASK_ID,
        shaped_hold_rewards,
        tuple(STAGES_2_5),
        True,
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        (1.0, 2.0, 2.5),
        iterations=5000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
    ),
    "shaped_pose": Variant(
        SHAPED_POSE_TASK_ID,
        shaped_pose_rewards,
        tuple(STAGES_2_5),
        True,
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        (1.0, 2.0, 2.5),
        iterations=5000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
    ),
    "shaped_hold_rolling": Variant(
        SHAPED_ROLLING_TASK_ID,
        shaped_hold_rewards,
        tuple(STAGES_2_5),
        True,
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        (1.0, 2.0, 2.5),
        iterations=5000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
        rolling_start_share=ROLLING_START_SHARE,
    ),
    # The third set: 1.5 m/s at most, rolling starts, the static lift.
    "shaped_static": Variant(
        STATIC_LIFT_TASK_ID,
        shaped_static_rewards,
        tuple(FAST_STAGES),
        True,
        (0.0, 0.5, 1.0, 1.5),
        (1.0, 1.5),
        iterations=4000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
        rolling_start_share=ROLLING_START_SHARE,
    ),
    "shaped_static_finetune": Variant(
        STATIC_FINETUNE_TASK_ID,
        shaped_static_rewards,
        (FAST_STAGES[0] | {"lin_vel_x": (0.15, 1.5)},),
        True,
        (0.0, 0.5, 1.0, 1.5),
        (1.0, 1.5),
        iterations=2000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
        rolling_start_share=ROLLING_START_SHARE,
    ),
    # Riding only (the button never comes on), also from a glide: half of the moving episodes
    # start rolling, and half of those with the feet tucked up, to be caught and ridden on.
    "ride_catch": Variant(
        RIDE_CATCH_TASK_ID,
        shaped_ride_rewards,
        tuple(FAST_STAGES),
        True,
        (0.0, 0.5, 1.0, 1.5),
        iterations=4000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        lift_rate=0.0,
        rolling_start_share=ROLLING_START_SHARE,
        start_pose_share=0.5,
    ),
    "elena_ride_catch": Variant(
        ELENA_RIDE_CATCH_TASK_ID,
        elena_ride_rewards,
        tuple(FAST_STAGES),
        True,
        (0.0, 0.5, 1.0, 1.5),
        iterations=4000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        lift_rate=0.0,
        rolling_start_share=ROLLING_START_SHARE,
        start_pose_share=0.5,
    ),
    # The fourth set: the static lift (the best lift of the third set) also catches a glide.
    # Half of the rolling starts begin with the legs tucked, as ride_catch, so one policy rides,
    # lifts on the button and picks the ride up from a glide.
    "static_catch": Variant(
        STATIC_CATCH_TASK_ID,
        shaped_static_rewards,
        tuple(FAST_STAGES),
        True,
        (0.0, 0.5, 1.0, 1.5),
        (1.0, 1.5),
        iterations=4000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
        rolling_start_share=ROLLING_START_SHARE,
        start_pose_share=0.5,
    ),
    # The same from the static-lift run's last checkpoint (--agent.init-policy-from), at every
    # speed from the start.
    "static_catch_finetune": Variant(
        STATIC_CATCH_FINETUNE_TASK_ID,
        shaped_static_rewards,
        (FAST_STAGES[0] | {"lin_vel_x": (0.15, 1.5)},),
        True,
        (0.0, 0.5, 1.0, 1.5),
        (1.0, 1.5),
        iterations=2000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
        rolling_start_share=ROLLING_START_SHARE,
        start_pose_share=0.5,
    ),
    # static_catch with the glide tasks' steering penalty, so a lift cannot be held up by
    # swinging the handlebar either.
    "static_catch_steer": Variant(
        STATIC_CATCH_STEER_TASK_ID,
        shaped_static_rewards,
        tuple(FAST_STAGES),
        True,
        (0.0, 0.5, 1.0, 1.5),
        (1.0, 1.5),
        iterations=4000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
        rolling_start_share=ROLLING_START_SHARE,
        start_pose_share=0.5,
        steer_penalty=0.1,
    ),
    "elena_hold": Variant(
        ELENA_HOLD_TASK_ID,
        elena_hold_rewards,
        tuple(STAGES_2_5),
        True,
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        (1.0, 2.0, 2.5),
        iterations=5000,
        eval_seconds=15.0,
        eval_warmup_s=5.0,
        eval_lift_start_s=8.0,
        eval_lift_seconds=4.0,
        lift_seconds=HOLD_LIFT_SECONDS,
        lift_rate=HOLD_LIFT_RATE,
    ),
}


def david_env_cfg(name: str, play: bool = False):
    """One of VARIANTS on the push scene: its rewards, speed stages and, with the button, the
    lift command."""
    variant = VARIANTS[name]
    cfg = push.push_env_cfg(play=play)
    cfg.rewards = variant.rewards(cfg.decimation * cfg.sim.mujoco.timestep)
    stages = list(variant.stages)
    command = cfg.commands[push.COMMAND]
    if variant.button:
        inherited = {f.name: getattr(command, f.name) for f in fields(command)}
        # Watching: no random lifts, only the key press.
        command = LiftCommandCfg(
            **inherited,
            lift_seconds=variant.lift_seconds,
            lift_rate=0.0 if play else variant.lift_rate,
            rolling_start_share=0.0 if play else variant.rolling_start_share,
            start_pose=LIFT_POSE,
            start_pose_share=variant.start_pose_share,
        )
        cfg.commands[push.COMMAND] = command
    command.ranges = dataclasses.replace(
        command.ranges, lin_vel_x=(stages[-1] if play else stages[0])["lin_vel_x"]
    )
    if not play:
        cfg.curriculum["command_vel"].params["velocity_stages"] = stages
    # Logged in training too: the arms got hot on the robot, and a lift should still the legs.
    cfg.metrics["arm_torque_ratio"] = MetricsTermCfg(func=push.arm_torque_ratio_mean)
    cfg.metrics["leg_joint_speed_rad_s"] = MetricsTermCfg(func=push.leg_joint_speed)
    cfg.metrics["steer_rate_rad_s"] = MetricsTermCfg(func=steer_rate)
    if variant.steer_penalty:
        cfg.rewards["steer_rate"] = RewardTermCfg(func=steer_rate_l2, weight=-variant.steer_penalty)
    return cfg


def david_runner_cfg(name: str):
    cfg = push.push_runner_cfg()
    cfg.max_iterations = VARIANTS[name].iterations
    return cfg


def _runner(name: str) -> type[PushRunner]:
    """The push runner, with this variant's speeds and lift rows in the final evaluation."""
    variant = VARIANTS[name]

    class DavidRunner(PushRunner):
        def evaluate(self, policy) -> dict:
            from experiments.push.evaluate import evaluate_policy

            return evaluate_policy(
                policy,
                self.device,
                speeds=variant.eval_speeds,
                lifts=variant.eval_lifts,
                env_cfg=lambda: david_env_cfg(name),
                seconds=variant.eval_seconds,
                warmup_s=variant.eval_warmup_s,
                lift_start_s=variant.eval_lift_start_s,
                lift_seconds=variant.eval_lift_seconds,
            )

    DavidRunner.__name__ = DavidRunner.__qualname__ = f"DavidRunner_{name}"
    return DavidRunner


RUNNERS = {name: _runner(name) for name in VARIANTS}

# The cluster job tags its Weights & Biases run with the task ID, and W&B refuses tags of more
# than 64 characters: the job then fails before training starts.
for _variant in VARIANTS.values():
    assert len(_variant.task_id) <= 64, f"task ID too long for a W&B tag: {_variant.task_id}"

for _name, _variant in VARIANTS.items():
    register_mjlab_task(
        task_id=_variant.task_id,
        env_cfg=david_env_cfg(_name),
        play_env_cfg=david_env_cfg(_name, play=True),
        rl_cfg=david_runner_cfg(_name),
        runner_cls=RUNNERS[_name],
    )
