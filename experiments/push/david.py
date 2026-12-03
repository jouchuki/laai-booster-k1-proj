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

mjlab's velocity terms (feet_air_time, feet_slip, variable_posture) read the command's first two
values as a speed, so the flag adds to it. That changes nothing here: the flag is only set while
the command is already "moving", and the posture tolerances are the same for walking and running.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields

import torch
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
MAX_ITERATIONS = 4000  # 1,000 more than the other push tasks: more speed stages

# --- Speeds --------------------------------------------------------------------------------------
# Widened at iterations 1000 and 2000 (24 environment steps per iteration).
FAST_STAGES = [
    {"step": 0, "lin_vel_x": (0.15, 0.6)},
    {"step": 1000 * 24, "lin_vel_x": (0.15, 1.0)},
    {"step": 2000 * 24, "lin_vel_x": (0.15, 1.5)},
]
LIFT_STAGES = FAST_STAGES[:2]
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
        return super().reset(env_ids)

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

    def build(self, env) -> LiftCommand:
        return LiftCommand(self, env)


def lifting(env) -> torch.Tensor:
    """Whether the lift flag is on; never in a task without the button."""
    return env.command_manager.get_command(push.COMMAND)[:, LIFT_SLOT] > 0.5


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


class track_speed_or_lift:
    """Button off: exp(-((command - bike speed) / std)^2) on the speed averaged over about `tau`
    s, where std is `std_share` of the command and at least `std`. Button on: the bike coasts,
    so the speed does not count and the term pays for both feet off the floor (lift_clearance).
    """

    def __init__(self, cfg: RewardTermCfg, env):
        self.filtered = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        self.filtered[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self, env, std: float, std_share: float, tau: float, clearance: float
    ) -> torch.Tensor:
        self.filtered += min(1.0, env.step_dt / tau) * (push.bike_speed(env) - self.filtered)
        command = push.speed_command(env)
        tolerance = (std_share * command.abs()).clamp(min=std)
        tracking = torch.exp(-torch.square((command - self.filtered) / tolerance))
        return torch.where(lifting(env), lift_clearance(env, clearance), tracking)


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


def _speed_and_feet() -> dict[str, RewardTermCfg]:
    """The two terms the higher speeds and the button change, in every David task."""
    return {
        "track_bike_speed": RewardTermCfg(
            func=track_speed_or_lift,
            weight=2.0,
            params={
                "std": push.SPEED_STD,
                "std_share": SPEED_STD_SHARE,
                "tau": SPEED_FILTER_S,
                "clearance": LIFT_CLEARANCE,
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


@dataclass(frozen=True)
class Variant:
    task_id: str
    rewards: object  # control_dt -> reward terms
    stages: tuple
    button: bool
    eval_speeds: tuple[float, ...]
    eval_lifts: tuple[float, ...] = ()  # commanded speeds of the rows with a button press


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
        command = LiftCommandCfg(**inherited, lift_rate=0.0 if play else LIFT_RATE)
        cfg.commands[push.COMMAND] = command
    command.ranges = dataclasses.replace(
        command.ranges, lin_vel_x=(stages[-1] if play else stages[0])["lin_vel_x"]
    )
    if not play:
        cfg.curriculum["command_vel"].params["velocity_stages"] = stages
    return cfg


def david_runner_cfg():
    cfg = push.push_runner_cfg()
    cfg.max_iterations = MAX_ITERATIONS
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
            )

    DavidRunner.__name__ = DavidRunner.__qualname__ = f"DavidRunner_{name}"
    return DavidRunner


RUNNERS = {name: _runner(name) for name in VARIANTS}

for _name, _variant in VARIANTS.items():
    register_mjlab_task(
        task_id=_variant.task_id,
        env_cfg=david_env_cfg(_name),
        play_env_cfg=david_env_cfg(_name, play=True),
        rl_cfg=david_runner_cfg(),
        runner_cls=RUNNERS[_name],
    )
