"""Walk the bike along a straight line at a commanded speed, on the unsupported bike.

The K1 sits on the Puky as in the free-bike task (experiments/sit_free/task.py): seated pose,
hands welded to the grips, walk-policy interface (690 inputs, 20 joint actions). The bike is
free: nothing holds it upright or on course, and its steering turns under the robot's hands.
The velocity command (always zero while sitting) now carries a forward speed. The robot is
rewarded for pushing the bike along at that speed, on the line it started on. The saddle's
height and fore-aft position differ a little in every episode.

Three tasks share everything except their rewards, to compare a minimal reward with shaped ones:

  * LAAI-K1-Push-Puky-Simple: only the task (speed, straight line, stay seated, do not fall,
    smooth actions).
  * LAAI-K1-Push-Puky-Shaped: the same plus terms for the gait, posture and motor load.
  * LAAI-K1-Push-Puky-Form: the shaped rewards plus four terms for the riding form: trunk
    facing along the bike, legs straight or slightly outward, no body part hitting the bike
    (except the pelvis on the saddle), and left and right steps alike, half a step apart.

Their returns are not comparable (different reward sums); compare the logged metrics and the
final evaluation (experiments/push/evaluate.py), which are identical for all three.

A fourth task steers, like the walk policy following a joystick:

  * LAAI-K1-Push-Puky-Steer: the Form rewards, but the command also carries a turn rate, and
    the straight-line term is replaced by tracking that turn rate on the bike's yaw rate.
    The turn rate is capped at MAX_CURVATURE times the commanded speed: the bike only turns
    while it rolls, and the arms (hands welded to the grips) turn the bar about 17 deg at
    most before nearing the torque limit (see experiments/push/README.md).

Two more let the robot glide, both feet up, once the bike rolls fast enough:

  * LAAI-K1-Push-Puky-Glide: the Form task with the speed range widened to 1 m/s, the
    both-feet-off penalty applied only below GLIDE_SPEED of bike speed, and a `glide` reward
    for both feet up above it while the command is that fast too.
  * LAAI-K1-Push-Puky-Steer-Glide: the same changes on the Steer task.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, fields

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, wrap_to_pi

from experiments.push.runner import (
    PushGlideRunner,
    PushRunner,
    PushSteerGlideRunner,
    PushSteerRunner,
)
from experiments.sit import task as sit
from experiments.sit_free import task as free
from experiments.sit_free.runner import PolicyInitRunnerCfg
from experiments.sit_free.task import saddle_vertical_load_fraction
from k1bike.robots.k1 import DEPLOY_JOINTS, EFFORT, FOOT_SITES, POLICY_JOINT_REGEX

SIMPLE_TASK_ID = "LAAI-K1-Push-Puky-Simple"
SHAPED_TASK_ID = "LAAI-K1-Push-Puky-Shaped"
FORM_TASK_ID = "LAAI-K1-Push-Puky-Form"
STEER_TASK_ID = "LAAI-K1-Push-Puky-Steer"
GLIDE_TASK_ID = "LAAI-K1-Push-Puky-Glide"
STEER_GLIDE_TASK_ID = "LAAI-K1-Push-Puky-Steer-Glide"
COMMAND = "twist"  # the walk task's command name, so mjlab's velocity terms work unchanged

# --- Saddle randomization (per episode) --------------------------------------------------------
# The real saddle and the robot's place on it are never exactly the model's: the saddle's
# collision surface moves by up to this much, along the bike (x) and up or down (z).
SADDLE_SHIFT_X = 0.02  # m, forward or back
SADDLE_SHIFT_Z = 0.015  # m, higher or lower

# --- Rolling resistance randomization (per episode) --------------------------------------------
# The model's wheels spin almost freely (damping 0.002), so the policies learned to push a bike
# that rolls 1.5-3x faster than commanded; on the real Puky (tyres, bearings, floor) they barely
# moved it. Each episode gives both wheels the same friction loss, from free to about a carpet:
# 0.6 Nm per wheel is 5.5 N at the 0.11 m wheel radius, 11 N in all, a rolling-resistance
# coefficient of about 0.05 for robot plus bike. In rehearsal 0.5 Nm halves the distance pushed.
WHEEL_FRICTION_NM = (0.0, 0.6)

# --- Arm stiffness randomization (per world) ---------------------------------------------------
# sit/task.py scales every motor's stiffness by 0.85-1.15. The robot task laai_push_soft_arms
# runs the arms at half stiffness (the left arm overheated on 2026-12-03), so the arms' range
# reaches down to that; their damping keeps sit's 0.6-1.6 (soft arms: x0.71).
ARM_KP_RANGE = (0.5, 1.15)

# --- The speed command -------------------------------------------------------------------------
STANDING_SHARE = 0.2  # share of commands that are zero: sit still
# Non-zero commands start at 0.15 m/s: below that, standing still already earns much of the
# tracking reward (SPEED_STD). Widened once at iteration 1500, as the walk task does.
SPEED_STAGES = [
    {"step": 0, "lin_vel_x": (0.15, 0.3)},
    {"step": 1500 * 24, "lin_vel_x": (0.15, 0.6)},
]
SPEED_STD = 0.15  # m/s: standing still on a 0.3 m/s command earns 2% of the tracking reward
SPEED_FILTER_S = 0.5  # each push-off surges and fades; track the speed averaged over this time
MOVING = 0.05  # m/s: commands above this count as "moving" in the shaped rewards
TORQUE_SOFT_LIMIT = 0.8  # share of a joint's torque limit that costs nothing

# --- The turn-rate command (the Steer task) ----------------------------------------------------
# A rolling bike turns at about speed * tan(steer * cos 18 deg) / 0.5 m (wheelbase 0.5 m, steering
# axis 18 deg from vertical). The arms turn the bar about 17 deg before a shoulder nears its torque
# limit, so the turn rate is capped at this curvature (1/m) times the commanded speed: a 2 m
# radius, about 15 deg of steering. Sitting still means no turning either.
MAX_CURVATURE = 0.5
# Turn rates start at +-0.15 rad/s (the cap at 0.3 m/s, the first stage's top speed) and widen
# with the speed at iteration 1500, as the walk task's command does.
STEER_STAGES = [
    {**SPEED_STAGES[0], "ang_vel_z": (-0.15, 0.15)},
    {**SPEED_STAGES[1], "ang_vel_z": (-0.3, 0.3)},
]
TURN_STD = 0.1  # rad/s: not turning on a 0.15 rad/s command earns 11% of the tracking reward
TURN_FILTER_S = 0.5  # as SPEED_FILTER_S: each push-off also rocks the bike's heading

# --- Gliding (the Glide tasks) -------------------------------------------------------------------
# Below this bike speed both feet up costs (`both_feet_off`), as in the other tasks; from it,
# both feet up is allowed and, while the command is at least this fast too, rewarded (`glide`).
# The air-time reward pays in full while gliding, so a long glide is not worth less than short
# hops. As a glide slows below this speed, both feet up turns into a cost again: the robot is
# meant to put its feet down before the bike gets too slow to balance. A starting guess,
# overridable per run: --env.rewards.<term>.params.min-speed for both-feet-off, glide and
# feet-air-time (keep the three equal; the sweep's glide stage does).
GLIDE_SPEED = 0.8  # m/s
# Slow, quick and gliding speeds in one policy: the commands widen to 1 m/s at iteration 2500
# and 1.5 m/s at 3500 (GLIDE_ITERATIONS in all), and the turn rate with them (the curvature
# cap allows 0.75 rad/s at 1.5 m/s; the range stops at 0.5).
GLIDE_STAGES = [
    *SPEED_STAGES,
    {"step": 2500 * 24, "lin_vel_x": (0.15, 1.0)},
    {"step": 3500 * 24, "lin_vel_x": (0.15, 1.5)},
]
STEER_GLIDE_STAGES = [
    *STEER_STAGES,
    {**GLIDE_STAGES[2], "ang_vel_z": (-0.5, 0.5)},
    {**GLIDE_STAGES[3], "ang_vel_z": (-0.5, 0.5)},
]
GLIDE_ITERATIONS = 5000
# A glide trades speed for rest: push above the command, glide down below it, push again. So the
# Glide tasks track the speed averaged over about 2 s instead of 0.5 s, with a tolerance of 20%
# of the command (never below SPEED_STD).
GLIDE_SPEED_FILTER_S = 2.0
GLIDE_SPEED_STD_RATIO = 0.2
# Seated: the saddle carries the weight, the body balances.
GLIDE_SADDLE_LOAD_WEIGHT = 2.0  # twice the other tasks'
# Arms steer, the body balances. Opposite shoulder-pitch torques turn the bar (README,
# Steering); the same torque on both shoulders, shoulder roll and the elbows only push, pull or
# lean on it. Those cost GLIDE_ARM_EFFORT_WEIGHT per Nm^2, five times the other tasks' arm_effort;
# steering keeps the old cost (STEER_EFFORT_SHARE of it): about 0.24 per second at full lock.
GLIDE_ARM_EFFORT_WEIGHT = -5e-3
STEER_EFFORT_SHARE = 0.2
# No motor past 90% of its limit, the robot's own stop: reaching it ends the episode as a fall,
# after the first second (settling into the saddle briefly spikes the torque).
TORQUE_STOP_FRACTION = 0.9
TORQUE_STOP_AFTER_S = 1.0

# --- Riding form (the Form task) ---------------------------------------------------------------
# Legs: how far each knee and foot is outward of its hip, across the bike (m; positive is away
# from the bike's centre line on that leg's side). Seated: knee +1.3 cm, foot +3.4 cm. Inside
# these bands costs nothing: inward risks hitting the bike, wider than this is splayed.
KNEE_OUT_BAND = (0.0, 0.04)
FOOT_OUT_BAND = (0.0, 0.08)
LEG_BAND_SCALE = 0.02  # m outside a band that costs 1
LEG_BODIES = {"hip": "hip_roll_link", "knee": "knee_pitch_link", "foot": "ankle_roll_link"}
# Step symmetry: a step's stats only count for this long after that foot's last touchdown.
STEP_STALE_S = 2.0
STEP_PITCH_JOINTS = ("hip_pitch", "knee_pitch", "ankle_pitch")
# Stride (2026-12-03): no-step_symmetry s42 paddled with both feet 11-19 cm behind its hips and
# lifted them 5-6 cm (rehearsal, 0.15 m/s); on the robot that became a shuffle. These two terms
# ask for a foot that lands in front of its hip and swings clearly off the floor. Both hold the
# latest step's value while it is recent, as step_symmetry does, and count while moving only.
REACH_TARGET_M = 0.08  # touchdown this far ahead of the hip, along the bike, earns full reward
SWING_HEIGHT_M = 0.10  # peak lift of a swing above where the foot left the floor
SWING_HEIGHT_STD = 0.04  # m: a 6 cm swing earns 37% of the reward, a 14 cm swing as much
STRIDE_STALE_S = 1.0
STRIDE_WEIGHT = 0.5  # each stride term's weight when a run switches them on  # a step's reach and lift count for this long after its touchdown


def _line(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The bike's position along and across its starting line (m), and its heading (rad)."""
    bike = env.scene["bike"].data
    pos = bike.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return pos[:, 0], pos[:, 1], bike.heading_w


def bike_distance(env) -> torch.Tensor:
    """How far the bike has travelled along its starting line this episode (m)."""
    return _line(env)[0]


def lateral_deviation(env) -> torch.Tensor:
    """Sideways distance from the starting line (m)."""
    return _line(env)[1].abs()


def heading_error_deg(env) -> torch.Tensor:
    return torch.rad2deg(_line(env)[2].abs())


def bike_speed(env) -> torch.Tensor:
    """The bike's forward speed, along its own heading (m/s)."""
    return env.scene["bike"].data.root_link_lin_vel_b[:, 0]


def bike_line_obs(env) -> torch.Tensor:
    """Critic only: sideways offset from the line and heading (the robot cannot sense them)."""
    _, across, heading = _line(env)
    return torch.stack([across, heading], dim=-1)


def speed_command(env) -> torch.Tensor:
    return env.command_manager.get_command(COMMAND)[:, 0]


def turn_command(env) -> torch.Tensor:
    """The commanded turn rate (rad/s, positive to the left); always zero in the straight tasks."""
    return env.command_manager.get_command(COMMAND)[:, 2]


def bike_yaw_rate(env) -> torch.Tensor:
    """The bike's turn rate about its own vertical axis (rad/s, positive to the left)."""
    return env.scene["bike"].data.root_link_ang_vel_b[:, 2]


# --- The turn-rate command and heading (the Steer task) ----------------------------------------
class BikeTurnCommand(UniformVelocityCommand):
    """mjlab's velocity command, with the turn rate capped at max_curvature x |speed|."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        cap = self.cfg.max_curvature * self.vel_command_b[env_ids, 0].abs()
        self.vel_command_b[env_ids, 2] = torch.maximum(
            torch.minimum(self.vel_command_b[env_ids, 2], cap), -cap
        )


@dataclass(kw_only=True)
class BikeTurnCommandCfg(UniformVelocityCommandCfg):
    max_curvature: float = MAX_CURVATURE

    def build(self, env) -> BikeTurnCommand:
        return BikeTurnCommand(self, env)


class CommandedHeading:
    """The heading the commands lead to (their turn rate integrated since the episode began),
    against the bike's. Updated once per control step, however many terms ask."""

    def __init__(self, env):
        self.step = -1
        self.target = torch.zeros(env.num_envs, device=env.device)

    @staticmethod
    def of(env, update: bool = True) -> CommandedHeading:
        tracker = getattr(env, "_laai_heading", None)
        if tracker is None:
            tracker = env._laai_heading = CommandedHeading(env)
        if update and env.common_step_counter != tracker.step:
            tracker.step = env.common_step_counter
            tracker.target += env.step_dt * turn_command(env)
        return tracker

    def reset(self, env_ids=None) -> None:
        self.target[slice(None) if env_ids is None else env_ids] = 0.0

    def error(self, env) -> torch.Tensor:
        """Bike heading minus the commanded one, in [-pi, pi] (rad). Every episode starts
        heading along the world's x axis, as the straight tasks' line does."""
        return wrap_to_pi(env.scene["bike"].data.heading_w - self.target)


# --- Rewards -----------------------------------------------------------------------------------
class track_bike_speed:
    """exp(-((command - bike speed) / std)^2), on the speed averaged over about `tau` s."""

    def __init__(self, cfg: RewardTermCfg, env):
        self.filtered = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        self.filtered[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, std: float, tau: float, std_ratio: float = 0.0) -> torch.Tensor:
        """`std_ratio`: the tolerance grows to this share of the command when that is larger."""
        self.filtered += min(1.0, env.step_dt / tau) * (bike_speed(env) - self.filtered)
        command = speed_command(env)
        tolerance = torch.clamp(std_ratio * command.abs(), min=std)
        return torch.exp(-torch.square((command - self.filtered) / tolerance))


class track_bike_turn_rate:
    """exp(-((command - bike yaw rate) / std)^2), on the yaw rate averaged over about `tau` s.

    Also resets the commanded heading (CommandedHeading) that the critic and metrics read.
    """

    def __init__(self, cfg: RewardTermCfg, env):
        self.env = env
        self.filtered = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        self.filtered[slice(None) if env_ids is None else env_ids] = 0.0
        CommandedHeading.of(self.env, update=False).reset(env_ids)

    def __call__(self, env, std: float, tau: float) -> torch.Tensor:
        CommandedHeading.of(env)
        self.filtered += min(1.0, env.step_dt / tau) * (bike_yaw_rate(env) - self.filtered)
        return torch.exp(-torch.square((turn_command(env) - self.filtered) / std))


def bike_heading_obs(env) -> torch.Tensor:
    """Critic only (Steer task): bike heading minus the commanded heading (rad)."""
    return CommandedHeading.of(env).error(env).unsqueeze(-1)


def on_line(env, std_m: float, std_rad: float) -> torch.Tensor:
    """1 on the starting line and heading along it; less when drifting or turning away."""
    _, across, heading = _line(env)
    return torch.exp(-torch.square(across / std_m) - torch.square(heading / std_rad))


def saddle_load(env, target: float) -> torch.Tensor:
    """1 when at least `target` of the K1's weight rests vertically on the saddle."""
    return (saddle_vertical_load_fraction(env) / target).clamp(max=1.0)


def _feet_down(env) -> torch.Tensor:
    return env.scene.sensors["feet_floor_contact"].data.found > 0


def both_feet_off(env) -> torch.Tensor:
    return (~_feet_down(env).any(-1)).float()


def both_feet_off_slow(env, min_speed: float) -> torch.Tensor:
    """Both feet in the air while the bike is slower than `min_speed` (m/s): hopping."""
    return both_feet_off(env) * (bike_speed(env) < min_speed).float()


def glide(env, min_speed: float) -> torch.Tensor:
    """Both feet in the air while the bike, and the command, are at least `min_speed` (m/s)."""
    fast = (bike_speed(env) >= min_speed) & (speed_command(env) >= min_speed)
    return both_feet_off(env) * fast.float()


def feet_air_time_glide(env, min_speed: float, **params) -> torch.Tensor:
    """mjlab's feet_air_time, but paid in full (one per foot) while gliding (`glide`).

    feet_air_time pays a foot only while it has been in the air for 0.05-0.5 s, so a glide would
    stop earning it after half a second and the robot would gain by landing early: short
    hop-glides would beat long glides. While gliding, each foot counts as in that range.
    """
    base = velocity_mdp.feet_air_time(env, **params)
    feet = float(_feet_down(env).shape[-1])
    return torch.where(glide(env, min_speed) > 0, torch.full_like(base, feet), base)


def _arm_torques(env) -> dict[str, torch.Tensor]:
    """Arm motor torques (Nm) by joint name, both sides: {name: [worlds, 2 (left, right)]}."""
    robot = env.scene["robot"]
    index = getattr(env, "_laai_arm_index", None)
    if index is None:
        names = [n.rsplit("/", 1)[-1] for n in robot.actuator_names]
        joints = ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")
        index = {
            joint: [
                next(i for i, n in enumerate(names) if f"{side}_{joint}" in n)
                for side in ("left", "right")
            ]
            for joint in joints
        }
        env._laai_arm_index = index
    force = robot.data.actuator_force
    return {joint: force[:, ids] for joint, ids in index.items()}


def arm_effort_except_steering(env, steer_share: float) -> torch.Tensor:
    """Squared arm torque (Nm^2), with steering (opposite shoulder-pitch torques) counted at
    `steer_share` only. The rest pushes, pulls or leans on the bar: balance the body should do."""
    torques = _arm_torques(env)
    left, right = torques["shoulder_pitch"].unbind(-1)
    same = (left + right).square() / 2  # both shoulders the same way: pushing or pulling
    steer = (left - right).square() / 2  # opposite: turning the bar
    rest = sum(torques[j].square().sum(-1) for j in ("shoulder_roll", "elbow_pitch", "elbow_yaw"))
    return same + rest + steer_share * steer


def torque_stop(env, fraction: float, after_s: float) -> torch.Tensor:
    """Any motor above `fraction` of its limit, once the episode is `after_s` old."""
    settled = env.episode_length_buf * env.step_dt >= after_s
    return settled & (torque_ratio(env).max(-1).values > fraction)


def feet_on_floor_when_still(env) -> torch.Tensor:
    """Both feet down, counted only while the command is to sit still."""
    return sit.feet_on_floor(env) * (speed_command(env).abs() < MOVING).float()


def torque_ratio(env) -> torch.Tensor:
    """Each motor's torque as a share of its limit [worlds, motors]."""
    robot = env.scene["robot"]
    limit = getattr(env, "_laai_effort_limit", None)
    if limit is None:
        by_joint = dict(zip(DEPLOY_JOINTS, EFFORT, strict=True))
        limit = torch.tensor(
            [by_joint[name.rsplit("/", 1)[-1]] for name in robot.actuator_names],
            device=env.device,
        )
        env._laai_effort_limit = limit
    return robot.data.actuator_force.abs() / limit


def torque_near_limit(env, soft: float) -> torch.Tensor:
    """Squared torque above `soft` of each limit; one motor at its limit costs 1."""
    excess = (torque_ratio(env) - soft).clamp(min=0.0) / (1.0 - soft)
    return excess.square().sum(-1)


# --- Riding form: trunk along the bike, legs, collisions, step symmetry -------------------------
def _seated_trunk_forward() -> torch.Tensor:
    """The trunk's forward (x) axis in the bike's frame when seated: about 13 deg nose-down."""
    quat = torch.tensor(sit.POSE.trunk_quat, dtype=torch.float32).unsqueeze(0)
    return matrix_from_quat(quat)[0, :, 0]


SEATED_TRUNK_FORWARD = _seated_trunk_forward()


def trunk_yaw_pitch_to_bike(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Trunk yaw and pitch relative to the bike, minus their seated values (rad).

    Roll is left out: leaning the trunk against the bike's lean is how a rider balances, and
    the world-frame trunk_orientation term already covers it.
    """
    bike = env.scene["bike"].data
    trunk_forward = matrix_from_quat(env.scene["robot"].data.root_link_quat_w)[..., 0]
    f = quat_apply_inverse(bike.root_link_quat_w, trunk_forward)  # in the bike's frame
    f0 = SEATED_TRUNK_FORWARD.to(f.device)
    yaw = torch.atan2(f[:, 1], f[:, 0]) - torch.atan2(f0[1], f0[0])
    pitch = torch.atan2(f[:, 2], f[:, :2].norm(dim=-1)) - torch.atan2(f0[2], f0[:2].norm())
    return yaw, pitch


def trunk_to_bike(env, std_yaw: float, std_pitch: float) -> torch.Tensor:
    """1 with the trunk facing along the bike and pitched as when seated."""
    yaw, pitch = trunk_yaw_pitch_to_bike(env)
    return torch.exp(-torch.square(yaw / std_yaw) - torch.square(pitch / std_pitch))


def legs_outward(env) -> tuple[torch.Tensor, torch.Tensor]:
    """How far each knee and foot is outward of its hip across the bike (m), [worlds, 2 legs].

    Measured in the bike's frame, so a leaning or turning bike does not change it.
    """
    robot, bike = env.scene["robot"], env.scene["bike"].data
    ids = getattr(env, "_laai_leg_body_ids", None)
    if ids is None:
        ids = {
            part: [robot.find_bodies(f"^{side}_{body}$")[0][0] for side in sit.SIDES]
            for part, body in LEG_BODIES.items()
        }
        env._laai_leg_body_ids = ids
    origin, quat = bike.root_link_pos_w, bike.root_link_quat_w

    def across(part: str) -> torch.Tensor:
        pos = robot.data.body_link_pos_w[:, ids[part]] - origin.unsqueeze(1)
        return quat_apply_inverse(quat.unsqueeze(1).expand(-1, 2, -1), pos)[..., 1]

    side = torch.tensor([1.0, -1.0], device=env.device)  # left is +y, right is -y
    hip = across("hip")
    return (across("knee") - hip) * side, (across("foot") - hip) * side


def _outside(value: torch.Tensor, band: tuple[float, float]) -> torch.Tensor:
    return (band[0] - value).clamp(min=0.0) + (value - band[1]).clamp(min=0.0)


def leg_band(env, knee_band, foot_band, scale: float) -> torch.Tensor:
    """Squared distance outside the knee and foot bands, per `scale` m, summed over both legs."""
    knee, foot = legs_outward(env)
    excess = torch.cat([_outside(knee, knee_band), _outside(foot, foot_band)], dim=-1)
    return torch.square(excess / scale).sum(-1)


def bike_collision_force(env) -> torch.Tensor:
    """Force of the robot on the bike outside the saddle, as a share of its weight.

    The forearms never touch the fork in the simulation (their contacts are excluded: the
    hand welds define how hands and bar interact), so holding the bar is free.
    """
    force = env.scene.sensors["bike_collision"].data.force  # [worlds, bike geoms, 3]
    return force.norm(dim=-1).sum(-1) / sit.ROBOT_WEIGHT_N


def bike_collision_any(env) -> torch.Tensor:
    return (env.scene.sensors["bike_collision"].data.found > 0).any(-1).float()


def bike_collision(env) -> torch.Tensor:
    """1 per step with any contact, plus the force as a share of the weight (at most 1 more)."""
    return bike_collision_any(env) + bike_collision_force(env).clamp(max=1.0)


class StepTracker:
    """Each foot's latest completed step, for comparing left and right.

    Per foot: air time of the last swing, mean floor force of the last stance (share of the
    weight), range of each pitch joint (hip, knee, ankle) over the last swing, and its phase:
    when it touched down, as a share of its own step period after the other foot's touchdown
    (0.5 = exactly alternating). Updated once per control step, however many terms ask.
    """

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        robot = env.scene["robot"]
        self.joint_ids = torch.tensor(
            [
                [robot.find_joints(f"^{side}_{j}_joint$")[0][0] for j in STEP_PITCH_JOINTS]
                for side in sit.SIDES
            ],
            device=dev,
        )  # [2 legs, 3 joints]
        self.step = -1
        self.t = torch.zeros(n, device=dev)
        self.prev_down = torch.ones(n, 2, dtype=torch.bool, device=dev)
        self.force_sum = torch.zeros(n, 2, device=dev)
        self.force_n = torch.zeros(n, 2, device=dev)
        self.q_max = torch.full((n, 2, 3), -math.inf, device=dev)
        self.q_min = torch.full((n, 2, 3), math.inf, device=dev)
        self.lift_t = torch.zeros(n, 2, device=dev)
        self.touch_t = torch.full((n, 2), -math.inf, device=dev)
        self.air = torch.zeros(n, 2, device=dev)
        self.stance_force = torch.zeros(n, 2, device=dev)
        self.swing_range = torch.zeros(n, 2, 3, device=dev)
        self.phase = torch.full((n, 2), 0.5, device=dev)
        self.has_swing = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.has_stance = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.has_phase = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        # Stride: foot ahead of its hip at touchdown (m, along the bike) and peak swing lift.
        self.lift_z = torch.zeros(n, 2, device=dev)
        self.peak_z = torch.full((n, 2), -math.inf, device=dev)
        self.reach = torch.zeros(n, 2, device=dev)
        self.lift_height = torch.zeros(n, 2, device=dev)
        self.has_stride = torch.zeros(n, 2, dtype=torch.bool, device=dev)

    @staticmethod
    def of(env, update: bool = True) -> StepTracker:
        tracker = getattr(env, "_laai_steps", None)
        if tracker is None:
            tracker = env._laai_steps = StepTracker(env)
        if update:
            tracker.update(env)
        return tracker

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.t[ids] = 0.0
        self.prev_down[ids] = True
        self.force_sum[ids] = self.force_n[ids] = 0.0
        self.q_max[ids], self.q_min[ids] = -math.inf, math.inf
        self.lift_t[ids] = 0.0
        self.touch_t[ids] = -math.inf
        self.air[ids] = self.stance_force[ids] = self.swing_range[ids] = 0.0
        self.phase[ids] = 0.5
        self.has_swing[ids] = self.has_stance[ids] = self.has_phase[ids] = False
        self.lift_z[ids] = self.reach[ids] = self.lift_height[ids] = 0.0
        self.peak_z[ids] = -math.inf
        self.has_stride[ids] = False

    def update(self, env) -> None:
        if env.common_step_counter == self.step:
            return
        self.step = env.common_step_counter
        sensor = env.scene.sensors["feet_floor_contact"].data
        ahead, height = feet_ahead_and_height(env)
        self.advance(
            env.step_dt,
            down=sensor.found > 0,
            force=sensor.force.norm(dim=-1) / sit.ROBOT_WEIGHT_N,
            q=env.scene["robot"].data.joint_pos[:, self.joint_ids],
            ahead=ahead,
            height=height,
        )

    def advance(self, dt: float, down, force, q, ahead=None, height=None) -> None:
        """One control step: feet down [worlds, 2], floor force per foot (share of the weight)
        [worlds, 2], pitch joints [worlds, 2 legs, 3]; optionally each foot's distance ahead of
        its hip along the bike and its height (m) [worlds, 2]."""
        self.t += dt
        t = self.t.unsqueeze(-1).expand(-1, 2)
        lift, touch = self.prev_down & ~down, ~self.prev_down & down
        if ahead is not None and height is not None:
            # Stride: lift height from where the foot left the floor; reach at touchdown.
            self.lift_z = torch.where(lift, height, self.lift_z)
            self.peak_z = torch.where(~down, torch.maximum(self.peak_z, height), self.peak_z)
            stepped = touch & torch.isfinite(self.peak_z)
            self.lift_height = torch.where(stepped, self.peak_z - self.lift_z, self.lift_height)
            self.reach = torch.where(touch, ahead, self.reach)
            self.has_stride |= stepped
            self.peak_z = torch.where(touch, -math.inf, self.peak_z)

        # Stance ends: keep its mean force.
        done = lift & (self.force_n > 0)
        self.stance_force = torch.where(
            done, self.force_sum / self.force_n.clamp(min=1.0), self.stance_force
        )
        self.has_stance |= done
        self.force_sum = torch.where(lift, 0.0, self.force_sum + force * down)
        self.force_n = torch.where(lift, 0.0, self.force_n + down.float())
        self.lift_t = torch.where(lift, t, self.lift_t)

        # Swing: track each pitch joint's range; on touchdown keep it and the air time.
        swing = (~down).unsqueeze(-1)
        self.q_max = torch.where(swing, torch.maximum(self.q_max, q), self.q_max)
        self.q_min = torch.where(swing, torch.minimum(self.q_min, q), self.q_min)
        landed = touch & torch.isfinite(self.q_max).all(-1)
        self.swing_range = torch.where(
            landed.unsqueeze(-1), self.q_max - self.q_min, self.swing_range
        )
        self.air = torch.where(landed, t - self.lift_t, self.air)
        self.has_swing |= landed
        self.q_max = torch.where(touch.unsqueeze(-1), -math.inf, self.q_max)
        self.q_min = torch.where(touch.unsqueeze(-1), math.inf, self.q_min)

        # Phase on touchdown: time since the other foot's touchdown over this foot's period.
        other = self.touch_t.flip(-1)
        period = t - self.touch_t
        timed = touch & torch.isfinite(self.touch_t) & torch.isfinite(other) & (period > 0)
        phase = ((t - other) / period.clamp(min=1e-6)).clamp(0.0, 1.0)
        self.phase = torch.where(timed, phase, self.phase)
        self.has_phase |= timed
        self.touch_t = torch.where(touch, t, self.touch_t)
        self.prev_down = down

    def asymmetry(self) -> dict[str, torch.Tensor]:
        """Left against right: relative air time and force differences, mean pitch-range
        difference (rad), mean distance of the phases from 0.5; and whether all are current."""
        air, force = self.air, self.stance_force
        recent = (self.t.unsqueeze(-1) - self.touch_t < STEP_STALE_S).all(-1)
        return {
            "air": (air[:, 0] - air[:, 1]).abs() / air.sum(-1).clamp(min=1e-6),
            "force": (force[:, 0] - force[:, 1]).abs() / force.sum(-1).clamp(min=1e-6),
            "swing": (self.swing_range[:, 0] - self.swing_range[:, 1]).abs().mean(-1),
            "phase": (self.phase - 0.5).abs().mean(-1),
            "valid": (self.has_swing & self.has_stance & self.has_phase).all(-1) & recent,
        }

    def stride(self) -> dict[str, torch.Tensor]:
        """Each foot's latest step [worlds, 2]: reach (m ahead of its hip at touchdown), lift
        (m), and whether it is recent (STRIDE_STALE_S)."""
        recent = self.t.unsqueeze(-1) - self.touch_t < STRIDE_STALE_S
        return {"reach": self.reach, "lift": self.lift_height, "valid": self.has_stride & recent}


def feet_ahead_and_height(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Each foot site's distance ahead of its hip along the bike, and its height (m)
    [worlds, 2 legs]. Ahead is in the bike's frame, so a leaning or turning bike does not
    change it; the height is world z, the floor being flat."""
    robot, bike = env.scene["robot"], env.scene["bike"].data
    ids = getattr(env, "_laai_stride_ids", None)
    if ids is None:
        feet, _ = robot.find_sites(FOOT_SITES)
        hips = [robot.find_bodies(f"^{side}_{LEG_BODIES['hip']}$")[0][0] for side in sit.SIDES]
        ids = env._laai_stride_ids = (feet, hips)
    feet, hips = ids
    foot = robot.data.site_pos_w[:, feet]
    rel = foot - robot.data.body_link_pos_w[:, hips]
    quat = bike.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
    return quat_apply_inverse(quat, rel)[..., 0], foot[..., 2]


class _stride_term:
    """Shared reset for the terms reading StepTracker."""

    def __init__(self, cfg: RewardTermCfg, env):
        self.env = env

    def reset(self, env_ids=None) -> None:
        StepTracker.of(self.env, update=False).reset(env_ids)


class foot_reach(_stride_term):
    """Feet landing ahead of their hips, while moving: per foot, its latest touchdown's
    distance ahead of the hip over `target`, capped at 1 (behind the hip counts negative, down
    to -1); averaged over both feet, 0 for a foot without a recent step."""

    def __call__(self, env, target: float) -> torch.Tensor:
        s = StepTracker.of(env).stride()
        value = (s["reach"] / target).clamp(-1.0, 1.0) * s["valid"].float()
        moving = speed_command(env).abs() > MOVING
        return value.mean(-1) * moving.float()


class swing_height(_stride_term):
    """Steps that clear the floor, while moving: per foot, exp(-((lift - target) / std)^2) on
    its latest swing's peak lift; averaged over both feet, 0 for a foot without a recent step."""

    def __call__(self, env, target: float, std: float) -> torch.Tensor:
        s = StepTracker.of(env).stride()
        value = torch.exp(-torch.square((s["lift"] - target) / std)) * s["valid"].float()
        moving = speed_command(env).abs() > MOVING
        return value.mean(-1) * moving.float()


def foot_reach_m(env) -> torch.Tensor:
    """Mean of both feet's latest touchdown distance ahead of the hip (m)."""
    return StepTracker.of(env).stride()["reach"].mean(-1)


def swing_lift_cm(env) -> torch.Tensor:
    """Mean of both feet's latest swing lift (cm)."""
    return 100.0 * StepTracker.of(env).stride()["lift"].mean(-1)


class step_symmetry:
    """Left and right steps alike and half a step apart, while moving.

    exp(-(air/std_ratio)^2 - (force/std_ratio)^2 - (swing/std_rad)^2 - (phase/std_phase)^2)
    on the latest completed step of each foot (StepTracker); 0 until both feet have stepped
    recently, so standing still or shuffling one foot earns nothing.
    """

    def __init__(self, cfg: RewardTermCfg, env):
        self.env = env

    def reset(self, env_ids=None) -> None:
        StepTracker.of(self.env, update=False).reset(env_ids)

    def __call__(self, env, std_ratio: float, std_rad: float, std_phase: float) -> torch.Tensor:
        a = StepTracker.of(env).asymmetry()
        score = torch.exp(
            -torch.square(a["air"] / std_ratio)
            - torch.square(a["force"] / std_ratio)
            - torch.square(a["swing"] / std_rad)
            - torch.square(a["phase"] / std_phase)
        )
        moving = speed_command(env).abs() > MOVING
        return score * (a["valid"] & moving).float()


class step_asymmetry_metric:
    """One component of StepTracker.asymmetry(), holding its latest value ('valid': share of
    time with a current step on both feet)."""

    def __init__(self, cfg: MetricsTermCfg, env):
        self.env = env
        self.key = cfg.params["key"]

    def reset(self, env_ids=None) -> None:
        StepTracker.of(self.env, update=False).reset(env_ids)

    def __call__(self, env, key: str) -> torch.Tensor:
        value = StepTracker.of(env).asymmetry()[key].float()
        return torch.rad2deg(value) if key == "swing" else value


# --- Metrics (identical for both tasks) --------------------------------------------------------
def speed_error(env) -> torch.Tensor:
    return (speed_command(env) - bike_speed(env)).abs()


def turn_rate_error(env) -> torch.Tensor:
    return (turn_command(env) - bike_yaw_rate(env)).abs()


def commanded_heading_error_deg(env) -> torch.Tensor:
    return torch.rad2deg(CommandedHeading.of(env).error(env).abs())


def foot_xy(env) -> torch.Tensor:
    """Horizontal world position of each foot site (left, right), shape (envs, 2, 2), m."""
    robot = env.scene["robot"]
    ids, _ = robot.find_sites(FOOT_SITES)
    return robot.data.site_pos_w[:, ids, :2]


def foot_slip_speed(env) -> torch.Tensor:
    """Mean horizontal speed of the feet that are on the floor (m/s)."""
    robot = env.scene["robot"]
    ids, _ = robot.find_sites(FOOT_SITES)
    speed = robot.data.site_lin_vel_w[:, ids, :2].norm(dim=-1)
    down = _feet_down(env).float()
    return (speed * down).sum(-1) / down.sum(-1).clamp(min=1.0)


def torque_ratio_max(env) -> torch.Tensor:
    return torque_ratio(env).max(-1).values


def torque_above_90(env) -> torch.Tensor:
    """1 while any motor is above 90% of its limit (the robot's stop: 90% for 0.5 s)."""
    return (torque_ratio_max(env) > 0.9).float()


def simple_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """Only the task: commanded speed, straight line, stay seated, do not fall, smooth."""
    return {
        "track_bike_speed": RewardTermCfg(
            func=track_bike_speed, weight=2.0, params={"std": SPEED_STD, "tau": SPEED_FILTER_S}
        ),
        "on_line": RewardTermCfg(func=on_line, weight=1.0, params={"std_m": 0.3, "std_rad": 0.3}),
        "saddle_load": RewardTermCfg(func=saddle_load, weight=1.0, params={"target": 0.5}),
        # Five reward units per fall (the manager otherwise scales weights by control dt).
        "failure": RewardTermCfg(func=envs_mdp.is_terminated, weight=-5.0 / control_dt),
        "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.2),
    }


def shaped_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The simple rewards plus terms for the gait, the posture and the motor load."""
    policy_joints = SceneEntityCfg("robot", joint_names=POLICY_JOINT_REGEX)
    arms = r".*(shoulder|elbow).*"
    moving = {
        r".*hip_pitch.*": 0.5,
        r".*hip_roll.*": 0.15,
        r".*hip_yaw.*": 0.15,
        r".*knee.*": 0.6,
        r".*ankle_pitch.*": 0.4,
        r".*ankle_roll.*": 0.15,
        arms: 0.3,
    }
    return {
        **simple_rewards(control_dt),
        # Gait: real steps, no sliding foot, always one foot down, calm feet when still.
        "feet_air_time": RewardTermCfg(
            func=velocity_mdp.feet_air_time,
            weight=0.5,
            params={
                "sensor_name": "feet_floor_contact",
                "command_name": COMMAND,
                "command_threshold": MOVING,
            },
        ),
        "foot_slip": RewardTermCfg(
            func=velocity_mdp.feet_slip,
            weight=-0.25,
            params={
                "sensor_name": "feet_floor_contact",
                "command_name": COMMAND,
                "command_threshold": MOVING,
                "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
            },
        ),
        "both_feet_off": RewardTermCfg(func=both_feet_off, weight=-1.0),
        "feet_on_floor": RewardTermCfg(func=feet_on_floor_when_still, weight=0.5),
        # Posture: strict around the seated pose when still, loose legs when moving.
        "posture": RewardTermCfg(
            func=velocity_mdp.variable_posture,
            weight=0.5,
            params={
                "asset_cfg": policy_joints,
                "command_name": COMMAND,
                "std_standing": {r".*(hip|knee|ankle).*": 0.15, arms: 0.3},
                "std_walking": moving,
                "std_running": moving,
                "walking_threshold": MOVING,
                "running_threshold": 1.5,
            },
        ),
        "trunk_orientation": RewardTermCfg(
            func=sit.trunk_seated_orientation, weight=1.0, params={"std": 0.2}
        ),
        "bike_upright": RewardTermCfg(
            func=free.bike_upright, weight=1.0, params={"std": math.radians(10.0)}
        ),
        # Motors: hands only rest on the bar, no oscillation, no leaning on the torque limit.
        "arm_effort": RewardTermCfg(
            func=envs_mdp.joint_torques_l2,
            weight=-1e-3,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=sit.ARM_JOINTS)},
        ),
        "action_acc_l2": RewardTermCfg(func=envs_mdp.action_acc_l2, weight=-0.02),
        "torque_near_limit": RewardTermCfg(
            func=torque_near_limit, weight=-1.0, params={"soft": TORQUE_SOFT_LIMIT}
        ),
    }


def form_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The shaped rewards plus the riding form: trunk along the bike, legs, collisions and
    step symmetry."""
    return {
        **shaped_rewards(control_dt),
        "trunk_to_bike": RewardTermCfg(
            func=trunk_to_bike, weight=1.0, params={"std_yaw": 0.15, "std_pitch": 0.25}
        ),
        "leg_band": RewardTermCfg(
            func=leg_band,
            weight=-0.5,
            params={
                "knee_band": KNEE_OUT_BAND,
                "foot_band": FOOT_OUT_BAND,
                "scale": LEG_BAND_SCALE,
            },
        ),
        "bike_collision": RewardTermCfg(func=bike_collision, weight=-1.0),
        "step_symmetry": RewardTermCfg(
            func=step_symmetry,
            weight=0.5,
            params={"std_ratio": 0.2, "std_rad": 0.15, "std_phase": 0.15},
        ),
        # Opt-in (weight 0, which mjlab skips): the sweep's "+stride" sets STRIDE_WEIGHT.
        "foot_reach": RewardTermCfg(func=foot_reach, weight=0.0, params={"target": REACH_TARGET_M}),
        "swing_height": RewardTermCfg(
            func=swing_height,
            weight=0.0,
            params={"target": SWING_HEIGHT_M, "std": SWING_HEIGHT_STD},
        ),
    }


def steer_rewards(control_dt: float) -> dict[str, RewardTermCfg]:
    """The Form rewards with the straight line swapped for the commanded turn rate."""
    rewards = form_rewards(control_dt)
    del rewards["on_line"]
    rewards["track_bike_turn_rate"] = RewardTermCfg(
        func=track_bike_turn_rate, weight=1.0, params={"std": TURN_STD, "tau": TURN_FILTER_S}
    )
    return rewards


def glide_rewards(rewards: dict[str, RewardTermCfg]) -> dict[str, RewardTermCfg]:
    """Form or Steer rewards, changed for gliding (see the Gliding constants).

    Terms keep their names, so the sweep's sets and groups apply unchanged.
    """
    rewards = dict(rewards)
    threshold = {"min_speed": GLIDE_SPEED}
    rewards["track_bike_speed"] = dataclasses.replace(
        rewards["track_bike_speed"],
        params={"std": SPEED_STD, "tau": GLIDE_SPEED_FILTER_S, "std_ratio": GLIDE_SPEED_STD_RATIO},
    )
    rewards["saddle_load"] = dataclasses.replace(
        rewards["saddle_load"], weight=GLIDE_SADDLE_LOAD_WEIGHT
    )
    rewards["arm_effort"] = RewardTermCfg(
        func=arm_effort_except_steering,
        weight=GLIDE_ARM_EFFORT_WEIGHT,
        params={"steer_share": STEER_EFFORT_SHARE},
    )
    rewards["both_feet_off"] = dataclasses.replace(
        rewards["both_feet_off"], func=both_feet_off_slow, params=dict(threshold)
    )
    rewards["feet_air_time"] = dataclasses.replace(
        rewards["feet_air_time"],
        func=feet_air_time_glide,
        params={**rewards["feet_air_time"].params, **threshold},
    )
    # Worth as much as the step_symmetry reward it gives up while both feet are in the air.
    rewards["glide"] = RewardTermCfg(func=glide, weight=0.5, params=dict(threshold))
    return rewards


def torque_stop_termination() -> TerminationTermCfg:
    return TerminationTermCfg(
        func=torque_stop,
        params={"fraction": TORQUE_STOP_FRACTION, "after_s": TORQUE_STOP_AFTER_S},
    )


def glide_share(env) -> torch.Tensor:
    """Both feet up with the bike at GLIDE_SPEED or faster (metric; the reward's own threshold
    may differ when overridden)."""
    return both_feet_off(env) * (bike_speed(env) >= GLIDE_SPEED).float()


def trunk_bike_yaw_deg(env) -> torch.Tensor:
    return torch.rad2deg(trunk_yaw_pitch_to_bike(env)[0].abs())


def trunk_bike_pitch_deg(env) -> torch.Tensor:
    return torch.rad2deg(trunk_yaw_pitch_to_bike(env)[1].abs())


def knee_out_cm(env) -> torch.Tensor:
    return 100.0 * legs_outward(env)[0].mean(-1)


def foot_out_cm(env) -> torch.Tensor:
    return 100.0 * legs_outward(env)[1].mean(-1)


def bike_collision_sensor() -> ContactSensorCfg:
    """Every bike geom except the saddle (its slices and the retired original box), against
    any part of the robot. Visual-only geoms are listed too but never make contacts."""
    return ContactSensorCfg(
        name="bike_collision",
        primary=ContactMatch(mode="geom", pattern=r".*", entity="bike", exclude=(r"^saddle",)),
        secondary=ContactMatch(mode="subtree", pattern="robot/trunk"),
        fields=("found", "force"),
        reduce="netforce",
    )


def push_env_cfg(
    shaped: bool = False,
    play: bool = False,
    form: bool = False,
    steer: bool = False,
    glide: bool = False,
) -> ManagerBasedRlEnvCfg:
    """The push task; `steer` (the Steer task) adds the turn rate to the command and the Form
    rewards, swapping the straight line for it (`shaped` and `form` are then implied).
    `glide` (the Glide tasks) widens the speeds to 1 m/s and lets both feet leave the floor
    from GLIDE_SPEED (`form` is then implied too)."""
    form = form or glide
    # The free bike, its fall limits (bike 20 deg, trunk 35 deg) and the critic's bike state.
    cfg = free.free_sit_env_cfg(play=play)
    # Air time per foot, for the stepping reward and the step count.
    cfg.scene.sensors = tuple(
        dataclasses.replace(s, track_air_time=True) if s.name == "feet_floor_contact" else s
        for s in cfg.scene.sensors
    ) + (bike_collision_sensor(),)
    if not play:
        cfg.episode_length_s = 20.0  # a few speed changes per episode

    if steer:
        velocity_stages = STEER_GLIDE_STAGES if glide else STEER_STAGES
        stages = velocity_stages
    else:
        velocity_stages = GLIDE_STAGES if glide else SPEED_STAGES
        stages = [{**s, "ang_vel_z": (0.0, 0.0)} for s in velocity_stages]
    stage = stages[-1] if play else stages[0]
    command_cls = BikeTurnCommandCfg if steer else UniformVelocityCommandCfg
    cfg.commands = {
        COMMAND: command_cls(
            entity_name="robot",
            resampling_time_range=(3.0, 8.0),
            rel_standing_envs=STANDING_SHARE,
            heading_command=False,
            rel_heading_envs=0.0,
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=stage["lin_vel_x"], lin_vel_y=(0.0, 0.0), ang_vel_z=stage["ang_vel_z"]
            ),
        )
    }
    command_obs = ObservationTermCfg(
        func=envs_mdp.generated_commands, params={"command_name": COMMAND}
    )
    cfg.observations["actor"].terms["command"] = command_obs
    cfg.observations["critic"].terms["command"] = dataclasses.replace(command_obs)
    if steer:
        cfg.observations["critic"].terms["bike_heading"] = ObservationTermCfg(func=bike_heading_obs)
    else:
        cfg.observations["critic"].terms["bike_line"] = ObservationTermCfg(func=bike_line_obs)

    if not play:
        # One shift for the whole saddle (shared_random), new in every episode.
        cfg.events["saddle_position"] = EventTermCfg(
            mode="reset",
            func=dr.geom_pos,
            params={
                "ranges": {
                    0: (-SADDLE_SHIFT_X, SADDLE_SHIFT_X),
                    2: (-SADDLE_SHIFT_Z, SADDLE_SHIFT_Z),
                },
                "operation": "add",
                "shared_random": True,
                "asset_cfg": SceneEntityCfg("bike", geom_names=(r"saddle_surface_\d+",)),
            },
        )
        # Arm stiffness down to half (laai_push_soft_arms). Runs after sit's "pd_gains", which
        # it overrides for the arms (both scale the default gains).
        if "pd_gains" in cfg.events:
            arm_gains = cfg.events["pd_gains"].params
            cfg.events["arm_pd_gains"] = EventTermCfg(
                mode="startup",
                func=dr.pd_gains,
                params={
                    **arm_gains,
                    "kp_range": ARM_KP_RANGE,
                    "asset_cfg": SceneEntityCfg("robot", actuator_names=sit.ARM_JOINTS),
                },
            )
        # One rolling resistance for both wheels, new in every episode.
        cfg.events["wheel_friction"] = EventTermCfg(
            mode="reset",
            func=dr.joint_friction,
            params={
                "ranges": WHEEL_FRICTION_NM,
                "operation": "abs",
                "shared_random": True,
                "asset_cfg": SceneEntityCfg("bike", joint_names=("front_wheel", "rear_wheel")),
            },
        )
    control_dt = cfg.decimation * cfg.sim.mujoco.timestep
    if steer:
        cfg.rewards = steer_rewards(control_dt)
    elif form:
        cfg.rewards = form_rewards(control_dt)
    else:
        cfg.rewards = shaped_rewards(control_dt) if shaped else simple_rewards(control_dt)
    if glide:
        cfg.rewards = glide_rewards(cfg.rewards)
        cfg.terminations["torque_stop"] = torque_stop_termination()
    if not play:
        cfg.curriculum["command_vel"] = CurriculumTermCfg(
            func=velocity_mdp.commands_vel,
            params={
                "command_name": COMMAND,
                "velocity_stages": velocity_stages,
            },
        )
    if steer:  # no straight line: heading against the commanded one instead
        course = {"commanded_heading_error_deg": MetricsTermCfg(func=commanded_heading_error_deg)}
    else:
        course = {
            "bike_distance_m": MetricsTermCfg(func=bike_distance, reduce="last"),
            "lateral_deviation_m": MetricsTermCfg(func=lateral_deviation),
            "heading_error_deg": MetricsTermCfg(func=heading_error_deg),
        }
    cfg.metrics.update(
        {
            "bike_speed_m_s": MetricsTermCfg(func=bike_speed),
            "speed_error_m_s": MetricsTermCfg(func=speed_error),
            "bike_yaw_rate_rad_s": MetricsTermCfg(func=bike_yaw_rate),
            "turn_rate_error_rad_s": MetricsTermCfg(func=turn_rate_error),
            **course,
            "both_feet_off": MetricsTermCfg(func=both_feet_off),
            "glide_share": MetricsTermCfg(func=glide_share),
            "foot_slip_m_s": MetricsTermCfg(func=foot_slip_speed),
            "torque_ratio_max": MetricsTermCfg(func=torque_ratio_max, reduce="max"),
            "torque_above_90": MetricsTermCfg(func=torque_above_90),
            # Riding form (all tasks, so the Form task can be compared with the others).
            "trunk_bike_yaw_deg": MetricsTermCfg(func=trunk_bike_yaw_deg),
            "trunk_bike_pitch_deg": MetricsTermCfg(func=trunk_bike_pitch_deg),
            "knee_out_cm": MetricsTermCfg(func=knee_out_cm),
            "foot_out_cm": MetricsTermCfg(func=foot_out_cm),
            "bike_collision": MetricsTermCfg(func=bike_collision_any),
            "bike_collision_force": MetricsTermCfg(func=bike_collision_force),
            **{
                f"step_{key}_asymmetry": MetricsTermCfg(
                    func=step_asymmetry_metric, params={"key": key}
                )
                for key in ("air", "force", "phase")
            },
            "step_swing_asymmetry_deg": MetricsTermCfg(
                func=step_asymmetry_metric, params={"key": "swing"}
            ),
            "steps_tracked": MetricsTermCfg(func=step_asymmetry_metric, params={"key": "valid"}),
            "foot_reach_m": MetricsTermCfg(func=foot_reach_m),
            "swing_lift_cm": MetricsTermCfg(func=swing_lift_cm),
        }
    )
    return cfg


def push_runner_cfg(iterations: int = 3000):
    base = sit.k1_sit_ppo_runner_cfg()
    cfg = PolicyInitRunnerCfg(**{f.name: getattr(base, f.name) for f in fields(base)})
    cfg.experiment_name = "laai_push"
    cfg.max_iterations = iterations
    return cfg


for _task_id, _shaped, _form in (
    (SIMPLE_TASK_ID, False, False),
    (SHAPED_TASK_ID, True, False),
    (FORM_TASK_ID, True, True),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=push_env_cfg(shaped=_shaped, form=_form),
        play_env_cfg=push_env_cfg(shaped=_shaped, play=True, form=_form),
        rl_cfg=push_runner_cfg(),
        runner_cls=PushRunner,
    )
register_mjlab_task(
    task_id=STEER_TASK_ID,
    env_cfg=push_env_cfg(steer=True),
    play_env_cfg=push_env_cfg(play=True, steer=True),
    rl_cfg=push_runner_cfg(),
    runner_cls=PushSteerRunner,
)
for _task_id, _steer, _runner in (
    (GLIDE_TASK_ID, False, PushGlideRunner),
    (STEER_GLIDE_TASK_ID, True, PushSteerGlideRunner),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=push_env_cfg(steer=_steer, glide=True),
        play_env_cfg=push_env_cfg(play=True, steer=_steer, glide=True),
        rl_cfg=push_runner_cfg(GLIDE_ITERATIONS),
        runner_cls=_runner,
    )
