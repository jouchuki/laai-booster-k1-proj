"""Glide only: the bike starts rolling, and the robot coasts as far as it can with both feet up.

The first lift tasks (experiments/push/david.py) never held a glide: the legs kept cycling and
a foot tapped the floor every half second, because a tap cost almost nothing and kept the
speed and the balance. These tasks train the glide alone, as the skill to switch to while
riding: no pushing, no speed command to follow.

Every episode starts rolling at a random speed (robot, bike and wheels), with the lift button
held throughout, so the actor's input is as in a held lift of the button tasks. The bike is not
stable by itself: without steering it falls within about 1.5 s at any speed, so the robot must
balance through the handlebar from the first moment.

  * A foot touching the floor ends the episode (after a short grace period, in which a seated
    start lifts its feet): a tap then gains nothing. So does the bike slowing to a stop.
  * The reward counts metres coasted with the feet up, plus holding the legs in a set pose,
    still, the bike upright and on its line.

Six tasks, each changing one thing against LAAI-K1-Push-Puky-David-Glide-Tucked (VARIANTS).

Trained on Hex, 2026-12-04 (3,000 iterations each), six of the six with a pose kept the feet
up for all 20 s of the evaluation and travelled about 30 m: they did not coast. Swinging the
handlebar about +-25 deg at about 1 Hz (steering speed 4.2 rad/s rms, against about 1 rad/s
for the riding policies' balance) drove the bike forward, from 1.5 to 2.4 m/s, like a plasma
car. Only the still-legs task coasted, about 6 m before it stopped. The second glide set
(the *_no_push variants) closes that: a penalty on the steering speed, and the episode ends
once the bike is 0.2 m/s faster than when the feet had to be up (the end of the
grace period: a kick off the floor before that is a real push). Each changes one thing against
LAAI-K1-Push-Puky-David-Glide-Tucked-No-Steer-Push.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields

import torch
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.registry import register_mjlab_task
from tensordict import TensorDict

from experiments.push import david
from experiments.push import task as push
from experiments.push.runner import PushRunner

MAX_ITERATIONS = 3000
START_SPEEDS = (0.8, 2.0)  # m/s, drawn per episode
GLIDE_END_SPEED = 0.3  # m/s: slower than this, the glide is over
GRACE_S = 1.0  # a seated start has this long to lift its feet; nothing ends the episode before
START_TUCKED_SHARE = 0.5  # of the episodes start with the legs already in the pose
POSE_STD = 0.3  # rad: every leg joint this far from the pose leaves 37% of the pose reward
# Legs stretched forward instead of tucked: by kinematics the soles are about 10 cm up, the
# feet 29 cm ahead of the trunk (seated: 5 cm).
FORWARD_POSE = {"hip_pitch": -0.4, "knee_pitch": -0.3}
EVAL_START_SPEEDS = (1.0, 1.5, 2.0)
EVAL_WHEEL_FRICTION_NM = 0.3  # the middle of the training range, the same for every run
EVAL_SECONDS = 20.0
# The second set. A steering speed of 4.2 rad/s (the handlebar swing) costs 0.1 * 4.2^2 = 1.8
# per second, more than the 1.5 m/s glide earns; the riding policies' balance (about 1 rad/s)
# costs 0.1 per second.
STEER_PENALTY = 0.1
MAX_SPEED_GAIN = 0.2  # m/s over the speed at the end of the grace period


# --- Rewards and terminations --------------------------------------------------------------------
def fell(env) -> torch.Tensor:
    """The episode ended in a fall (bike down, or the robot off the seat): not by a foot on the
    floor or by the glide running out, which cost nothing but the rest of the glide."""
    done = env.termination_manager
    return (done.get_term("bike_fell") | done.get_term("fell_off_seat")).float()


def metres_coasted(env) -> torch.Tensor:
    """The bike's forward speed while no foot is on the floor: summed over time, the distance
    glided (the reward manager multiplies by the control step)."""
    gliding = (~push._feet_down(env).any(-1)).float()
    return push.bike_speed(env).clamp(min=0.0) * gliding


def still_legs_raised(env, clearance: float, leg_speed: float) -> torch.Tensor:
    """For the task without a set pose: feet `clearance` up and off the floor, times still legs."""
    return david.lift_static(env, clearance, leg_speed, base=0.0)


def leg_speed_l2(env) -> torch.Tensor:
    return push.leg_joint_speed(env).square()


def feet_on_floor_share(env) -> torch.Tensor:
    return push._feet_down(env).float().mean(-1)


def _after_grace(env, grace_s: float) -> torch.Tensor:
    return env.episode_length_buf * env.step_dt > grace_s


def foot_touched(env, grace_s: float) -> torch.Tensor:
    return push._feet_down(env).any(-1) & _after_grace(env, grace_s)


def glide_over(env, speed: float, grace_s: float) -> torch.Tensor:
    return (push.bike_speed(env) < speed) & _after_grace(env, grace_s)


def sped_up(env, gain: float, grace_s: float) -> torch.Tensor:
    """The bike is `gain` faster than when the grace period ended. A coasting bike only slows
    down: getting faster with the feet up takes something else, such as swinging the handlebar.
    A kick off the floor during the grace period (feet still allowed down) is a real push, so
    the reference is the speed at the end of it, not the start speed."""
    speed = push.bike_speed(env)
    in_grace = ~_after_grace(env, grace_s)
    ref = getattr(env, "_glide_reference_speed", None)
    if ref is None or ref.shape != speed.shape:
        ref = speed.clone()
        env._glide_reference_speed = ref
    ref.copy_(torch.where(in_grace, speed, ref))
    return (speed > ref + gain) & ~in_grace


@dataclass(frozen=True)
class Variant:
    task_id: str
    pose: dict | None = dataclasses.field(default_factory=lambda: david.LIFT_POSE)
    start_posed_share: float = START_TUCKED_SHARE
    end_on_touch: bool = True
    start_speeds: tuple[float, float] = START_SPEEDS
    eval_speeds: tuple[float, ...] = EVAL_START_SPEEDS
    steer_penalty: float = 0.0  # weight on the steering speed squared
    max_speed_gain: float | None = None  # m/s of speed gained that ends the episode


_ID = "LAAI-K1-Push-Puky-David-Glide-"
VARIANTS = {
    # The base: tucked pose, a touch ends the episode, half the starts already tucked.
    "tucked": Variant(_ID + "Tucked"),
    # Only balance: every episode starts with the legs already tucked.
    "start_tucked": Variant(_ID + "Tucked-Start-Tucked", start_posed_share=1.0),
    # No set pose: feet up and legs still, wherever they are. Every start is seated.
    "still": Variant(_ID + "Still-Legs", pose=None, start_posed_share=0.0),
    "forward": Variant(_ID + "Legs-Forward", pose=FORWARD_POSE),
    # A touch costs a penalty instead of ending the episode.
    "touch_penalty": Variant(_ID + "Tucked-Touch-Penalty", end_on_touch=False),
    "fast": Variant(
        _ID + "Tucked-Up-To-2-5mps", start_speeds=(0.8, 2.5), eval_speeds=(1.0, 1.5, 2.0, 2.5)
    ),
    # The second set: no driving the bike with the handlebar. The base is tucked_no_push.
    "tucked_no_push": Variant(
        _ID + "Tucked-No-Steer-Push", steer_penalty=STEER_PENALTY, max_speed_gain=MAX_SPEED_GAIN
    ),
    "still_no_push": Variant(
        _ID + "Still-Legs-No-Steer-Push",
        pose=None,
        start_posed_share=0.0,
        steer_penalty=STEER_PENALTY,
        max_speed_gain=MAX_SPEED_GAIN,
    ),
    "forward_no_push": Variant(
        _ID + "Legs-Forward-No-Steer-Push",
        pose=FORWARD_POSE,
        steer_penalty=STEER_PENALTY,
        max_speed_gain=MAX_SPEED_GAIN,
    ),
    # A third of the penalty: does balance need more steering than the base allows?
    "tucked_no_push_soft": Variant(
        _ID + "Tucked-No-Steer-Push-Soft", steer_penalty=0.03, max_speed_gain=MAX_SPEED_GAIN
    ),
    # Each fix alone.
    "tucked_steer_only": Variant(_ID + "Tucked-Steer-Penalty", steer_penalty=STEER_PENALTY),
    "tucked_gain_only": Variant(_ID + "Tucked-No-Speed-Gain", max_speed_gain=MAX_SPEED_GAIN),
}


def glide_rewards(variant: Variant, control_dt: float) -> dict[str, RewardTermCfg]:
    shaped = push.shaped_rewards(control_dt)
    kept = (
        "on_line",
        "saddle_load",
        "trunk_orientation",
        "bike_upright",
        "action_rate_l2",
        "action_acc_l2",
        "arm_effort",
        "torque_near_limit",
    )
    rewards = {name: shaped[name] for name in kept}
    # Five reward units per fall, as the push tasks' failure term.
    rewards["fall"] = RewardTermCfg(func=fell, weight=-5.0 / control_dt)
    rewards["metres_coasted"] = RewardTermCfg(func=metres_coasted, weight=1.0)
    rewards["leg_speed"] = RewardTermCfg(func=leg_speed_l2, weight=-0.1)
    if variant.pose is None:
        rewards["legs"] = RewardTermCfg(
            func=still_legs_raised,
            weight=2.0,
            params={"clearance": david.HOLD_CLEARANCE, "leg_speed": david.STATIC_LEG_SPEED},
        )
    else:
        rewards["legs"] = RewardTermCfg(
            func=david.leg_pose_match, weight=2.0, params={"pose": variant.pose, "std": POSE_STD}
        )
    if not variant.end_on_touch:
        rewards["foot_on_floor"] = RewardTermCfg(func=feet_on_floor_share, weight=-2.0)
    if variant.steer_penalty:
        rewards["steer_rate"] = RewardTermCfg(
            func=david.steer_rate_l2, weight=-variant.steer_penalty
        )
    return rewards


def glide_env_cfg(name: str, play: bool = False):
    variant = VARIANTS[name]
    cfg = push.push_env_cfg(play=play)
    cfg.episode_length_s = 20.0
    cfg.rewards = glide_rewards(variant, cfg.decimation * cfg.sim.mujoco.timestep)
    command = cfg.commands[push.COMMAND]
    inherited = {f.name: getattr(command, f.name) for f in fields(command)}
    inherited.update(rel_standing_envs=0.0, resampling_time_range=(1e6, 1e6))
    command = david.LiftCommandCfg(
        **inherited,
        lift_rate=0.0,
        always_lift=True,
        rolling_start_share=1.0,
        start_pose=variant.pose,
        start_pose_share=variant.start_posed_share,
    )
    command.ranges = dataclasses.replace(command.ranges, lin_vel_x=variant.start_speeds)
    cfg.commands[push.COMMAND] = command
    cfg.curriculum.pop("command_vel", None)  # the start speeds do not change during training
    if variant.end_on_touch:
        cfg.terminations["foot_touched"] = TerminationTermCfg(
            func=foot_touched, params={"grace_s": GRACE_S}
        )
    cfg.terminations["glide_over"] = TerminationTermCfg(
        func=glide_over, params={"speed": GLIDE_END_SPEED, "grace_s": GRACE_S}
    )
    if variant.max_speed_gain is not None:
        cfg.terminations["sped_up"] = TerminationTermCfg(
            func=sped_up, params={"gain": variant.max_speed_gain, "grace_s": GRACE_S}
        )
    cfg.metrics["steer_rate_rad_s"] = MetricsTermCfg(func=david.steer_rate)
    cfg.metrics["arm_torque_ratio"] = MetricsTermCfg(func=push.arm_torque_ratio_mean)
    cfg.metrics["leg_joint_speed_rad_s"] = MetricsTermCfg(func=push.leg_joint_speed)
    cfg.metrics["feet_on_floor_share"] = MetricsTermCfg(func=feet_on_floor_share)
    return cfg


def glide_runner_cfg():
    cfg = push.push_runner_cfg()
    cfg.max_iterations = MAX_ITERATIONS
    return cfg


# --- Evaluation ----------------------------------------------------------------------------------
@torch.inference_mode()
def _glide(env, policy, device, num_envs, seed, speed) -> dict:
    """One episode per world from a seated rolling start at `speed`; `policy` None: zero actions."""
    command = env.command_manager.get_term(push.COMMAND).cfg
    command.ranges.lin_vel_x = (speed, speed)
    obs, _ = env.reset(seed=seed)
    zero = torch.zeros(num_envs, env.action_manager.total_action_dim, device=device)
    live = torch.ones(num_envs, dtype=torch.bool, device=device)
    steps = torch.zeros(num_envs, device=device)
    distance = torch.zeros(num_envs, device=device)
    glided = torch.zeros(num_envs, device=device)  # metres with both feet off the floor
    longest, run = torch.zeros_like(glided), torch.zeros_like(glided)
    totals = {
        name: torch.zeros(num_envs, device=device)
        for name in (
            "feet_off",
            "lower_foot",
            "leg_speed",
            "arm_torque",
            "torque_above_90",
            "steer_rate2",
        )
    }
    gain = torch.zeros(num_envs, device=device)  # the most the bike got faster than `speed`
    arm_max = torch.zeros(num_envs, device=device)
    ended = {
        name: torch.zeros(num_envs, dtype=torch.bool, device=device)
        for name in ("bike_fell", "fell_off_seat", "foot_touched", "glide_over", "sped_up")
    }
    for _ in range(env.max_episode_length):
        actions = zero if policy is None else policy(TensorDict(obs, batch_size=[num_envs]))
        obs, _, terminated, truncated, _ = env.step(actions)
        finished = live & (terminated | truncated)
        for name, flags in ended.items():
            if name in env.termination_manager._term_names:
                flags |= finished & env.termination_manager.get_term(name)
        live &= ~finished  # a world that just finished has been reset
        on = live.float()
        off = (~push._feet_down(env).any(-1)) & live
        step_m = push.bike_speed(env).clamp(min=0.0) * env.step_dt
        steps += on
        distance = torch.where(live, push.bike_distance(env), distance)
        glided += off.float() * step_m
        run = torch.where(off, run + step_m, torch.zeros_like(run))
        longest = torch.maximum(longest, run)
        totals["feet_off"] += off.float()
        totals["lower_foot"] += on * david.foot_height(env).min(-1).values
        totals["leg_speed"] += on * push.leg_joint_speed(env)
        totals["arm_torque"] += on * push.arm_torque_ratio_mean(env)
        totals["torque_above_90"] += on * push.torque_above_90(env)
        totals["steer_rate2"] += on * david.steer_rate_l2(env)
        gain = torch.where(live, torch.maximum(gain, push.bike_speed(env) - speed), gain)
        arm_max = torch.where(
            live, torch.maximum(arm_max, push.arm_torque_ratio(env).max(-1).values), arm_max
        )
        if not live.any():
            break
    n = steps.clamp(min=1.0)
    mean = {name: float((total / n).mean()) for name, total in totals.items()}
    return {
        "command_mps": speed,  # the start speed
        "seconds": float((steps * env.step_dt).mean()),
        "distance_m": float(distance.mean()),
        "glided_m": float(glided.mean()),
        "longest_glide_m": float(longest.mean()),
        "fall_fraction": float((ended["bike_fell"] | ended["fell_off_seat"]).float().mean()),
        "foot_touched_fraction": float(ended["foot_touched"].float().mean()),
        "rolled_out_fraction": float(ended["glide_over"].float().mean()),
        "sped_up_fraction": float(ended["sped_up"].float().mean()),
        "max_speed_gain_mps": float(gain.mean()),
        "steer_rate_rms_rad_s": mean["steer_rate2"] ** 0.5,
        "feet_off_share": mean["feet_off"],
        "lower_foot_height_cm": 100.0 * mean["lower_foot"],
        "leg_joint_speed_rad_s": mean["leg_speed"],
        "arm_torque_ratio_mean": mean["arm_torque"],
        "arm_torque_ratio_max": float(arm_max.max()),
        "torque_above_90_share": mean["torque_above_90"],
    }


def evaluate_glide(policy, device, name: str, *, speeds=None, num_envs=32, seed=12345) -> dict:
    """Glide distance per start speed, for `policy` and for zero actions: every world starts
    seated (feet on the floor) and rolling, without pushes or sensor noise, on the nominal
    saddle and one rolling resistance."""
    from mjlab.envs import ManagerBasedRlEnv

    cfg = glide_env_cfg(name)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = EVAL_SECONDS
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")
    cfg.events["wheel_friction"].params["ranges"] = (EVAL_WHEEL_FRICTION_NM,) * 2
    cfg.commands[push.COMMAND].start_pose_share = 0.0
    env = ManagerBasedRlEnv(cfg, device=str(device))
    speeds = VARIANTS[name].eval_speeds if speeds is None else speeds
    try:
        return {
            "seed": seed,
            "episodes_per_speed": num_envs,
            "episode_seconds": EVAL_SECONDS,
            "wheel_friction_nm": EVAL_WHEEL_FRICTION_NM,
            "policy": [_glide(env, policy, device, num_envs, seed, v) for v in speeds],
            "zero_action": [_glide(env, None, device, num_envs, seed, v) for v in speeds],
        }
    finally:
        env.close()


def _runner(name: str) -> type[PushRunner]:
    class GlideRunner(PushRunner):
        def evaluate(self, policy) -> dict:
            return evaluate_glide(policy, self.device, name)

    GlideRunner.__name__ = GlideRunner.__qualname__ = f"GlideRunner_{name}"
    return GlideRunner


RUNNERS = {name: _runner(name) for name in VARIANTS}

for _name, _variant in VARIANTS.items():
    # W&B refuses run tags (the task ID) of more than 64 characters.
    assert len(_variant.task_id) <= 64, f"task ID too long for a W&B tag: {_variant.task_id}"
    register_mjlab_task(
        task_id=_variant.task_id,
        env_cfg=glide_env_cfg(_name),
        play_env_cfg=glide_env_cfg(_name, play=True),
        rl_cfg=glide_runner_cfg(),
        runner_cls=RUNNERS[_name],
    )
