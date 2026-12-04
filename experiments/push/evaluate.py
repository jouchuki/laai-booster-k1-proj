"""The same test for every push task: fixed speed commands, deterministic actions.

Every world gets one 10 s episode per commanded speed, without pushes or sensor noise, for the
policy and for a zero-action baseline (the robot holding the seated pose, which should not
move the bike). Measurements start after `WARMUP_S`, so the start from rest is not counted.
The numbers are physical quantities, independent of the reward, so the simple and the shaped
policy can be compared row by row.

The Steer task adds turning cases (`EVAL_TURNS`: speed and turn rate), all on a 2 m radius
(experiments/push/task.py, MAX_CURVATURE). Their rows report the yaw rate against the command
and the heading against the commanded one; the straight line does not apply to them.
"""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import wrap_to_pi
from tensordict import TensorDict

EVAL_SPEEDS_MPS = (0.0, 0.2, 0.4)
EVAL_TURNS = ((0.2, 0.1), (0.2, -0.1), (0.4, 0.2), (0.4, -0.2))  # (m/s, rad/s), left positive
EVAL_SECONDS = 10.0
WARMUP_S = 2.0


class StepLengths:
    """A foot's horizontal travel from lift-off to its next touchdown (m), per step.

    A foot that slides along the floor without lifting takes no step, and a touchdown without
    a lift-off seen first (a foot in the air at the start) is not counted.
    """

    def __init__(self, down: torch.Tensor, xy: torch.Tensor):
        self.was_down = down.clone()  # (envs, feet)
        self.lift_xy = xy.clone()  # (envs, feet, 2)
        self.lifted = torch.zeros_like(self.was_down)
        self.total = torch.zeros(down.shape[0], device=down.device)
        self.count = torch.zeros_like(self.total)

    def update(self, down: torch.Tensor, xy: torch.Tensor, counted: torch.Tensor) -> None:
        """`counted` (envs, bool): whether this world's steps that land now are counted."""
        lift_off = self.was_down & ~down
        self.lift_xy = torch.where(lift_off.unsqueeze(-1), xy, self.lift_xy)
        self.lifted |= lift_off
        landed = down & ~self.was_down & self.lifted
        self.lifted &= ~landed
        length = (xy - self.lift_xy).norm(dim=-1)
        on = counted.float()
        self.total += on * (landed * length).sum(-1)
        self.count += on * landed.sum(-1)
        self.was_down = down.clone()

    def mean(self) -> float | None:
        """Over all steps of all worlds; None when no foot completed a step."""
        n = float(self.count.sum())
        return float(self.total.sum()) / n if n else None


def _make_env(device, num_envs, seed, env_cfg=None, seconds=EVAL_SECONDS):
    # Import here to avoid a cycle during task registration.
    from experiments.push.task import push_env_cfg

    # The scene, sensors and terminations are the same for every push task; `env_cfg` is for
    # a task whose command differs (the lift button's flag, experiments/push/david.py).
    cfg = (env_cfg or push_env_cfg)()
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = seconds
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")  # the nominal saddle, so every run is the same test
    cfg.curriculum = {}
    return ManagerBasedRlEnv(cfg, device=str(device))


@torch.inference_mode()
def _run(env, policy, device, num_envs, seed, speed, turn=0.0, lift=None, warmup_s=WARMUP_S):
    """One episode per world at one commanded speed and turn rate; `policy` None means zero
    actions. `lift` (start, seconds) presses the lift button once, in a task that has it."""
    from experiments.push import task as push

    lift_term = env.command_manager.get_term(push.COMMAND)
    command = lift_term.cfg
    if hasattr(command, "lift_rate"):
        command.lift_rate = 0.0  # no random lifts: only the press below
        command.rolling_start_share = 0.0  # every evaluation episode starts from rest
    if lift is not None:
        from experiments.push import david

        lift_steps = [round(t / env.step_dt) for t in (lift[0], lift[0] + lift[1])]
        after_step = lift_steps[1] + round(david.EVAL_AFTER_LIFT_S / env.step_dt)
        lift_totals = {
            name: torch.zeros(num_envs, device=device)
            for name in (
                "steps",
                "feet_off",
                "clearance",
                "leg_speed",
                "bike_speed",
                "after_steps",
                "after_error",
            )
        }
    command.rel_standing_envs = 0.0
    command.ranges.lin_vel_x = (speed, speed)
    command.ranges.ang_vel_z = (turn, turn)
    obs, _ = env.reset(seed=seed)
    zero = torch.zeros(num_envs, env.action_manager.total_action_dim, device=device)
    complete = torch.zeros(num_envs, dtype=torch.bool, device=device)
    success = torch.zeros_like(complete)
    was_down = push._feet_down(env)
    step_lengths = StepLengths(was_down, push.foot_xy(env))
    measured = torch.zeros(num_envs, device=device)  # steps counted after the warm-up
    totals = {
        name: torch.zeros(num_envs, device=device)
        for name in (
            "speed",
            "speed_error",
            "yaw_rate",
            "yaw_rate_error",
            "saddle_load",
            "both_feet_off",
            "foot_slip",
            "action_change",
            "torque_above_90",
            "arm_torque",
            "leg_joint_speed",
            "touchdowns",
            "left_foot_down",
            "right_foot_down",
            "bike_collision",
            "trunk_bike_yaw",
            "knee_out",
            "foot_out",
        )
    }
    # Step asymmetry only means something while both feet have a current step.
    step_totals = {k: torch.zeros(num_envs, device=device) for k in ("air", "force", "phase")}
    step_count = torch.zeros(num_envs, device=device)
    distance = torch.zeros(num_envs, device=device)
    lateral = torch.zeros(num_envs, device=device)
    heading = torch.zeros(num_envs, device=device)
    drift = torch.zeros(num_envs, device=device)  # heading against the commanded one (deg)
    bike_falls = torch.zeros_like(complete)
    torque_max = torch.zeros(num_envs, device=device)
    arm_torque_max = torch.zeros(num_envs, device=device)
    warmup_steps = round(warmup_s / env.step_dt)
    for step in range(env.max_episode_length):
        if lift is not None and step == lift_steps[0]:
            lift_term.start_lift(lift[1])
        actions = zero if policy is None else policy(TensorDict(obs, batch_size=[num_envs]))
        obs, _, terminated, truncated, _ = env.step(actions)
        finished = ~complete & (terminated | truncated)
        success |= finished & truncated & ~terminated
        bike_falls |= finished & env.termination_manager.get_term("bike_fell")
        complete |= finished
        # A world that just finished has been reset: its state belongs to a new episode.
        live = ~complete
        down = push._feet_down(env)
        step_lengths.update(down, push.foot_xy(env), live & (step >= warmup_steps))
        if step >= warmup_steps:
            on = live.float()
            measured += on
            totals["speed"] += on * push.bike_speed(env)
            totals["speed_error"] += on * push.speed_error(env)
            totals["yaw_rate"] += on * push.bike_yaw_rate(env)
            totals["yaw_rate_error"] += on * (turn - push.bike_yaw_rate(env)).abs()
            totals["saddle_load"] += on * push.saddle_vertical_load_fraction(env)
            totals["both_feet_off"] += on * push.both_feet_off(env)
            totals["foot_slip"] += on * push.foot_slip_speed(env)
            totals["action_change"] += on * push.sit.action_change(env)
            totals["torque_above_90"] += on * push.torque_above_90(env)
            totals["arm_torque"] += on * push.arm_torque_ratio_mean(env)
            totals["leg_joint_speed"] += on * push.leg_joint_speed(env)
            totals["touchdowns"] += on * (down & ~was_down).sum(-1)
            totals["left_foot_down"] += on * down[:, 0]
            totals["right_foot_down"] += on * down[:, 1]
            totals["bike_collision"] += on * push.bike_collision_any(env)
            totals["trunk_bike_yaw"] += on * push.trunk_bike_yaw_deg(env)
            totals["knee_out"] += on * push.knee_out_cm(env)
            totals["foot_out"] += on * push.foot_out_cm(env)
            asym = push.StepTracker.of(env).asymmetry()
            counted = on * asym["valid"].float()
            step_count += counted
            for key, total in step_totals.items():
                total += counted * asym[key]
            # After the warm-up: settling into the saddle at the start briefly hits a limit.
            peak = torch.maximum(torque_max, push.torque_ratio_max(env))
            torque_max = torch.where(live, peak, torque_max)
            arm_peak = torch.maximum(arm_torque_max, push.arm_torque_ratio(env).max(-1).values)
            arm_torque_max = torch.where(live, arm_peak, arm_torque_max)
        if lift is not None:
            on = live.float()
            if lift_steps[0] <= step < lift_steps[1]:
                lift_totals["steps"] += on
                lift_totals["feet_off"] += on * push.both_feet_off(env)
                lift_totals["clearance"] += on * david.foot_height(env).min(-1).values
                lift_totals["leg_speed"] += on * push.leg_joint_speed(env)
                lift_totals["bike_speed"] += on * push.bike_speed(env)
            elif step >= after_step:
                lift_totals["after_steps"] += on
                lift_totals["after_error"] += on * push.speed_error(env)
        distance = torch.where(live, push.bike_distance(env), distance)
        lateral = torch.where(live, push.lateral_deviation(env), lateral)
        heading = torch.where(live, push.heading_error_deg(env), heading)
        target = turn * (step + 1) * env.step_dt  # every world starts heading along x
        off = wrap_to_pi(env.scene["bike"].data.heading_w - target).abs()
        drift = torch.where(live, torch.rad2deg(off), drift)
        was_down = down
        if complete.all():
            break
    steps = measured.clamp(min=1.0)
    mean = {name: float((total / steps).mean()) for name, total in totals.items()}
    # Per world first: one world on its left foot and one on its right are not balanced.
    imbalance = (totals["left_foot_down"] - totals["right_foot_down"]).abs() / steps
    stepped = step_count > 0
    step_mean = {
        key: float((total[stepped] / step_count[stepped]).mean()) if stepped.any() else None
        for key, total in step_totals.items()
    }
    straight = turn == 0.0  # the line only means something when going straight

    def on_line(value):
        return float(value.mean()) if straight else None

    lift_row = {}
    if lift is not None:

        def lift_mean(name, steps):  # over the worlds still riding at that point
            counted = lift_totals[steps] > 0
            if not counted.any():
                return None
            return float((lift_totals[name][counted] / lift_totals[steps][counted]).mean())

        height = lift_mean("clearance", "steps")
        lift_row = {
            "lift_start_s": lift[0],
            "lift_seconds": lift[1],
            "lift_feet_off_share": lift_mean("feet_off", "steps"),
            "lift_lower_foot_height_cm": None if height is None else 100.0 * height,
            "lift_leg_joint_speed_rad_s": lift_mean("leg_speed", "steps"),
            "lift_bike_speed_mps": lift_mean("bike_speed", "steps"),
            "speed_error_after_lift_mps": lift_mean("after_error", "after_steps"),
        }
    return {
        "command_mps": speed,
        "command_yaw_rate_rad_s": turn,
        "success_fraction": float(success.float().mean()),
        "mean_speed_mps": mean["speed"],
        "speed_error_mps": mean["speed_error"],
        "mean_yaw_rate_rad_s": mean["yaw_rate"],
        "yaw_rate_error_rad_s": mean["yaw_rate_error"],
        "heading_drift_deg": float(drift.mean()),
        "bike_fall_fraction": float(bike_falls.float().mean()),
        "distance_m": on_line(distance),
        "lateral_deviation_m": on_line(lateral),
        "heading_error_deg": on_line(heading),
        "saddle_load": mean["saddle_load"],
        "both_feet_off_share": mean["both_feet_off"],
        "foot_slip_mps": mean["foot_slip"],
        "steps_per_second": mean["touchdowns"] / env.step_dt,
        "left_foot_down_share": mean["left_foot_down"],
        "right_foot_down_share": mean["right_foot_down"],
        "foot_imbalance": float(imbalance.mean()),
        "step_length_m": step_lengths.mean(),  # None when no foot stepped
        "action_change": mean["action_change"],
        "torque_ratio_max": float(torque_max.max()),
        "torque_above_90_share": mean["torque_above_90"],
        # The arms got hot on the robot: their mean and largest torque as a share of the limit.
        "arm_torque_ratio_mean": mean["arm_torque"],
        "arm_torque_ratio_max": float(arm_torque_max.max()),
        "leg_joint_speed_rad_s": mean["leg_joint_speed"],
        "bike_collision_share": mean["bike_collision"],
        "trunk_bike_yaw_deg": mean["trunk_bike_yaw"],
        "knee_out_cm": mean["knee_out"],
        "foot_out_cm": mean["foot_out"],
        # None when no world stepped with both feet (e.g. sitting still, zero actions).
        "step_air_asymmetry": step_mean["air"],
        "step_force_asymmetry": step_mean["force"],
        "step_phase_asymmetry": step_mean["phase"],
        **lift_row,
    }


def evaluate_policy(
    policy,
    device,
    *,
    speeds=EVAL_SPEEDS_MPS,
    turns=(),
    lifts=(),
    env_cfg=None,
    seconds=EVAL_SECONDS,
    warmup_s=WARMUP_S,
    lift_start_s=None,
    lift_seconds=None,
    num_envs=32,
    seed=12345,
):
    """Results per commanded speed (straight), then per (speed, turn rate) in `turns`, then per
    speed in `lifts` (straight, with one press of the lift button), for `policy` and for zero
    actions. `env_cfg` builds the task's environment configuration when its command differs
    from the push tasks' (experiments/push/david.py)."""
    from experiments.push.task import MAX_CURVATURE

    cases = [(v, 0.0, None) for v in speeds] + [(v, w, None) for v, w in turns]
    if lifts:
        from experiments.push.david import EVAL_LIFT_SECONDS, EVAL_LIFT_START_S

        start = EVAL_LIFT_START_S if lift_start_s is None else lift_start_s
        held = EVAL_LIFT_SECONDS if lift_seconds is None else lift_seconds
        cases += [(v, 0.0, (start, held)) for v in lifts]
    for v, w, _ in cases:
        if abs(w) > MAX_CURVATURE * abs(v) + 1e-9:
            raise ValueError(f"turn rate {w} rad/s at {v} m/s is tighter than the task's cap")
    env = _make_env(device, num_envs, seed, env_cfg, seconds)
    try:
        return {
            "seed": seed,
            "episodes_per_speed": num_envs,
            "episode_seconds": seconds,
            "warmup_seconds": warmup_s,
            "policy": [
                _run(env, policy, device, num_envs, seed, *case, warmup_s) for case in cases
            ],
            "zero_action": [
                _run(env, None, device, num_envs, seed, *case, warmup_s) for case in cases
            ],
        }
    finally:
        env.close()
