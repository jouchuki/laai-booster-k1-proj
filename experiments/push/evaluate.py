"""The same test for every push task: fixed speed commands, deterministic actions.

Every world gets one 10 s episode per commanded speed, without pushes or sensor noise, for the
policy and for a zero-action baseline (the robot holding the seated pose, which should not
move the bike). Measurements start after `WARMUP_S`, so the start from rest is not counted.
The numbers are physical quantities, independent of the reward, so the simple and the shaped
policy can be compared row by row.

The Steer task adds turning cases (`EVAL_TURNS`: speed and turn rate), all on a 2 m radius
(experiments/push/task.py, MAX_CURVATURE). Their rows report the yaw rate against the command
and the heading against the commanded one; the straight line does not apply to them.

The Steer tasks also ride a figure 8 (`figure_eight`): two 2.5 m loops, left then right, that
touch where the bike starts. A pure-pursuit follower (`PathFollower`) turns the bike's pose
into the same commands a joystick gives, a fixed speed and a turn rate, so the policy needs
nothing new; it reports how far the bike strays from the path and how much of it it rides.

The Glide tasks add faster rows (GLIDE_EVAL_SPEEDS_MPS) and report, per row, the share of
time with both feet up while the bike is at least as fast as the run's glide threshold. Their
test also keeps the training's torque stop: a motor past 90% of its limit ends the episode,
which counts as a failure.
"""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import wrap_to_pi
from tensordict import TensorDict

EVAL_SPEEDS_MPS = (0.0, 0.2, 0.4)
EVAL_TURNS = ((0.2, 0.1), (0.2, -0.1), (0.4, 0.2), (0.4, -0.2))  # (m/s, rad/s), left positive
EVAL_SECONDS = 10.0
WARMUP_S = 2.0
GLIDE_EVAL_SPEEDS_MPS = (0.8, 1.2)  # the Glide tasks' extra rows: around the glide threshold

# --- The figure-8 course ---------------------------------------------------------------------
FIGURE_EIGHT_RADIUS_M = 2.5  # each loop; MAX_CURVATURE (0.5/m) allows 2 m at the tightest
FIGURE_EIGHT_SPEED_MPS = 0.4
FIGURE_EIGHT_LOOKAHEAD_M = 0.8  # pure pursuit: aim at the path point this far ahead
FIGURE_EIGHT_SPACING_M = 0.02  # path points
FIGURE_EIGHT_MARGIN_S = 20.0  # time beyond the commanded speed's lap time
FIGURE_EIGHT_TRACE_EVERY = 10  # control steps between saved positions of world 0


def figure_eight_path(radius: float, spacing: float = FIGURE_EIGHT_SPACING_M) -> torch.Tensor:
    """Points (N, 2) of a figure 8 from the origin, heading along +x: first a loop to the left
    around (0, r), counter-clockwise, then a loop to the right around (0, -r), clockwise."""
    n = max(8, round(2 * math.pi * radius / spacing))
    theta = torch.linspace(0.0, 2 * math.pi, n + 1, dtype=torch.float64)[:-1]
    left = torch.stack([radius * torch.sin(theta), radius * (1 - torch.cos(theta))], -1)
    right = torch.stack([radius * torch.sin(theta), -radius * (1 - torch.cos(theta))], -1)
    end = torch.zeros(1, 2, dtype=torch.float64)
    return torch.cat([left, right, end]).float()


class PathFollower:
    """Pure pursuit along a path, per world: progress only moves forward, within a short window,
    so the crossing at the middle of the 8 never makes it jump to the other loop."""

    def __init__(self, path: torch.Tensor, num_envs: int, lookahead: float, window: int = 25):
        self.path = path
        spacing = float((path[1:] - path[:-1]).norm(dim=-1).mean())
        self.ahead = max(1, round(lookahead / spacing))
        self.window = window
        self.index = torch.zeros(num_envs, dtype=torch.long, device=path.device)

    @property
    def last(self) -> int:
        return self.path.shape[0] - 1

    def progress(self) -> torch.Tensor:
        """Share of the path ridden (0-1)."""
        return self.index.float() / self.last

    def update(self, xy: torch.Tensor, heading: torch.Tensor):
        """Curvature to steer (1/m, positive left) and distance from the path (m)."""
        ids = (self.index.unsqueeze(-1) + torch.arange(self.window, device=xy.device)).clamp(
            max=self.last
        )
        dist = (self.path[ids] - xy.unsqueeze(1)).norm(dim=-1)
        nearest = dist.argmin(-1)
        self.index = ids.gather(1, nearest.unsqueeze(-1)).squeeze(-1)
        cross_track = dist.gather(1, nearest.unsqueeze(-1)).squeeze(-1)
        delta = self.path[(self.index + self.ahead).clamp(max=self.last)] - xy
        across = -torch.sin(heading) * delta[:, 0] + torch.cos(heading) * delta[:, 1]
        curvature = 2.0 * across / delta.square().sum(-1).clamp(min=1e-4)
        return curvature, cross_track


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


def _make_env(device, num_envs, seed, seconds=EVAL_SECONDS, torque_stop=False):
    # Import here to avoid a cycle during task registration.
    from experiments.push import task as push_task
    from experiments.push.task import push_env_cfg

    cfg = push_env_cfg()  # the scene, sensors and terminations are the same for both tasks
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = seconds
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")  # the nominal saddle, so every run is the same test
    cfg.curriculum = {}
    if torque_stop:  # as the Glide tasks train
        cfg.terminations["torque_stop"] = push_task.torque_stop_termination()
    return ManagerBasedRlEnv(cfg, device=str(device))


@torch.inference_mode()
def _run(env, policy, device, num_envs, seed, speed, turn=0.0, glide_speed=None):
    """One episode per world at one commanded speed and turn rate; `policy` None means zero
    actions."""
    from experiments.push import task as push

    command = env.command_manager.get_term(push.COMMAND).cfg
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
            "glide",
            "foot_slip",
            "action_change",
            "torque_above_90",
            "touchdowns",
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
    warmup_steps = round(WARMUP_S / env.step_dt)
    for step in range(env.max_episode_length):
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
            if glide_speed is not None:
                fast = (push.bike_speed(env) >= glide_speed).float()
                totals["glide"] += on * push.both_feet_off(env) * fast
            totals["foot_slip"] += on * push.foot_slip_speed(env)
            totals["action_change"] += on * push.sit.action_change(env)
            totals["torque_above_90"] += on * push.torque_above_90(env)
            totals["touchdowns"] += on * (down & ~was_down).sum(-1)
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
    stepped = step_count > 0
    step_mean = {
        key: float((total[stepped] / step_count[stepped]).mean()) if stepped.any() else None
        for key, total in step_totals.items()
    }
    straight = turn == 0.0  # the line only means something when going straight

    def on_line(value):
        return float(value.mean()) if straight else None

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
        # Both feet up at or above the run's glide threshold (None outside the Glide tasks).
        "glide_share": mean["glide"] if glide_speed is not None else None,
        "foot_slip_mps": mean["foot_slip"],
        "steps_per_second": mean["touchdowns"] / env.step_dt,
        "step_length_m": step_lengths.mean(),  # None when no foot stepped
        "action_change": mean["action_change"],
        "torque_ratio_max": float(torque_max.max()),
        "torque_above_90_share": mean["torque_above_90"],
        "bike_collision_share": mean["bike_collision"],
        "trunk_bike_yaw_deg": mean["trunk_bike_yaw"],
        "knee_out_cm": mean["knee_out"],
        "foot_out_cm": mean["foot_out"],
        # None when no world stepped with both feet (e.g. sitting still, zero actions).
        "step_air_asymmetry": step_mean["air"],
        "step_force_asymmetry": step_mean["force"],
        "step_phase_asymmetry": step_mean["phase"],
    }


@torch.inference_mode()
def run_figure_eight(
    env,
    policy,
    device,
    num_envs,
    seed,
    *,
    speed=FIGURE_EIGHT_SPEED_MPS,
    radius=FIGURE_EIGHT_RADIUS_M,
    glide_speed=None,
):
    """One ride per world along the figure 8, commanded by PathFollower at a fixed speed;
    `policy` None means zero actions. `env` must allow at least `figure_eight_seconds`."""
    from experiments.push import task as push

    path = figure_eight_path(radius).to(device)
    follower = PathFollower(path, num_envs, FIGURE_EIGHT_LOOKAHEAD_M)
    command = env.command_manager.get_term(push.COMMAND)
    command.cfg.rel_standing_envs = 0.0
    command.cfg.ranges.lin_vel_x = (speed, speed)
    command.cfg.ranges.ang_vel_z = (0.0, 0.0)
    command.cfg.resampling_time_range = (1e9, 1e9)  # the follower sets the command
    obs, _ = env.reset(seed=seed)
    for flag in ("is_standing_env", "is_world_env", "is_heading_env"):
        if hasattr(command, flag):
            getattr(command, flag)[:] = False
    bike = env.scene["bike"].data
    start = bike.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    zero = torch.zeros(num_envs, env.action_manager.total_action_dim, device=device)
    live = torch.ones(num_envs, dtype=torch.bool, device=device)  # not fallen, not done
    fell = torch.zeros_like(live)
    finished = torch.zeros_like(live)
    finish_time = torch.full((num_envs,), float("nan"), device=device)
    cross_sum = torch.zeros(num_envs, device=device)
    cross_max = torch.zeros(num_envs, device=device)
    totals = {
        k: torch.zeros(num_envs, device=device)
        for k in ("speed", "feet_off", "glide", "torque_above_90", "collision")
    }
    steps = torch.zeros(num_envs, device=device)
    max_turn = push.MAX_CURVATURE * speed
    trace = []
    for step in range(env.max_episode_length):
        xy = bike.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2] - start
        curvature, cross = follower.update(xy, bike.heading_w)
        command.vel_command_b[:] = 0.0
        command.vel_command_b[:, 0] = torch.where(live, speed, 0.0)
        command.vel_command_b[:, 2] = torch.where(
            live, (speed * curvature).clamp(-max_turn, max_turn), 0.0
        )
        on = live.float()
        steps += on
        cross_sum += on * cross
        cross_max = torch.where(live, torch.maximum(cross_max, cross), cross_max)
        totals["speed"] += on * push.bike_speed(env)
        totals["feet_off"] += on * push.both_feet_off(env)
        if glide_speed is not None:
            fast = (push.bike_speed(env) >= glide_speed).float()
            totals["glide"] += on * push.both_feet_off(env) * fast
        totals["torque_above_90"] += on * push.torque_above_90(env)
        totals["collision"] += on * push.bike_collision_any(env)
        if step % FIGURE_EIGHT_TRACE_EVERY == 0 and live[0]:
            trace.append([round(float(v), 3) for v in xy[0]])
        done = live & (follower.index >= follower.last - follower.ahead // 2)
        finish_time = torch.where(done, (step + 1) * env.step_dt, finish_time)
        finished |= done
        live &= ~done
        actions = zero if policy is None else policy(TensorDict(obs, batch_size=[num_envs]))
        obs, _, terminated, truncated, _ = env.step(actions)
        fell |= live & terminated
        live &= ~(terminated | truncated)
        if not live.any():
            break
    n = steps.clamp(min=1.0)

    def mean(total):
        return float((total / n).mean())

    times = finish_time[finished]
    return {
        "speed_mps": speed,
        "radius_m": radius,
        "path_length_m": 4 * math.pi * radius,
        "success_fraction": float((~fell).float().mean()),  # no fall before finishing or timeout
        "finished_fraction": float(finished.float().mean()),
        "progress": float(follower.progress().mean()),
        "finish_time_s": float(times.mean()) if times.numel() else None,
        "cross_track_mean_m": float((cross_sum / n).mean()),
        "cross_track_max_m": float(cross_max.max()),
        "mean_speed_mps": mean(totals["speed"]),
        "both_feet_off_share": mean(totals["feet_off"]),
        "glide_share": mean(totals["glide"]) if glide_speed is not None else None,
        "torque_above_90_share": mean(totals["torque_above_90"]),
        "bike_collision_share": mean(totals["collision"]),
        "trace_world0_xy": trace,  # every FIGURE_EIGHT_TRACE_EVERY control steps, m
    }


def figure_eight_seconds(speed=FIGURE_EIGHT_SPEED_MPS, radius=FIGURE_EIGHT_RADIUS_M) -> float:
    return 4 * math.pi * radius / speed + FIGURE_EIGHT_MARGIN_S


def evaluate_policy(
    policy,
    device,
    *,
    speeds=EVAL_SPEEDS_MPS,
    turns=(),
    figure_eight=False,
    glide_speed=None,
    torque_stop=False,
    num_envs=32,
    seed=12345,
):
    """Results per commanded speed (straight), then per (speed, turn rate) in `turns`, for
    `policy` and for zero actions; with `figure_eight`, also the figure-8 course. `glide_speed`
    (the Glide tasks): the bike speed from which both feet up counts as gliding."""
    from experiments.push.task import MAX_CURVATURE

    cases = [(v, 0.0) for v in speeds] + [(v, w) for v, w in turns]
    for v, w in cases:
        if abs(w) > MAX_CURVATURE * abs(v) + 1e-9:
            raise ValueError(f"turn rate {w} rad/s at {v} m/s is tighter than the task's cap")
    env = _make_env(device, num_envs, seed, torque_stop=torque_stop)
    try:
        report = {
            "seed": seed,
            "episodes_per_speed": num_envs,
            "episode_seconds": EVAL_SECONDS,
            "glide_speed_mps": glide_speed,
            "policy": [
                _run(env, policy, device, num_envs, seed, v, w, glide_speed) for v, w in cases
            ],
            "zero_action": [
                _run(env, None, device, num_envs, seed, v, w, glide_speed) for v, w in cases
            ],
        }
        if figure_eight:
            env.cfg.episode_length_s = figure_eight_seconds()
            report["figure_eight"] = {
                who: run_figure_eight(env, p, device, num_envs, seed, glide_speed=glide_speed)
                for who, p in (("policy", policy), ("zero_action", None))
            }
        return report
    finally:
        env.close()
