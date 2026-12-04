"""The push tasks: the free bike, a forward-speed command (plus a turn rate in the Steer task),
and the reward sets."""

import math

import pytest

pytest.importorskip("mjlab")

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from experiments.push import task as push
from experiments.push.runner import PushRunner


def test_bike_is_free_with_steering_and_nothing_holds_it():
    model = Scene(push.push_env_cfg().scene, "cpu").compile()
    assert model.joint("bike/root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.joint("bike/steer").type[0] == mujoco.mjtJoint.mjJNT_HINGE
    names = [model.joint(i).name for i in range(model.njnt)]
    assert "bike/stand_roll" not in names and "bike/rail_x" not in names
    # Both constraints attach the hands to the bike, never the bike to the world.
    assert model.neq == 2 and (model.eq_obj1id > 0).all() and (model.eq_obj2id > 0).all()


def test_both_tasks_differ_only_in_their_rewards():
    simple, shaped = push.push_env_cfg(), push.push_env_cfg(shaped=True)
    assert set(simple.rewards) == {
        "track_bike_speed",
        "on_line",
        "saddle_load",
        "failure",
        "action_rate_l2",
    }
    assert set(simple.rewards) < set(shaped.rewards) and len(shaped.rewards) == 15
    for name, term in simple.rewards.items():
        assert shaped.rewards[name].weight == term.weight
    for part in ("terminations", "events", "metrics", "curriculum", "commands"):
        assert set(getattr(simple, part)) == set(getattr(shaped, part)), part
    assert simple.observations["actor"].terms.keys() == shaped.observations["actor"].terms.keys()
    form = push.push_env_cfg(shaped=True, form=True)
    assert set(form.rewards) - set(shaped.rewards) == {
        "trunk_to_bike",
        "leg_band",
        "bike_collision",
        "step_symmetry",
        "foot_reach",
        "swing_height",
    }
    for name, term in shaped.rewards.items():
        assert form.rewards[name].weight == term.weight
    for part in ("terminations", "events", "metrics", "curriculum", "commands"):
        assert set(getattr(form, part)) == set(getattr(shaped, part)), part
    for task_id in (push.SIMPLE_TASK_ID, push.SHAPED_TASK_ID, push.FORM_TASK_ID):
        assert load_rl_cfg(task_id).experiment_name == "laai_push"
        assert load_runner_cls(task_id) is PushRunner
    watching = push.push_env_cfg(play=True)
    assert not watching.curriculum and "saddle_position" not in watching.events
    assert "wheel_friction" not in watching.events


def test_steer_task_swaps_the_line_for_the_turn_rate():
    from experiments.push.runner import PushSteerRunner

    form, steer = push.push_env_cfg(shaped=True, form=True), push.push_env_cfg(steer=True)
    assert set(steer.rewards) == set(form.rewards) - {"on_line"} | {"track_bike_turn_rate"}
    for name, term in steer.rewards.items():
        if name in form.rewards:
            assert form.rewards[name].weight == term.weight, name
    critic = steer.observations["critic"].terms
    assert "bike_heading" in critic and "bike_line" not in critic
    assert steer.observations["actor"].terms.keys() == form.observations["actor"].terms.keys()
    assert "lateral_deviation_m" not in steer.metrics
    assert {"commanded_heading_error_deg", "turn_rate_error_rad_s"} <= set(steer.metrics)
    command = steer.commands[push.COMMAND]
    assert isinstance(command, push.BikeTurnCommandCfg)
    assert command.ranges.ang_vel_z == push.STEER_STAGES[0]["ang_vel_z"]
    assert command.ranges.lin_vel_y == (0.0, 0.0)
    stages = steer.curriculum["command_vel"].params["velocity_stages"]
    assert stages == push.STEER_STAGES
    assert [s["lin_vel_x"] for s in stages] == [s["lin_vel_x"] for s in push.SPEED_STAGES]
    play = push.push_env_cfg(play=True, steer=True).commands[push.COMMAND]
    assert play.ranges.ang_vel_z == push.STEER_STAGES[-1]["ang_vel_z"]
    assert load_runner_cls(push.STEER_TASK_ID) is PushSteerRunner
    assert load_rl_cfg(push.STEER_TASK_ID).experiment_name == "laai_push"


def test_wheel_friction_is_one_value_per_episode_for_both_wheels():
    cfg = push.push_env_cfg(shaped=True)
    cfg.scene.num_envs = 64
    cfg.seed = 3
    cfg.events.pop("push_robot")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        model = env.sim.mj_model
        wheels = ("bike/front_wheel", "bike/rear_wheel")
        dofs = [model.jnt_dofadr[model.joint(w).id] for w in wheels]
        friction = env.sim.model.dof_frictionloss[:, dofs]
        low, high = push.WHEEL_FRICTION_NM
        assert torch.equal(friction[:, 0], friction[:, 1])  # same for both wheels
        assert (friction >= low).all() and (friction <= high).all()
        assert friction[:, 0].std() > 0.1 * (high - low)  # differs between episodes
    finally:
        env.close()


def test_arm_stiffness_reaches_down_to_soft_arms_and_legs_keep_their_range():
    cfg = push.push_env_cfg(shaped=True)
    cfg.scene.num_envs = 128
    cfg.seed = 4
    cfg.events.pop("push_robot")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        model = env.sim.mj_model
        names = [model.actuator(i).name for i in range(model.nu)]
        arms = [i for i, n in enumerate(names) if "shoulder" in n or "elbow" in n]
        legs = [i for i, n in enumerate(names) if "knee" in n or "hip" in n or "ankle" in n]
        assert len(arms) == 8 and len(legs) == 12
        default = env.sim.get_default_field("actuator_gainprm")[:, 0]
        scale = env.sim.model.actuator_gainprm[:, :, 0] / default
        low, high = push.ARM_KP_RANGE
        arm, leg = scale[:, arms], scale[:, legs]
        assert arm.min() >= low - 1e-4 and arm.max() <= high + 1e-4
        assert arm.min() < 0.6, "some worlds train with arms near half stiffness"
        assert leg.min() >= 0.85 - 1e-4 and leg.max() <= 1.15 + 1e-4, "sit's range"
    finally:
        env.close()


def test_command_is_forward_speed_only():
    command = push.push_env_cfg().commands[push.COMMAND]
    assert command.ranges.lin_vel_x == push.SPEED_STAGES[0]["lin_vel_x"]
    assert command.ranges.lin_vel_y == command.ranges.ang_vel_z == (0.0, 0.0)
    assert command.rel_standing_envs == push.STANDING_SHARE and not command.heading_command


@pytest.fixture(scope="module")
def env():
    cfg = push.push_env_cfg(shaped=True)
    cfg.scene.num_envs = 2
    cfg.seed = 42
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")
    cfg.events.pop("wheel_friction")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    yield env
    env.close()


def test_rollout_keeps_the_walk_interface_and_zero_actions_do_not_move_the_bike(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (2, 690)
    actions = torch.zeros(2, 20)
    for _ in range(100):
        obs, reward, terminated, _, _ = env.step(actions)
        assert torch.isfinite(reward).all() and torch.isfinite(obs["actor"]).all()
        assert not terminated.any()
    # The command reaches the actor: each term keeps its own 10-frame history, so the
    # command (after 2 x 3 x 10 IMU values) is at 60-89, newest last.
    newest = obs["actor"][:, 87:90]
    assert torch.allclose(newest[:, 0], push.speed_command(env))
    assert torch.allclose(newest[:, 1:], torch.zeros(2, 2))
    assert push.bike_speed(env).abs().max() < 0.05
    assert (push.torque_ratio(env) <= 1.0 + 1e-5).all()


def test_speed_reward_pays_for_the_commanded_speed_only(env):
    env.reset()
    term = env.reward_manager.get_term_cfg("track_bike_speed")
    command = env.command_manager.get_term(push.COMMAND)
    command.vel_command_b[:, 0] = 0.3
    rewards = {}
    for speed in (0.0, 0.3, 0.6):
        term.func.reset()
        term.func.filtered[:] = speed  # as after rolling at this speed for a while
        velocity = torch.zeros(2, 6)
        velocity[:, 0] = speed
        env.scene["bike"].write_root_link_velocity_to_sim(velocity)
        env.sim.forward()
        rewards[speed] = term.func(env, **term.params)
    assert torch.allclose(rewards[0.3], torch.ones(2), atol=1e-4)
    assert (rewards[0.0] < 0.05).all() and (rewards[0.6] < 0.05).all()
    env.reset()


def test_line_reward_falls_with_sideways_drift_and_turning(env):
    env.reset()
    term = env.reward_manager.get_term_cfg("on_line")
    assert torch.allclose(term.func(env, **term.params), torch.ones(2), atol=1e-3)
    pose = env.scene["bike"].data.root_link_pose_w.clone()
    pose[0, 1] += 0.3  # one world: 30 cm beside the line
    half = torch.tensor(0.15)  # the other: turned 0.3 rad away from it
    pose[1, 3:7] = torch.tensor([half.cos(), 0.0, 0.0, half.sin()])
    env.scene["bike"].write_root_link_pose_to_sim(pose)
    env.sim.forward()
    reward = term.func(env, **term.params)
    assert torch.allclose(reward, torch.full((2,), math.exp(-1.0)), atol=0.02)
    assert push.lateral_deviation(env)[0] == pytest.approx(0.3, abs=1e-3)
    assert push.heading_error_deg(env)[1] == pytest.approx(math.degrees(0.3), abs=0.1)
    env.reset()


def test_saddle_moves_as_one_piece_within_its_range():
    cfg = push.push_env_cfg()
    cfg.scene.num_envs = 4
    cfg.seed = 3
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        bike = env.scene["bike"]
        ids, _ = bike.find_geoms(r"saddle_surface_\d+")
        geoms = bike.indexing.geom_ids[ids]
        nominal = env.sim.get_default_field("geom_pos")[geoms]
        seen = []
        for _ in range(3):
            env.reset()
            shift = env.sim.model.geom_pos[:, geoms] - nominal
            assert torch.allclose(shift, shift[:, :1].expand_as(shift), atol=1e-6), "one piece"
            assert shift[..., 0].abs().max() <= push.SADDLE_SHIFT_X + 1e-6
            assert shift[..., 2].abs().max() <= push.SADDLE_SHIFT_Z + 1e-6
            assert shift[..., 1].abs().max() < 1e-6, "never sideways"
            seen.append(shift[:, 0].clone())
        assert not torch.allclose(seen[0], seen[1]), "new in every episode"
        assert seen[0][:, 0].unique().numel() > 1, "differs between worlds"
        actions = torch.zeros(4, 20)
        for _ in range(100):  # the robot settles onto the moved saddle without falling
            _, reward, terminated, _, _ = env.step(actions)
            assert torch.isfinite(reward).all() and not terminated.any()
    finally:
        env.close()


def test_evaluation_reports_each_speed_for_policy_and_zero_actions():
    from experiments.push.evaluate import evaluate_policy

    def zero(obs):
        return torch.zeros(obs.batch_size[0], 20)

    report = evaluate_policy(zero, "cpu", speeds=(0.0, 0.2), turns=((0.2, 0.1),), num_envs=2)
    assert [row["command_mps"] for row in report["policy"]] == [0.0, 0.2, 0.2]
    assert [row["command_yaw_rate_rad_s"] for row in report["policy"]] == [0.0, 0.0, 0.1]
    assert report["policy"] == report["zero_action"], "a zero policy is the baseline itself"
    still, moving, turning = report["zero_action"]
    # Zero actions do not turn the bike either: it falls behind the commanded heading.
    assert turning["lateral_deviation_m"] is None and moving["lateral_deviation_m"] is not None
    assert abs(turning["mean_yaw_rate_rad_s"]) < 0.01
    assert turning["yaw_rate_error_rad_s"] == pytest.approx(0.1, abs=0.01)
    assert turning["heading_drift_deg"] == pytest.approx(math.degrees(0.1 * 10.0), abs=3.0)
    assert moving["heading_drift_deg"] < 3.0
    with pytest.raises(ValueError):
        evaluate_policy(zero, "cpu", speeds=(), turns=((0.2, 0.2),), num_envs=2)
    assert still["success_fraction"] == moving["success_fraction"] == 1.0
    assert still["speed_error_mps"] < 0.02
    assert moving["speed_error_mps"] == pytest.approx(0.2, abs=0.02), "the baseline stays put"
    assert moving["torque_ratio_max"] < 0.9
    assert still["step_length_m"] is None and moving["step_length_m"] is None, "no steps"


def test_step_length_is_the_travel_in_the_air_from_lift_off_to_touchdown():
    from experiments.push.evaluate import StepLengths

    def feet(left, right):
        return torch.tensor([[left, right]])

    def xy(left_x, right_x):
        return torch.tensor([[[left_x, 0.1], [right_x, -0.1]]])

    yes = torch.tensor([True])
    # Right foot in the air at the start: its first touchdown has no lift-off, so no step.
    tracker = StepLengths(feet(True, False), xy(0.0, 0.0))
    tracker.update(feet(True, True), xy(0.0, 0.05), yes)
    assert tracker.mean() is None
    # The left foot slides 0.1 m along the floor: no step either.
    tracker.update(feet(True, True), xy(0.1, 0.05), yes)
    assert tracker.mean() is None
    # It lifts at x = 0.1 and lands at x = 0.4: a 0.3 m step.
    tracker.update(feet(False, True), xy(0.1, 0.05), yes)
    tracker.update(feet(False, True), xy(0.3, 0.05), yes)
    tracker.update(feet(True, True), xy(0.4, 0.05), yes)
    assert tracker.mean() == pytest.approx(0.3)
    # The right foot steps 0.1 m, but outside the counted time: the mean stays 0.3 m.
    tracker.update(feet(True, False), xy(0.4, 0.05), yes)
    tracker.update(feet(True, True), xy(0.4, 0.15), torch.tensor([False]))
    assert tracker.mean() == pytest.approx(0.3)
    # Counted, it makes the mean (0.3 + 0.1) / 2.
    tracker.update(feet(True, False), xy(0.4, 0.15), yes)
    tracker.update(feet(True, True), xy(0.4, 0.25), yes)
    assert tracker.mean() == pytest.approx(0.2)


@pytest.fixture(scope="module")
def steer_env():
    cfg = push.push_env_cfg(steer=True)
    cfg.scene.num_envs = 64
    cfg.seed = 5
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")
    cfg.events.pop("wheel_friction")
    cfg.commands[push.COMMAND].ranges.ang_vel_z = (-1.0, 1.0)  # wider than the cap allows
    env = ManagerBasedRlEnv(cfg, device="cpu")
    yield env
    env.close()


def test_turn_command_is_capped_by_the_speed(steer_env):
    env = steer_env
    env.reset()
    command = env.command_manager.get_term(push.COMMAND)
    command._resample_command(torch.arange(env.num_envs))
    speed, turn = command.vel_command_b[:, 0], command.vel_command_b[:, 2]
    assert (turn.abs() <= push.MAX_CURVATURE * speed.abs() + 1e-6).all()
    assert (turn > 0).any() and (turn < 0).any()
    assert command.vel_command_b[:, 1].abs().max() == 0.0


def test_turn_reward_and_commanded_heading(steer_env):
    env = steer_env
    env.reset()
    term = env.reward_manager.get_term_cfg("track_bike_turn_rate")
    command = env.command_manager.get_term(push.COMMAND)
    command.vel_command_b[:] = 0.0
    command.vel_command_b[:, 0] = 0.3
    command.vel_command_b[:, 2] = 0.15
    rewards = {}
    for rate in (0.0, 0.15, 0.3):
        term.func.reset()
        term.func.filtered[:] = rate  # as after turning at this rate for a while
        velocity = torch.zeros(env.num_envs, 6)
        velocity[:, 5] = rate
        env.scene["bike"].write_root_link_velocity_to_sim(velocity)
        env.sim.forward()
        rewards[rate] = term.func(env, **term.params)
    assert torch.allclose(rewards[0.15], torch.ones(env.num_envs), atol=1e-3)
    assert (rewards[0.0] < 0.15).all() and (rewards[0.3] < 0.15).all()
    # The commanded heading integrates the command; a bike that does not turn falls behind it.
    heading = push.CommandedHeading.of(env, update=False)
    heading.reset()
    for k in range(50):
        env.common_step_counter += 1  # one control step per update, without stepping physics
        push.CommandedHeading.of(env)
    assert torch.allclose(heading.target, torch.full((env.num_envs,), 50 * env.step_dt * 0.15))
    error = push.bike_heading_obs(env)[:, 0]
    start = env.scene["bike"].data.heading_w
    assert torch.allclose(error, start - heading.target, atol=1e-4)
    term.func.reset()
    assert (heading.target == 0).all()
    env.reset()


@pytest.fixture(scope="module")
def form_env():
    cfg = push.push_env_cfg(shaped=True, form=True)
    cfg.scene.num_envs = 2
    cfg.seed = 7
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")
    cfg.events.pop("wheel_friction")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    yield env
    env.close()


def test_seated_form_costs_nothing_and_touches_only_saddle_and_bar(form_env):
    env = form_env
    env.reset()
    sensor = env.scene.sensors["bike_collision"]
    assert not any(name.startswith("saddle") for name in sensor.primary_names)
    assert {"seat_post_collision", "main_tube_front", "front_wheel"} <= set(sensor.primary_names)
    for _ in range(50):
        _, reward, terminated, _, _ = env.step(torch.zeros(2, 20))
        assert torch.isfinite(reward).all() and not terminated.any()
    assert (push.bike_collision_any(env) == 0).all()
    knee, foot = push.legs_outward(env)
    assert ((knee > 0.0) & (knee < 0.04)).all() and ((foot > 0.0) & (foot < 0.08)).all()
    for name in ("leg_band", "bike_collision"):
        term = env.reward_manager.get_term_cfg(name)
        assert (term.func(env, **term.params) == 0).all(), name
    term = env.reward_manager.get_term_cfg("trunk_to_bike")
    assert (term.func(env, **term.params) > 0.85).all()


def test_trunk_to_bike_falls_when_the_trunk_turns_away_from_the_bike(form_env):
    env = form_env
    env.reset()
    pose = env.scene["robot"].data.root_link_pose_w.clone()
    half = torch.tensor(0.15)  # world 0: trunk turned 0.3 rad about the vertical
    turn = torch.tensor([half.cos(), 0.0, 0.0, half.sin()])
    from mjlab.utils.lab_api.math import quat_mul

    pose[0, 3:7] = quat_mul(turn.unsqueeze(0), pose[0:1, 3:7])[0]
    env.scene["robot"].write_root_link_pose_to_sim(pose)
    env.sim.forward()
    yaw, _ = push.trunk_yaw_pitch_to_bike(env)
    assert yaw[0].abs() == pytest.approx(0.3, abs=0.03) and yaw[1].abs() < 0.01
    term = env.reward_manager.get_term_cfg("trunk_to_bike")
    reward = term.func(env, **term.params)
    assert reward[0] < 0.1 and reward[1] > 0.9
    env.reset()


def _walk(tracker, steps, dt, right_offset, right_force=0.3, right_range=0.4):
    """Feed a gait: each foot 0.4 s down then 0.2 s up; right shifted by `right_offset` s."""
    for k in range(steps):
        t = k * dt
        down = torch.tensor([[(t % 0.6) < 0.4, ((t - right_offset) % 0.6) < 0.4]])
        force = torch.tensor([[0.3, right_force]])
        swing_l = 0.4 * math.sin(math.pi * ((t - 0.4) % 0.6) / 0.2) if not down[0, 0] else 0.0
        phase_r = (t - right_offset - 0.4) % 0.6
        swing_r = right_range * math.sin(math.pi * phase_r / 0.2) if not down[0, 1] else 0.0
        q = torch.tensor([[[swing_l] * 3, [swing_r] * 3]])
        tracker.advance(dt, down=down, force=force, q=q)


def test_step_tracker_scores_alternating_steps_as_symmetric(form_env):
    def tracker():
        t = push.StepTracker(form_env)  # built for the fixture's 2 worlds; keep world 0
        for name, value in vars(t).items():
            if isinstance(value, torch.Tensor) and value.shape[:1] == (2,):
                setattr(t, name, value[:1].clone())
        return t

    even = tracker()
    _walk(even, 200, 0.02, right_offset=0.3)
    a = even.asymmetry()
    assert a["valid"].all()
    assert a["phase"].item() < 0.05 and a["air"].item() < 0.05 and a["force"].item() < 0.01
    assert a["swing"].item() < 0.02

    together = tracker()  # both feet step at once: same form, but no time offset
    _walk(together, 200, 0.02, right_offset=0.0)
    assert together.asymmetry()["phase"].item() > 0.4

    lopsided = tracker()  # right foot pushes harder and swings less
    _walk(lopsided, 200, 0.02, right_offset=0.3, right_force=0.6, right_range=0.1)
    b = lopsided.asymmetry()
    assert b["force"].item() > 0.3 and b["swing"].item() > 0.2


def test_glide_tasks_lift_the_feet_off_penalty_from_the_glide_speed():
    for steer in (False, True):
        cfg = push.push_env_cfg(steer=steer, glide=True)
        rewards = cfg.rewards
        assert rewards["both_feet_off"].weight == -1.0
        assert rewards["both_feet_off"].params == {"min_speed": push.GLIDE_SPEED}
        assert rewards["glide"].params == {"min_speed": push.GLIDE_SPEED}
        assert rewards["feet_air_time"].params["min_speed"] == push.GLIDE_SPEED
        assert ("on_line" in rewards) != steer
        stages = cfg.curriculum["command_vel"].params["velocity_stages"]
        assert [s["lin_vel_x"][1] for s in stages] == [0.3, 0.6, 1.0, 1.5]
        assert stages[-1]["step"] < push.GLIDE_ITERATIONS * 24
        top = stages[-1]["ang_vel_z"] if steer else (0.0, 0.0)
        assert top[1] <= push.MAX_CURVATURE * 1.0
        assert cfg.commands[push.COMMAND].ranges.lin_vel_x == (0.15, 0.3)
        play = push.push_env_cfg(steer=steer, glide=True, play=True)
        assert play.commands[push.COMMAND].ranges.lin_vel_x == (0.15, 1.5)
        # Average speed over 2 s, saddle twice, arms for steering, the torque stop.
        assert rewards["track_bike_speed"].params["tau"] == push.GLIDE_SPEED_FILTER_S
        assert rewards["saddle_load"].weight == 2.0
        assert rewards["arm_effort"].func is push.arm_effort_except_steering
        assert rewards["arm_effort"].weight == 5 * push.shaped_rewards(0.02)["arm_effort"].weight
        assert "torque_stop" in cfg.terminations
    assert "torque_stop" not in push.push_env_cfg(steer=True).terminations
    assert load_rl_cfg(push.GLIDE_TASK_ID).max_iterations == push.GLIDE_ITERATIONS
    # The other tasks keep the penalty at every speed.
    assert push.push_env_cfg(steer=True).rewards["both_feet_off"].func is push.both_feet_off
    assert load_runner_cls(push.GLIDE_TASK_ID).glide
    assert load_runner_cls(push.STEER_GLIDE_TASK_ID).turns


def test_glide_terms_depend_on_bike_speed_and_command(form_env, monkeypatch):
    env = form_env
    off = torch.ones(2)
    monkeypatch.setattr(push, "both_feet_off", lambda env: off)
    monkeypatch.setattr(push, "bike_speed", lambda env: torch.tensor([0.3, 0.7]))
    monkeypatch.setattr(push, "speed_command", lambda env: torch.tensor([0.8, 0.8]))
    assert push.both_feet_off_slow(env, 0.5).tolist() == [1.0, 0.0]
    assert push.glide(env, 0.5).tolist() == [0.0, 1.0]
    monkeypatch.setattr(push, "speed_command", lambda env: torch.tensor([0.8, 0.3]))
    assert push.glide(env, 0.5).tolist() == [0.0, 0.0], "a slow command is no time to glide"


def test_figure_eight_path_and_follower_trace_the_eight():
    from experiments.push.evaluate import PathFollower, figure_eight_path

    r = 2.5
    path = figure_eight_path(r)
    assert path[0].tolist() == [0.0, 0.0] and path[-1].tolist() == [0.0, 0.0]
    assert path[:, 1].max() == pytest.approx(2 * r, abs=1e-3)
    assert path[:, 1].min() == pytest.approx(-2 * r, abs=1e-3)
    assert (path[1:] - path[:-1]).norm(dim=-1).sum() == pytest.approx(4 * math.pi * r, rel=1e-3)
    # A kinematic bike at 0.4 m/s steered by the follower, the turn rate capped as in training.
    follower = PathFollower(path, 1, lookahead=0.8)
    xy, heading, v, dt = torch.zeros(1, 2), torch.zeros(1), 0.4, 0.02
    worst = 0.0
    for _ in range(int(4 * math.pi * r / v / dt) + 500):
        curvature, cross = follower.update(xy, heading)
        worst = max(worst, float(cross))
        turn = (v * curvature).clamp(-push.MAX_CURVATURE * v, push.MAX_CURVATURE * v)
        heading = heading + turn * dt
        xy = xy + v * dt * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        if follower.index[0] >= follower.last - follower.ahead // 2:
            break
    assert follower.progress()[0] > 0.95
    assert worst < 0.15, "the follower keeps a perfect bike on the path"


def test_figure_eight_course_reports_zero_actions_going_nowhere():
    from experiments.push import evaluate

    def zero(obs):
        return torch.zeros(obs.batch_size[0], 20)

    env = evaluate._make_env("cpu", 2, 3, seconds=3.0)
    try:
        course = evaluate.run_figure_eight(env, zero, "cpu", 2, 3, glide_speed=0.5)
    finally:
        env.close()
    assert course["success_fraction"] == 1.0
    assert course["finished_fraction"] == 0.0 and course["finish_time_s"] is None
    assert course["progress"] < 0.01 and course["cross_track_mean_m"] < 0.05
    assert course["glide_share"] == 0.0 and course["trace_world0_xy"]


def test_imported_actor_inputs_that_never_varied_get_a_neutral_spread():
    from rsl_rl.modules.normalization import EmpiricalNormalization

    from experiments.push.runner import UNSEEN_INPUT_SPREAD, rescale_unseen_inputs

    normalizer = EmpiricalNormalization(3)
    normalizer.train()
    normalizer.update(torch.tensor([[0.2, 0.0, 1.0], [0.4, 0.0, -1.0]]))
    assert normalizer._std[0, 1] == 0.0  # like the turn rate in the straight tasks
    before = normalizer(torch.tensor([[0.3, 0.15, 0.0]]))
    assert before[0, 1] == pytest.approx(15.0)  # 0.15 / eps: far outside the other inputs
    assert rescale_unseen_inputs(normalizer) == 1
    after = normalizer(torch.tensor([[0.3, 0.15, 0.0]]))
    assert after[0, 1] == pytest.approx(0.15 / (UNSEEN_INPUT_SPREAD + normalizer.eps))
    assert after[0, 0] == before[0, 0] and after[0, 2] == before[0, 2]
    assert normalizer(torch.zeros(1, 3))[0, 1] == 0.0  # an input that stays zero still is


def test_air_time_pays_in_full_while_gliding_and_as_before_otherwise(form_env, monkeypatch):
    env = form_env
    stepping = torch.tensor([1.0, 1.0])  # one foot within 0.05-0.5 s, for both worlds
    monkeypatch.setattr(push.velocity_mdp, "feet_air_time", lambda env, **kw: stepping)
    monkeypatch.setattr(push, "glide", lambda env, min_speed: torch.tensor([1.0, 0.0]))
    reward = push.feet_air_time_glide(env, 0.5, sensor_name="feet_floor_contact")
    assert reward.tolist() == [2.0, 1.0], "a glide earns both feet; stepping is unchanged"


def test_speed_tolerance_grows_with_the_command(form_env, monkeypatch):
    env = form_env
    term = push.track_bike_speed(None, env)
    monkeypatch.setattr(push, "bike_speed", lambda env: torch.tensor([0.0, 1.2]))
    monkeypatch.setattr(push, "speed_command", lambda env: torch.tensor([0.2, 1.5]))
    term.filtered[:] = torch.tensor([0.05, 1.2])
    reward = term(env, std=0.15, tau=1e9, std_ratio=0.2)  # tau: keep the filtered speed
    # 0.15 m/s off at 0.2 m/s uses the 0.15 floor; 0.3 m/s off at 1.5 m/s uses 20% of 1.5.
    assert reward.tolist() == pytest.approx([math.exp(-1.0), math.exp(-1.0)])


def test_arm_effort_charges_pushing_on_the_bar_but_barely_steering(form_env, monkeypatch):
    env = form_env
    arms = {
        j: torch.zeros(1, 2)
        for j in ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")
    }
    monkeypatch.setattr(push, "_arm_torques", lambda env: arms)
    arms["shoulder_pitch"] = torch.tensor([[10.0, -10.0]])  # opposite: turning the bar
    steering = push.arm_effort_except_steering(env, 0.2)
    arms["shoulder_pitch"] = torch.tensor([[10.0, 10.0]])  # the same way: pushing on it
    pushing = push.arm_effort_except_steering(env, 0.2)
    assert steering.item() == pytest.approx(0.2 * 200.0) and pushing.item() == 200.0
    arms["elbow_pitch"] = torch.tensor([[3.0, 0.0]])
    assert push.arm_effort_except_steering(env, 0.2).item() == 209.0


def test_arm_torques_find_both_sides_of_each_arm_joint(form_env):
    env = form_env
    env.reset()
    torques = push._arm_torques(env)
    names = [n.rsplit("/", 1)[-1] for n in env.scene["robot"].actuator_names]
    for joint, ids in env._laai_arm_index.items():
        assert [names[i] for i in ids] == [
            next(n for n in names if f"{side}_{joint}" in n) for side in ("left", "right")
        ]
        assert torques[joint].shape == (env.num_envs, 2)


def test_torque_stop_waits_for_the_first_second(form_env, monkeypatch):
    env = form_env
    monkeypatch.setattr(push, "torque_ratio", lambda env: torch.tensor([[0.95], [0.85]]))
    env.episode_length_buf[:] = 10  # 0.2 s: still settling
    assert not push.torque_stop(env, 0.9, 1.0).any()
    env.episode_length_buf[:] = 100
    assert push.torque_stop(env, 0.9, 1.0).tolist() == [True, False]
    env.episode_length_buf[:] = 0


def test_step_tracker_measures_reach_at_touchdown_and_swing_lift(form_env):
    t = push.StepTracker(form_env)
    for name, value in vars(t).items():
        if isinstance(value, torch.Tensor) and value.shape[:1] == (2,):
            setattr(t, name, value[:1].clone())
    dt = 0.02
    for k in range(120):
        phase = (k * dt) % 0.6  # 0.4 s down, then a 0.2 s swing
        down = phase < 0.4
        swing = math.sin(math.pi * (phase - 0.4) / 0.2) if not down else 0.0
        # Left: lands 10 cm ahead, lifts 9 cm. Right: lands 15 cm behind, lifts 3 cm.
        ahead = torch.tensor([[0.10 - 0.25 * phase, -0.15 - 0.1 * phase]])
        height = torch.tensor([[0.05 + 0.09 * swing, 0.05 + 0.03 * swing]])
        t.advance(
            dt,
            down=torch.tensor([[down, down]]),
            force=torch.tensor([[0.3, 0.3]]),
            q=torch.zeros(1, 2, 3),
            ahead=ahead,
            height=height,
        )
    s = t.stride()
    assert s["valid"].all()
    assert s["reach"][0].tolist() == pytest.approx([0.10, -0.15], abs=1e-4)
    assert s["lift"][0].tolist() == pytest.approx([0.09, 0.03], abs=0.005)


def test_stride_terms_are_opt_in_for_the_tasks_and_the_sweep():
    from experiments.push import sweep

    form = push.push_env_cfg(shaped=True, form=True)
    assert form.rewards["foot_reach"].params == {"target": push.REACH_TARGET_M}
    assert form.rewards["swing_height"].params["target"] == push.SWING_HEIGHT_M
    assert form.rewards["foot_reach"].weight == form.rewards["swing_height"].weight == 0.0
    assert {"foot_reach_m", "swing_lift_cm"} <= set(form.metrics)
    assert sweep.SETS["stride"] == ("foot_reach", "swing_height")
    assert not set(sweep.SETS["stride"]) & set(sweep.parse_set("all"))
    assert sweep.OPT_IN_WEIGHTS == dict.fromkeys(sweep.SETS["stride"], push.STRIDE_WEIGHT)
    defaults = {name: term.weight for name, term in form.rewards.items()}
    plain, stride = sweep.make_stage(
        "sets", "plain=all-step_symmetry,stride=all-step_symmetry+stride"
    )
    assert "foot-reach" not in " ".join(sweep.overrides(plain, defaults))
    args = sweep.overrides(stride, defaults)
    for term in ("foot-reach", "swing-height"):
        assert args[args.index(f"--env.rewards.{term}.weight") + 1] == "0.5"
    saddle = {c.name: c for c in sweep.make_stage("weights", "all-step_symmetry+stride")}
    args = sweep.overrides(saddle["saddle_load-x2"], defaults)
    assert args[args.index("--env.rewards.foot-reach.weight") + 1] == "0.5"
    assert args[args.index("--env.rewards.saddle-load.weight") + 1] == "2"
    glide = push.push_env_cfg(steer=True, glide=True).rewards
    assert glide["foot_reach"].weight == 0.0, "gliding keeps its rewards"
