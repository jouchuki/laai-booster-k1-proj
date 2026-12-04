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

from experiments.push import symmetry
from experiments.push import task as push
from experiments.push.runner import MIRROR_CFG, PushMirrorRunner, PushRunner


def test_bike_is_free_with_steering_and_nothing_holds_it():
    model = Scene(push.push_env_cfg().scene, "cpu").compile()
    assert model.joint("bike/root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.joint("bike/steer").type[0] == mujoco.mjtJoint.mjJNT_HINGE
    names = [model.joint(i).name for i in range(model.njnt)]
    assert "bike/stand_roll" not in names and "bike/rail_x" not in names
    # Both constraints attach the hands to the bike, never the bike to the world.
    assert model.neq == 2 and (model.eq_obj1id > 0).all() and (model.eq_obj2id > 0).all()


def test_tasks_differ_only_in_their_rewards():
    simple, shaped = push.push_env_cfg(), push.push_env_cfg(shaped=True)
    symmetric = push.push_env_cfg(rewards="simple_symmetric")
    saddle = push.push_env_cfg(rewards="simple_weight_on_saddle")
    assert set(simple.rewards) == {
        "track_bike_speed",
        "on_line",
        "saddle_load",
        "failure",
        "action_rate_l2",
    }
    assert set(simple.rewards) < set(shaped.rewards) and len(shaped.rewards) == 15
    assert set(symmetric.rewards) == set(simple.rewards) | {"foot_balance"}
    # Weight-On-Saddle: the simple rewards, only the saddle target raised from 50% to 75%.
    assert set(saddle.rewards) == set(simple.rewards)
    assert simple.rewards["saddle_load"].params == {"target": 0.5}
    assert saddle.rewards["saddle_load"].params == {"target": 0.75}
    for name, term in simple.rewards.items():
        if name != "saddle_load":
            assert saddle.rewards[name].params == term.params, name
    form = push.push_env_cfg(shaped=True, form=True)
    assert set(form.rewards) - set(shaped.rewards) == {
        "trunk_to_bike",
        "leg_band",
        "bike_collision",
        "step_symmetry",
    }
    for name, term in shaped.rewards.items():
        assert form.rewards[name].weight == term.weight
    for other in (shaped, symmetric, saddle, form):
        for name, term in simple.rewards.items():
            assert other.rewards[name].weight == term.weight
        for part in ("terminations", "events", "metrics", "curriculum", "commands"):
            assert set(getattr(simple, part)) == set(getattr(other, part)), part
        actor = other.observations["actor"].terms
        assert simple.observations["actor"].terms.keys() == actor.keys()
    assert push.TASK_IDS["form"] == push.FORM_TASK_ID
    for task_id in push.TASK_IDS.values():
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


def test_foot_balance_pays_for_equal_floor_time_only(env):
    env.reset()
    sensor = env.scene.sensors["feet_floor_contact"]
    assert sensor.primary_names == ["left_ankle_roll_link", "right_ankle_roll_link"]
    term = push.foot_balance(None, env)
    params = {"std": push.FOOT_BALANCE_STD, "tau": push.FOOT_SHARE_S}
    found = sensor.data.found

    def run(pattern, seconds):
        """Feed per-step (left, right) foot contacts, repeating `pattern`."""
        term.reset()
        steps = round(seconds / env.step_dt)
        for i in range(steps):
            found[:] = torch.tensor(pattern[i % len(pattern)], dtype=found.dtype)
            reward = term(env, **params)
        return reward

    one_foot = run([(0, 1)], 2.0)  # left held up for 2 s, right pushing
    assert (one_foot < 0.05).all()
    # Alternating at one step per second: each foot down for half a second in turn.
    half = round(0.5 / env.step_dt)
    alternating = run([(1, 0)] * half + [(0, 1)] * half, 6.0)
    assert (alternating > 0.8).all()
    both_down = run([(1, 1)], 2.0)
    assert torch.allclose(both_down, torch.ones(2))
    env.reset()


def test_mirror_task_is_simple_trained_with_mirrored_samples():
    assert load_runner_cls(push.SIMPLE_MIRROR_TASK_ID) is PushMirrorRunner
    assert issubclass(PushMirrorRunner, PushRunner)
    assert load_rl_cfg(push.SIMPLE_MIRROR_TASK_ID).experiment_name == "laai_push"
    simple = push.push_env_cfg()
    for name, term in simple.rewards.items():
        assert term.weight == push.push_env_cfg(rewards="simple").rewards[name].weight
    assert MIRROR_CFG["use_data_augmentation"] and not MIRROR_CFG["use_mirror_loss"]
    from rsl_rl.utils.utils import resolve_callable

    assert resolve_callable(MIRROR_CFG["data_augmentation_func"]) is symmetry.mirror


def test_mirror_swaps_sides_and_flips_lateral_quantities(env):
    from tensordict import TensorDict

    joints = list(env.action_manager.get_term("joint_pos").target_names)
    perm, sign = symmetry.joint_mirror(joints)
    i, j = joints.index("left_hip_roll_joint"), joints.index("right_hip_roll_joint")
    assert perm[i] == j and perm[j] == i and sign[i] == sign[j] == -1.0
    k = joints.index("left_knee_pitch_joint")
    assert perm[k] == joints.index("right_knee_pitch_joint") and sign[k] == 1.0
    # The legs' seated pose is its own mirror image (the arms' is not: welded to the grips).
    robot = env.scene["robot"]
    default = robot.data.default_joint_pos[0, robot.find_joints(joints, preserve_order=True)[0]]
    mirrored = default[perm] * torch.tensor(sign)
    legs = [n for n, name in enumerate(joints) if any(p in name for p in ("hip", "knee", "ankle"))]
    assert torch.allclose(mirrored[legs], default[legs], atol=1e-4)

    # The IMU frame is the trunk's, x along the bike, z up: y is the side-to-side axis.
    model = env.sim.mj_model
    assert model.site("robot/imu").bodyid[0] == model.body("robot/trunk").id
    assert model.site("robot/imu").quat.tolist() == [1.0, 0.0, 0.0, 0.0]
    env.reset()
    env.step(torch.zeros(2, 20))
    from mjlab.utils.lab_api.math import matrix_from_quat

    trunk = matrix_from_quat(robot.data.root_link_quat_w)
    bike = matrix_from_quat(env.scene["bike"].data.root_link_quat_w)
    assert ((trunk[..., 0] * bike[..., 0]).sum(-1) > 0.95).all(), "trunk x along the bike"
    assert (trunk[..., 2, 2] > 0.95).all(), "trunk z up"

    obs = TensorDict(env.observation_manager.compute(), batch_size=[2])
    actions = torch.randn(2, 20)
    both, both_actions = symmetry.mirror(env, obs=obs, actions=actions)
    assert both.batch_size[0] == 4 and both_actions.shape == (4, 20)
    assert torch.equal(both["actor"][:2], obs["actor"]) and torch.equal(both_actions[:2], actions)
    twice, twice_actions = symmetry.mirror(env, obs=both[2:], actions=both_actions[2:])
    assert torch.allclose(twice["actor"][2:], obs["actor"]), "mirroring twice is the identity"
    assert torch.allclose(twice["critic"][2:], obs["critic"])
    assert torch.allclose(twice_actions[2:], actions)
    # The newest command frame (actor 87-89): forward speed kept, sideways and turn flipped.
    command = torch.tensor([[0.3, 0.1, 0.2]]).repeat(2, 1)
    obs["actor"][:, 87:90] = command
    mirrored = symmetry.mirror(env, obs=obs)[0]["actor"][2:, 87:90]
    assert torch.allclose(mirrored, command * torch.tensor([1.0, -1.0, -1.0]))
    # An observation term without a mirror is an error, not silently left unmirrored.
    terms = dict(symmetry._TERMS)
    del symmetry._TERMS["saddle_load"]
    env._laai_mirror_maps = None
    try:
        with pytest.raises(KeyError, match="saddle_load"):
            symmetry.mirror_maps(env)
    finally:
        symmetry._TERMS.update(terms)
        env._laai_mirror_maps = None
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
    # Seated still, both feet stay down.
    assert still["left_foot_down_share"] == still["right_foot_down_share"] == 1.0
    assert still["foot_imbalance"] == 0.0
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
