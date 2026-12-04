"""David's push tasks: higher speeds and the lift button (experiments/push/david.py)."""

import pytest

pytest.importorskip("mjlab")

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from experiments.push import david
from experiments.push import task as push
from experiments.push.evaluate import evaluate_policy
from experiments.push.runner import PushRunner, row_tag


def test_tasks_have_their_rewards_speeds_and_button():
    shaped = set(push.shaped_rewards(0.02))
    eight = set(push.simple_rewards(0.02)) | {"both_feet_off", "posture", "effort"}
    expected = {
        "fast": (eight, 1.5, False),
        "lift": (eight, 1.0, True),
        "shaped_lift": (shaped, 1.5, True),
    }
    for name, (terms, top_speed, button) in expected.items():
        variant = david.VARIANTS[name]
        cfg = load_env_cfg(variant.task_id)
        assert set(cfg.rewards) == terms
        command = cfg.commands[push.COMMAND]
        assert command.ranges.lin_vel_x == (0.15, 0.6)  # the first stage
        stages = cfg.curriculum["command_vel"].params["velocity_stages"]
        assert stages[-1]["lin_vel_x"] == (0.15, top_speed)
        assert isinstance(command, david.LiftCommandCfg) == button
        play = load_env_cfg(variant.task_id, play=True).commands[push.COMMAND]
        assert play.ranges.lin_vel_x == (0.15, top_speed)
        if button:
            assert command.lift_rate == david.LIFT_RATE and play.lift_rate == 0.0
        assert issubclass(load_runner_cls(variant.task_id), PushRunner)
        rl_cfg = load_rl_cfg(variant.task_id)
        assert rl_cfg.max_iterations == david.MAX_ITERATIONS
        assert rl_cfg.experiment_name == "laai_push"


def test_shaped_lift_changes_only_the_speed_and_foot_terms():
    shaped, lifted = push.shaped_rewards(0.02), david.shaped_lift_rewards(0.02)
    assert set(shaped) == set(lifted)
    changed = {name for name in shaped if shaped[name].func is not lifted[name].func}
    assert changed == {"track_bike_speed", "both_feet_off"}
    for name in changed:
        assert shaped[name].weight == lifted[name].weight


def test_second_set_goes_faster_with_the_stricter_lift():
    form = set(push.form_rewards(0.02)) - {"step_symmetry"}
    expected = {
        "fast_2_5": (set(david.eight_rewards(0.02)), 2.5, 5000, False),
        "shaped_hold": (set(push.shaped_rewards(0.02)), 2.5, 5000, True),
        "elena_hold": (form, 2.5, 5000, True),
    }
    for name, (terms, top_speed, iterations, button) in expected.items():
        variant = david.VARIANTS[name]
        cfg = load_env_cfg(variant.task_id)
        assert set(cfg.rewards) == terms and len(form) == 18
        play = load_env_cfg(variant.task_id, play=True).commands[push.COMMAND]
        assert play.ranges.lin_vel_x == (0.15, top_speed)
        assert load_rl_cfg(variant.task_id).max_iterations == iterations
        assert isinstance(play, david.LiftCommandCfg) == button
        params = cfg.rewards["track_bike_speed"].params
        if button:
            assert params["clearance"] == david.HOLD_CLEARANCE
            assert params["hold"] == (david.HOLD_LEG_SPEED, david.HOLD_ROLLING_SHARE)
        assert {"arm_torque_ratio", "leg_joint_speed_rad_s"} <= set(cfg.metrics)
    # The first set keeps its lift, so its runs replay as trained.
    first = load_env_cfg(david.SHAPED_LIFT_TASK_ID).rewards["track_bike_speed"].params
    assert "hold" not in first and first["clearance"] == david.LIFT_CLEARANCE


def test_lift_hold_needs_raised_feet_still_legs_and_a_rolling_bike(env):
    env.reset()
    _command(env, [1.0, 1.0])
    env.step(torch.zeros(2, 20))
    # Seated with the feet on the floor: nothing, however still the legs are.
    assert torch.allclose(david.lift_hold(env, 0.1, 1.0, 0.5), torch.zeros(2))
    assert push.arm_torque_ratio(env).shape == (2, 8)
    assert (push.leg_joint_speed(env) >= 0).all()
    env.reset()


def test_pose_and_rolling_start_tasks_change_one_thing_each():
    base = load_env_cfg(david.SHAPED_HOLD_TASK_ID)
    pose = load_env_cfg(david.SHAPED_POSE_TASK_ID)
    rolling = load_env_cfg(david.SHAPED_ROLLING_TASK_ID)
    assert set(pose.rewards) == set(rolling.rewards) == set(base.rewards)
    params = pose.rewards["track_bike_speed"].params
    assert (
        params["pose"] == (david.LIFT_POSE_STD, david.HOLD_ROLLING_SHARE) and "hold" not in params
    )
    assert rolling.rewards["track_bike_speed"].params == base.rewards["track_bike_speed"].params
    shares = [c.commands[push.COMMAND].rolling_start_share for c in (base, pose, rolling)]
    assert shares == [0.0, 0.0, david.ROLLING_START_SHARE]
    play = load_env_cfg(david.SHAPED_ROLLING_TASK_ID, play=True).commands[push.COMMAND]
    assert play.rolling_start_share == 0.0  # watching always starts from rest


def test_rolling_start_moves_robot_bike_and_wheels_together():
    cfg = david.david_env_cfg("shaped_hold_rolling")
    cfg.scene.num_envs = 16
    cfg.seed = 3
    cfg.events.pop("push_robot")
    cfg.curriculum = {}
    command = cfg.commands[push.COMMAND]
    command.ranges.lin_vel_x, command.lift_rate = (2.0, 2.0), 0.0
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        env.sim.forward()
        term = env.command_manager.get_term(push.COMMAND)
        speed = push.bike_speed(env)
        rolling = speed > 1.0
        assert rolling.any() and (~rolling).any() and not rolling[term.is_standing_env].any()
        assert torch.allclose(speed[rolling], torch.full_like(speed[rolling], 2.0), atol=1e-3)
        robot_speed = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
        assert torch.allclose(robot_speed, speed, atol=1e-3)
        wheels = env.scene["bike"].data.joint_vel[:, 1:]
        assert torch.allclose(
            wheels[rolling], torch.full_like(wheels[rolling], 2.0 / 0.11), atol=0.1
        )
    finally:
        env.close()


def test_lift_pose_is_met_at_the_tucked_pose_only():
    cfg = david.david_env_cfg("shaped_pose", play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        env.command_manager.get_term(push.COMMAND).vel_command_b[:, 0] = 1.0
        assert float(david.lift_pose(env, 0.2, 0.0)) == 0.0  # seated: the feet are down
        robot = env.scene["robot"]
        q = robot.data.default_joint_pos.clone()
        for part, change in david.LIFT_POSE.items():
            q[:, robot.find_joints(f".*{part}.*")[0]] += change
        robot.write_joint_position_to_sim(q)
        env.sim.forward()
        ids, target = david.leg_pose_target(env, david.LIFT_POSE)
        assert torch.allclose(robot.data.joint_pos[:, ids], target, atol=1e-5)
        assert (david.foot_height(env) > 0.10).all()  # the soles are clear of the floor
    finally:
        env.close()


def test_task_ids_fit_in_a_wandb_tag():
    # The cluster job tags its W&B run with the task ID; W&B allows at most 64 characters.
    assert all(len(variant.task_id) <= 64 for variant in david.VARIANTS.values())


def test_the_other_push_tasks_are_unchanged():
    cfg = push.push_env_cfg()
    assert cfg.commands[push.COMMAND].ranges.lin_vel_x == push.SPEED_STAGES[0]["lin_vel_x"]
    assert cfg.curriculum["command_vel"].params["velocity_stages"] == push.SPEED_STAGES


@pytest.fixture(scope="module")
def env():
    cfg = david.david_env_cfg("lift")
    cfg.scene.num_envs = 2
    cfg.seed = 42
    cfg.events.pop("push_robot")
    cfg.events.pop("saddle_position")
    cfg.curriculum = {}
    cfg.commands[push.COMMAND].lift_rate = 0.0  # lifts only when the test presses the button
    cfg.commands[push.COMMAND].rel_standing_envs = 0.0
    env = ManagerBasedRlEnv(cfg, device="cpu")
    yield env
    env.close()


def _command(env, speeds):
    term = env.command_manager.get_term(push.COMMAND)
    term.vel_command_b[:, 0] = torch.tensor(speeds)
    term.time_left[:] = 1e6  # no resampling during the test
    return term


def test_button_lifts_only_above_the_minimum_speed_and_ends_by_itself(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (2, 690)
    term = _command(env, [0.3, 0.8])  # below and above LIFT_MIN_SPEED
    term.start_lift(0.1)
    actions = torch.zeros(2, 20)
    obs, *_ = env.step(actions)
    assert david.lifting(env).tolist() == [False, True]
    # The flag reaches the actor in the command's sideways-speed value (60-89, newest last).
    assert obs["actor"][:, 88].tolist() == [0.0, 1.0]
    for _ in range(round(0.1 / env.step_dt)):
        env.step(actions)
    assert not david.lifting(env).any()
    # A lift ends when the commanded speed falls below the minimum.
    term.start_lift(1.0)
    env.step(actions)
    assert david.lifting(env)[1]
    term.vel_command_b[:, 0] = 0.3
    env.step(actions)
    assert not david.lifting(env).any()
    env.reset()


def test_speed_term_pays_for_speed_or_for_lifted_feet(env):
    env.reset()
    cfg = env.reward_manager.get_term_cfg("track_bike_speed")
    term = _command(env, [1.0, 1.0])
    term.vel_command_b[:, david.LIFT_SLOT] = 0.0
    # Button off: 1 at the commanded speed, and the tolerance is 20% of the command.
    cfg.func.filtered[:] = torch.tensor([1.0, 0.8])
    velocity = torch.zeros(2, 6)
    velocity[:, 0] = torch.tensor([1.0, 0.8])
    env.scene["bike"].write_root_link_velocity_to_sim(velocity)
    env.sim.forward()
    reward = cfg.func(env, **cfg.params)
    assert reward[0] > 0.95 and abs(float(reward[1]) - 0.37) < 0.1  # exp(-1) one tolerance off
    # Button on, feet on the floor (the seated start): nothing, whatever the speed.
    term.vel_command_b[:, david.LIFT_SLOT] = 1.0
    assert push._feet_down(env).all()
    assert torch.allclose(cfg.func(env, **cfg.params), torch.zeros(2))
    assert (david.foot_height(env).abs() < 0.02).all()  # the sole centre is at the floor
    env.reset()


def test_foot_rule_fades_with_the_speed_and_stops_during_a_lift(env):
    env.reset()
    term = _command(env, [0.3, 1.2])
    term.vel_command_b[:, david.LIFT_SLOT] = 0.0
    assert david.foot_rule_strength(env, david.FOOT_RULE_FADE).tolist() == [1.0, 0.0]
    term.vel_command_b[:, 0] = 0.8  # halfway through the fade
    assert torch.allclose(
        david.foot_rule_strength(env, david.FOOT_RULE_FADE), torch.full((2,), 0.5)
    )
    term.vel_command_b[:, david.LIFT_SLOT] = 1.0
    assert torch.allclose(david.foot_rule_strength(env, david.FOOT_RULE_FADE), torch.zeros(2))
    env.reset()


def test_effort_counts_the_arms_more(env):
    env.reset()
    env.step(torch.zeros(2, 20))
    ratio = push.torque_ratio(env)
    names = env.scene["robot"].actuator_names
    arm = torch.tensor([("shoulder" in n or "elbow" in n) for n in names])
    assert arm.sum() == 8
    expected = ratio[:, ~arm].square().sum(-1) + 4.0 * ratio[:, arm].square().sum(-1)
    assert torch.allclose(david.effort(env, arm_weight=4.0), expected, atol=1e-5)
    env.reset()


def test_evaluation_adds_a_row_with_a_button_press():
    def zero(obs):
        return torch.zeros(obs.batch_size[0], 20)

    report = evaluate_policy(
        zero,
        "cpu",
        speeds=(0.0,),
        lifts=(0.8,),
        env_cfg=lambda: david.david_env_cfg("lift"),
        num_envs=2,
    )
    for who in ("policy", "zero_action"):
        still, lifted = report[who]
        assert "lift_seconds" not in still and row_tag(still) == "0mps"
        assert (
            lifted["lift_seconds"] == david.EVAL_LIFT_SECONDS and row_tag(lifted) == "0.8mps_lift"
        )
        # Zero actions keep the feet on the floor through the press.
        assert lifted["lift_feet_off_share"] == 0.0
        assert abs(lifted["lift_lower_foot_height_cm"]) < 2.0
        assert lifted["speed_error_after_lift_mps"] > 0.5
        assert lifted["lift_leg_joint_speed_rad_s"] < 0.1 and lifted["lift_bike_speed_mps"] < 0.05
        assert 0.0 < still["arm_torque_ratio_mean"] <= still["arm_torque_ratio_max"] < 0.5
