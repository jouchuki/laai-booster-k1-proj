"""The glide-only tasks (experiments/push/glide.py) and the ride-and-catch starts."""

import pytest

pytest.importorskip("mjlab")

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from experiments.push import david, glide
from experiments.push import task as push
from experiments.push.runner import PushRunner


def test_glide_tasks_change_one_thing_each_against_the_base():
    base = load_env_cfg(glide.VARIANTS["tucked"].task_id)
    for variant in glide.VARIANTS.values():
        assert len(variant.task_id) <= 64  # a W&B tag
        cfg = load_env_cfg(variant.task_id)
        command = cfg.commands[push.COMMAND]
        assert command.always_lift and command.rolling_start_share == 1.0
        assert command.rel_standing_envs == 0.0 and "command_vel" not in cfg.curriculum
        assert command.ranges.lin_vel_x == variant.start_speeds
        assert ("foot_touched" in cfg.terminations) == variant.end_on_touch
        assert ("foot_on_floor" in cfg.rewards) != variant.end_on_touch
        assert set(cfg.rewards) - {"foot_on_floor", "steer_rate"} == set(base.rewards)
        assert ("steer_rate" in cfg.rewards) == bool(variant.steer_penalty)
        assert ("sped_up" in cfg.terminations) == (variant.max_speed_gain is not None)
        assert issubclass(load_runner_cls(variant.task_id), PushRunner)
        assert load_rl_cfg(variant.task_id).max_iterations == glide.MAX_ITERATIONS
    assert glide.VARIANTS["start_tucked"].start_posed_share == 1.0
    assert glide.VARIANTS["still"].pose is None


def test_glide_starts_rolling_with_the_button_held_and_ends_on_a_touch():
    cfg = glide.glide_env_cfg("tucked")
    cfg.scene.num_envs = 16
    cfg.seed = 2
    cfg.events.pop("push_robot")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        env.sim.forward()
        speed = push.bike_speed(env)
        assert (speed > 0.75).all() and (speed < 2.05).all()
        assert david.lifting(env).all()
        tucked = david.foot_height(env).min(-1).values > 0.05
        assert tucked.any() and (~tucked).any()  # half start tucked, half seated
        # Zero actions do not lift the feet: once the grace period is over, a touch ends it.
        touched = torch.zeros(16, dtype=torch.bool)
        for _ in range(round(1.5 * glide.GRACE_S / env.step_dt)):
            _, reward, terminated, _, _ = env.step(torch.zeros(16, 20))
            assert torch.isfinite(reward).all()
            touched |= terminated & env.termination_manager.get_term("foot_touched")
        assert touched[~tucked].all()
    finally:
        env.close()


def test_glide_evaluation_reports_distance_per_start_speed():
    def zero(obs):
        return torch.zeros(obs.batch_size[0], 20)

    report = glide.evaluate_glide(zero, "cpu", "tucked", speeds=(1.5,), num_envs=2)
    row = report["policy"][0]
    assert row["command_mps"] == 1.5 and row["foot_touched_fraction"] == 1.0
    assert row["distance_m"] < 1.5 and row["longest_glide_m"] <= row["glided_m"] + 1e-6


def test_ride_catch_starts_some_episodes_rolling_with_the_feet_up():
    for name in ("ride_catch", "elena_ride_catch"):
        command = load_env_cfg(david.VARIANTS[name].task_id).commands[push.COMMAND]
        assert command.lift_rate == 0.0 and not command.always_lift  # the button never comes on
        assert command.rolling_start_share == 0.5 and command.start_pose_share == 0.5
    cfg = david.david_env_cfg("ride_catch")
    cfg.scene.num_envs = 64
    cfg.seed = 4
    cfg.events.pop("push_robot")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        env.sim.forward()
        rolling = push.bike_speed(env) > 0.1
        up = david.foot_height(env).min(-1).values > 0.05
        assert (rolling & up).any() and (rolling & ~up).any() and not (~rolling & up).any()
        assert not david.lifting(env).any()
    finally:
        env.close()


def test_second_glide_set_changes_one_thing_each_against_its_base():
    base = glide.VARIANTS["tucked_no_push"]
    assert base.steer_penalty == glide.STEER_PENALTY and base.max_speed_gain == glide.MAX_SPEED_GAIN
    assert glide.VARIANTS["tucked_steer_only"].max_speed_gain is None
    assert glide.VARIANTS["tucked_gain_only"].steer_penalty == 0.0
    assert glide.VARIANTS["tucked_no_push_soft"].steer_penalty < base.steer_penalty
    assert glide.VARIANTS["still_no_push"].pose is None
    assert glide.VARIANTS["forward_no_push"].pose == glide.FORWARD_POSE


def test_speeding_up_after_the_grace_period_ends_the_glide():
    cfg = glide.glide_env_cfg("tucked_no_push")
    cfg.scene.num_envs = 4
    cfg.seed = 2
    cfg.events.pop("push_robot")
    cfg.terminations.pop("foot_touched")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        grace_steps = round(glide.GRACE_S / env.step_dt)
        for _ in range(grace_steps + 1):
            env.step(torch.zeros(4, 20))
        assert not glide.sped_up(env, glide.MAX_SPEED_GAIN, glide.GRACE_S).any()
        # The reference is the speed when the grace period ended: faster than that ends it.
        env._glide_reference_speed.sub_(glide.MAX_SPEED_GAIN + 0.05)
        assert glide.sped_up(env, glide.MAX_SPEED_GAIN, glide.GRACE_S).all()
    finally:
        env.close()


def test_glide_evaluation_reports_steering_and_speed_gain():
    def zero(obs):
        return torch.zeros(obs.batch_size[0], 20)

    row = glide.evaluate_glide(zero, "cpu", "tucked_no_push", speeds=(1.5,), num_envs=2)["policy"][
        0
    ]
    assert row["steer_rate_rms_rad_s"] >= 0.0 and row["sped_up_fraction"] == 0.0
    assert "max_speed_gain_mps" in row


def test_static_catch_tasks_lift_on_the_button_and_catch_a_glide():
    base = load_env_cfg(david.STATIC_LIFT_TASK_ID)
    for name in ("static_catch", "static_catch_finetune", "static_catch_steer"):
        variant = david.VARIANTS[name]
        assert len(variant.task_id) <= 64
        cfg = load_env_cfg(variant.task_id)
        command = cfg.commands[push.COMMAND]
        assert command.lift_rate == david.HOLD_LIFT_RATE  # the button still comes on
        assert command.rolling_start_share == 0.5 and command.start_pose_share == 0.5
        assert set(cfg.rewards) - {"steer_rate"} == set(base.rewards)
        assert ("steer_rate" in cfg.rewards) == (name == "static_catch_steer")
    assert load_rl_cfg(david.STATIC_CATCH_FINETUNE_TASK_ID).max_iterations == 2000
