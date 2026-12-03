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
