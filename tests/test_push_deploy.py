"""The robot task "laai_push" (experiments/push/deploy/laai_push.py): laai_sit with a forward speed
from the remote's stick, rehearsed in the K1 + bike scene. Needs booster_deploy (bash
scripts/setup_booster.sh) and torch (uv sync --group sim); skipped without them (CI clones only
booster_assets)."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
REPO_ROOT = Path(__file__).resolve().parents[1]
if not any(
    (p / "booster_deploy").is_dir()
    for p in (REPO_ROOT / "booster_deploy", REPO_ROOT / "booster" / "booster_deploy")
):
    pytest.skip("booster_deploy not cloned", allow_module_level=True)

_spec = importlib.util.spec_from_file_location(
    "check_hold", REPO_ROOT / "experiments" / "sit" / "check_hold.py"
)
check_hold = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_hold)


class ZeroPolicy(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(20) + 0.0 * x.reshape(-1)[:20]


@pytest.fixture(scope="module")
def sit():
    return check_hold.load_task_module()


@pytest.fixture(scope="module")
def push():
    return check_hold.load_task_module(check_hold.PUSH_TASK_FILE)


@pytest.fixture
def zero(tmp_path):
    path = tmp_path / "zero.pt"
    torch.jit.script(ZeroPolicy()).save(str(path))
    return path


def test_push_task_is_the_sit_task_with_a_forward_speed_only(sit, push, zero):
    seated = sit.LaaiSitTaskCfg(policy_file=str(zero))
    cfg = push.LaaiPushTaskCfg(policy_file=str(zero))
    assert list(cfg.robot.default_joint_pos) == list(seated.robot.default_joint_pos)
    assert list(cfg.robot.joint_stiffness) == list(seated.robot.joint_stiffness)
    assert cfg.robot.prepare_mode == "standing", "X slides to the seated pose, never walking"
    assert cfg.booster.exit_mode == "damping", "after any stop the robot goes limp"
    assert cfg.policy.constructor is push.PushPolicy
    for field in ("policy_joint_names", "action_scale", "actor_obs_history_length"):
        assert getattr(cfg.policy, field) == getattr(seated.policy, field), field
    v = cfg.vel_command
    assert (v.vx_forward_max, v.vx_backward_max, v.vy_max, v.vyaw_max) == (0.3, 0.0, 0.0, 0.0)


def test_registered_push_tasks(push):
    from booster_deploy.utils.registry import get_task

    base, ankle = get_task("laai_push"), get_task("laai_push_ankle_kd15")
    names = list(base.robot.joint_names)
    assert base.policy.checkpoint_path == "models/laai_push.pt"
    assert ankle.robot.joint_damping[names.index("left_ankle_roll_joint")] == 1.5
    assert base.robot.joint_damping[names.index("left_ankle_roll_joint")] == 1.0


def test_soft_arms_halve_arm_stiffness_only(sit, push, zero):
    from booster_deploy.utils.registry import get_task

    ankle, soft = get_task("laai_push_ankle_kd15"), get_task("laai_push_soft_arms")
    names = list(soft.robot.joint_names)
    arms = [i for i, n in enumerate(names) if "shoulder" in n or "elbow" in n]
    assert len(arms) == 8
    for i, name in enumerate(names):
        kp, kd = soft.robot.joint_stiffness[i], soft.robot.joint_damping[i]
        if i in arms:
            assert kp == pytest.approx(ankle.robot.joint_stiffness[i] * push.SOFT_ARMS), name
            assert kd == pytest.approx(ankle.robot.joint_damping[i] * push.SOFT_ARMS**0.5), name
        else:
            assert (kp, kd) == (ankle.robot.joint_stiffness[i], ankle.robot.joint_damping[i])
    # X slides to the seated pose with the same (soft) gains.
    assert list(soft.robot.prepare_state.stiffness) == list(soft.robot.joint_stiffness)
    # The arms' tracking stop widens by the same factor; the legs' stays.
    ctl = check_hold.make_controller(None, "puky_bike", "laai_push_soft_arms", zero)
    limit = ctl.policy._tracking_limit
    assert float(limit[arms[0]]) == pytest.approx(sit.MAX_TRACKING_ERROR / push.SOFT_ARMS)
    knee = float(limit[names.index("left_knee_pitch_joint")])
    assert knee == pytest.approx(sit.MAX_TRACKING_ERROR)


def test_stick_maps_to_trained_speeds_only(push):
    assert push.push_command(0.0) == 0.0
    assert push.push_command(0.1) == 0.0, "below the slowest trained speed: sit still"
    assert push.push_command(0.15) == 0.15
    assert push.push_command(0.25) == 0.25
    assert push.push_command(0.9) == 0.3, "capped"
    assert push.push_command(-0.2) == 0.0, "never backward"


def test_policy_sees_the_clamped_forward_command(push, zero):
    ctl = check_hold.make_controller(None, "puky_bike", "laai_push", zero)
    assert ctl.vel_command.scale_vx(1.0) == pytest.approx(0.3), "full stick"
    assert ctl.vel_command.scale_vx(-1.0) == 0.0, "stick back: no command"
    ctl.update_state()
    ctl.start()
    for stick, expected in ((0.1, 0.0), (0.2, 0.2), (0.5, 0.3)):
        ctl.vel_command.lin_vel_x, ctl.vel_command.lin_vel_y = stick, 0.2
        ctl.vel_command.ang_vel_yaw = 0.4
        ctl.policy_step()
        sent = (ctl.vel_command.lin_vel_x, ctl.vel_command.lin_vel_y, ctl.vel_command.ang_vel_yaw)
        assert sent == pytest.approx((expected, 0.0, 0.0)), stick


def test_push_joint_speed_stop_is_wider_than_sitting(sit, push):
    assert sit.SitPolicy.max_joint_vel == sit.MAX_JOINT_VEL == 4.0
    assert push.PushPolicy.max_joint_vel == push.MAX_JOINT_VEL == 8.0


def test_rehearsal_takes_a_speed_for_push_tasks_only(zero):
    result = check_hold.rehearse(
        seconds=3.0, offset=0.0, task_name="laai_push", policy=zero, speed=0.2
    )
    assert result["stopped"] is None and result["task"] == "laai_push"
    assert result["command_mps"] == pytest.approx(0.2)
    assert result["bike_distance_m"] < 0.05, "zero actions do not push the bike"
    with pytest.raises(ValueError, match="takes no speed"):
        check_hold.rehearse(seconds=1.0, task_name="laai_sit", policy=zero, speed=0.2)


def test_push_task_without_a_policy_says_how_to_install_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="robot/install.sh push"):
        check_hold.make_controller(None, "puky_bike", "laai_push", tmp_path / "missing.pt")
