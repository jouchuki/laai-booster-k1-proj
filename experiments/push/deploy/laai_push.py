"""booster_deploy tasks for the K1 pushing the Puky with its feet (experiments/push):

  * "laai_push": run a trained push policy (any push task, exported with
    experiments/push/export.py) around the seated pose, with a forward speed from the remote
    controller's stick. Everything else is "laai_sit" (experiments/sit/deploy/laai_sit.py): the
    seated pose and gains, X and A, the safety stops, damping after any stop.
  * "laai_push_ankle_kd15": "laai_push" with ankle damping 1.5 instead of 1.0, as
    "laai_sit_ankle_kd15" (the one that ran without ankle shaking on the robot).
  * "laai_push_soft_arms": "laai_push_ankle_kd15" with the arms at SOFT_ARMS of their
    stiffness. On 2026-12-03 the real arms held about twice the simulated torque (left shoulder
    up to a third of its limit, constantly) and the left arm overheated: the hands do not sit
    on the bar where the model puts them. Half the stiffness halves that constant torque for
    the same offset. The arms' tracking stop widens to match (laai_sit.py).

The speed command: full stick forward asks for MAX_SPEED_MPS. Commands below MIN_SPEED_MPS are
sent as zero (sit still): the push tasks trained on 0 or on MIN_SPEED_MPS and above, never on
the speeds in between. Backward, sideways and turning are always zero. The policy sees the
command exactly as in training (the walk policy's interface: vx, vy, yaw rate).

Source of truth: experiments/push/deploy/laai_push.py in the project repository.
robot/install.sh push copies it and laai_sit.py (whose classes it reuses) to
booster_deploy/tasks/locomotion/robots/k1/, and the policy to .../k1/models/laai_push.pt.

On the robot, as laai_sit: robot in damping mode, placed on the bike by hand, bike held. X
slides to the seated pose, A (keyboard r) starts the policy with the stick at rest (zero
command). Then push the stick forward. Let go of the stick to sit still again.
"""

import os

from booster_deploy.controllers.controller_cfg import VelocityCommandCfg
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from .laai_sit import ANKLE_KD, LaaiSitTaskCfg, SitPolicy

POLICY_FILE = "models/laai_push.pt"  # relative to this file's folder (robot/install.sh push)
# The push tasks' speed command: 0.15-0.3 m/s at first, 0.15-0.6 m/s later in training, and the
# evaluation tests 0.2 and 0.4 m/s. Kept at the low end for the first robot tests.
MAX_SPEED_MPS = 0.3
MIN_SPEED_MPS = 0.15  # the slowest speed trained; below it the policy is told to sit still
# Joint-speed stop. laai_sit's 4 rad/s is for sitting, where the joints barely move; pushing
# swings the knees at 3.2-4.7 rad/s (no-step_symmetry s42 and s43, 0.15-0.3 m/s, rehearsed with
# experiments/sit/check_hold.py). 8 rad/s is 1.7x that and half laai_walk's 15 rad/s, so a
# growing shake (the 2026-11-19 ankle roll: 0.7, 1.2, 1.6, 2.2, 3.2, 4.7 rad/s) still trips it.
MAX_JOINT_VEL = 8.0
SOFT_ARMS = 0.5  # arm stiffness share in laai_push_soft_arms (k1_walk: 20 Nm/rad -> 10)


def push_command(vx: float) -> float:
    """The forward speed sent to the policy for a stick command of `vx` m/s."""
    vx = min(max(vx, 0.0), MAX_SPEED_MPS)
    return vx if vx >= MIN_SPEED_MPS else 0.0


class PushPolicy(SitPolicy):
    """The sit policy's safety and handover, with the stick's forward speed as the command."""

    task_name = "laai_push"
    max_joint_vel = MAX_JOINT_VEL

    def __init__(self, cfg, controller):
        path = cfg.checkpoint_path
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"No push policy at {path}. Export one with experiments/push/export.py and install "
                "it with: bash robot/install.sh push experiments/push/runs/<run>/policy.pt"
            )
        super().__init__(cfg, controller)

    def inference(self):
        cmd = self.controller.vel_command
        if cmd is not None:
            cmd.lin_vel_x = push_command(float(cmd.lin_vel_x))
            cmd.lin_vel_y = 0.0
            cmd.ang_vel_yaw = 0.0
        return super().inference()


@configclass
class LaaiPushTaskCfg(LaaiSitTaskCfg):
    policy_file: str = POLICY_FILE

    def __post_init__(self):
        super().__post_init__()  # laai_sit: seated pose and gains, damping exit, policy interface
        # Full stick forward = MAX_SPEED_MPS; no backward, sideways or turning command.
        self.vel_command = VelocityCommandCfg(
            vx_forward_max=MAX_SPEED_MPS, vx_backward_max=0.0, vy_max=0.0, vyaw_max=0.0
        )
        self.policy = self.policy.replace(constructor=PushPolicy)


register_task("laai_push", LaaiPushTaskCfg())
register_task("laai_push_ankle_kd15", LaaiPushTaskCfg(ankle_kd=ANKLE_KD))
register_task(
    "laai_push_soft_arms", LaaiPushTaskCfg(ankle_kd=ANKLE_KD, arm_stiffness_scale=SOFT_ARMS)
)
