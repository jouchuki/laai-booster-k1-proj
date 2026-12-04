"""K1 on the Puky, pushing straight ahead with the no-step-symmetry sweep actor."""

from booster_deploy.controllers.controller_cfg import VelocityCommandCfg
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from .laai_sit import ANKLE_KD, LaaiSitTaskCfg, SitPolicy

TASK_NAME = "laai_push_no_step_symmetry"


class PushNoStepSymmetryPolicy(SitPolicy):
    task_name = TASK_NAME
    experiment = "push"


@configclass
class PushNoStepSymmetryTaskCfg(LaaiSitTaskCfg):
    policy_file: str = f"models/{TASK_NAME}.pt"
    ankle_kd: float = ANKLE_KD

    def __post_init__(self):
        super().__post_init__()
        self.policy.constructor = PushNoStepSymmetryPolicy
        # 0.2 m/s passed the Booster rehearsal with the seated joint-speed watchdog.
        self.vel_command = VelocityCommandCfg(
            vx_max=0.2, vx_forward_max=0.2, vx_backward_max=0.0, vy_max=0.0, vyaw_max=0.0
        )


register_task(TASK_NAME, PushNoStepSymmetryTaskCfg())
