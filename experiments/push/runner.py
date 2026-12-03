"""The free-bike runner (actor import, fresh critic) with the push tasks' final evaluation."""

import json
from pathlib import Path

from experiments.sit_free.runner import PolicyInitRunner


def row_tag(row: dict) -> str:
    """'0.2mps' for a straight row, '0.2mps_+0.1radps' for a turning one, '1mps_lift' for one
    with a press of the lift button."""
    turn = row.get("command_yaw_rate_rad_s", 0.0)
    tag = f"{row['command_mps']:g}mps" + (f"_{turn:+g}radps" if turn else "")
    return tag + ("_lift" if row.get("lift_seconds") else "")


class PushRunner(PolicyInitRunner):
    turns = False  # the straight tasks: speeds only

    def evaluate(self, policy) -> dict:
        from experiments.push.evaluate import EVAL_TURNS, evaluate_policy

        return evaluate_policy(policy, self.device, turns=EVAL_TURNS if self.turns else ())

    def final_evaluation(self, path) -> None:
        policy = self.alg.get_policy()
        was_training = policy.training
        policy.eval()
        try:
            report = self.evaluate(policy)
        finally:
            policy.train(was_training)
        file = Path(path).parent / "evaluation.json"
        file.write_text(json.dumps(report, indent=2) + "\n")
        it = self.current_learning_iteration
        for who in ("policy", "zero_action"):
            for row in report[who]:
                for name, value in row.items():
                    if name not in ("command_mps", "command_yaw_rate_rad_s") and value is not None:
                        tag = f"Evaluation/{who}/{row_tag(row)}/{name}"
                        self.logger.writer.add_scalar(tag, value, it)
        if hasattr(self.logger.writer, "save_file"):
            self.logger.writer.save_file(str(file))
        print(f"[INFO] Held-out evaluation: {json.dumps(report['policy'])}")


class PushSteerRunner(PushRunner):
    turns = True  # the Steer task: speeds and turns


# rsl_rl's symmetry extension, with the push tasks' left-right mirror
# (experiments/push/symmetry.py). Data augmentation only: every mini-batch also trains on its
# mirror image. The mirror loss stays off, but rsl_rl still logs it (Loss/symmetry) as a
# measure of how asymmetric the policy is.
MIRROR_CFG = {
    "use_data_augmentation": True,
    "use_mirror_loss": False,
    "mirror_loss_coeff": 0.0,
    "data_augmentation_func": "experiments.push.symmetry:mirror",
}


class PushMirrorRunner(PushRunner):
    """The push runner, with PPO trained on mirrored copies of every sample as well."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        train_cfg["algorithm"]["symmetry_cfg"] = dict(MIRROR_CFG)
        super().__init__(env, train_cfg, log_dir, device)
