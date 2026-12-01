"""The free-bike runner (actor import, fresh critic) with the push tasks' final evaluation."""

import json
from pathlib import Path

from experiments.sit_free.runner import PolicyInitRunner


class PushRunner(PolicyInitRunner):
    def final_evaluation(self, path) -> None:
        from experiments.push.evaluate import evaluate_policy

        policy = self.alg.get_policy()
        was_training = policy.training
        policy.eval()
        try:
            report = evaluate_policy(policy, self.device)
        finally:
            policy.train(was_training)
        file = Path(path).parent / "evaluation.json"
        file.write_text(json.dumps(report, indent=2) + "\n")
        it = self.current_learning_iteration
        for who in ("policy", "zero_action"):
            for row in report[who]:
                for name, value in row.items():
                    if name != "command_mps":
                        tag = f"Evaluation/{who}/{row['command_mps']:g}mps/{name}"
                        self.logger.writer.add_scalar(tag, value, it)
        if hasattr(self.logger.writer, "save_file"):
            self.logger.writer.save_file(str(file))
        print(f"[INFO] Held-out evaluation: {json.dumps(report['policy'])}")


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
