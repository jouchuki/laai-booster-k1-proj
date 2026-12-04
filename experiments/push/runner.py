"""The free-bike runner (actor import, fresh critic) with the push tasks' final evaluation."""

import json
from pathlib import Path

from experiments.sit_free.runner import PolicyInitRunner

# An actor imported from a task where an input never varied (the turn rate, always zero in the
# straight push tasks) has a learned spread of 0 for it, so rsl_rl's normalizer divides that
# input by its 0.01 epsilon: a 0.15 rad/s turn command reaches the network as 15, and the
# normalizer, fed by hundreds of millions of earlier samples, takes thousands of iterations to
# adapt. Such inputs get this spread instead (a turn command's scale, rad/s); an input that
# stays zero still reaches the network as zero.
UNSEEN_INPUT_SPREAD = 0.1
UNSEEN_INPUT_MAX_STD = 1e-3


def rescale_unseen_inputs(normalizer, spread: float = UNSEEN_INPUT_SPREAD) -> int:
    """Give inputs the normalizer never saw vary a neutral spread; returns how many."""
    unseen = normalizer._std < UNSEEN_INPUT_MAX_STD
    normalizer._var[unseen] = spread**2
    normalizer._std[unseen] = spread
    return int(unseen.sum())


def row_tag(row: dict) -> str:
    """'0.2mps' for a straight row, '0.2mps_+0.1radps' for a turning one."""
    turn = row.get("command_yaw_rate_rad_s", 0.0)
    return f"{row['command_mps']:g}mps" + (f"_{turn:+g}radps" if turn else "")


class PushRunner(PolicyInitRunner):
    turns = False  # the straight tasks: speeds only
    glide = False  # the Glide tasks: also a speed above the glide threshold

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        if not train_cfg.get("init_policy_from"):
            return
        normalizer = getattr(self.alg.actor, "obs_normalizer", None)
        if normalizer is None or not hasattr(normalizer, "_std"):
            return
        count = rescale_unseen_inputs(normalizer)
        print(f"[INFO] Imported actor: {count} never-varied inputs scaled as {UNSEEN_INPUT_SPREAD}")
        if log_dir:
            path = Path(log_dir) / "params" / "initialization.json"
            provenance = json.loads(path.read_text())
            provenance["rescaled_unseen_inputs"] = {"count": count, "spread": UNSEEN_INPUT_SPREAD}
            path.write_text(json.dumps(provenance, indent=2) + "\n")

    def glide_speed(self) -> float | None:
        """The bike speed from which this run allows both feet up (None: never)."""
        if not self.glide:
            return None
        env = getattr(self.env, "unwrapped", self.env)
        return float(env.cfg.rewards["both_feet_off"].params["min_speed"])

    def final_evaluation(self, path) -> None:
        from experiments.push.evaluate import (
            EVAL_SPEEDS_MPS,
            EVAL_TURNS,
            GLIDE_EVAL_SPEEDS_MPS,
            evaluate_policy,
        )

        policy = self.alg.get_policy()
        was_training = policy.training
        policy.eval()
        speeds = EVAL_SPEEDS_MPS + (GLIDE_EVAL_SPEEDS_MPS if self.glide else ())
        try:
            report = evaluate_policy(
                policy,
                self.device,
                speeds=speeds,
                turns=EVAL_TURNS if self.turns else (),
                figure_eight=self.turns,
                glide_speed=self.glide_speed(),
                torque_stop=self.glide,
            )
        finally:
            policy.train(was_training)
        file = Path(path).parent / "evaluation.json"
        file.write_text(json.dumps(report, indent=2) + "\n")
        it = self.current_learning_iteration
        for who in ("policy", "zero_action"):
            course = report.get("figure_eight", {}).get(who)
            if course:
                for name, value in course.items():
                    if isinstance(value, (int, float)):
                        self.logger.writer.add_scalar(f"Evaluation/{who}/figure8/{name}", value, it)
            for row in report[who]:
                for name, value in row.items():
                    if name not in ("command_mps", "command_yaw_rate_rad_s") and value is not None:
                        tag = f"Evaluation/{who}/{row_tag(row)}/{name}"
                        self.logger.writer.add_scalar(tag, value, it)
        if hasattr(self.logger.writer, "save_file"):
            self.logger.writer.save_file(str(file))
        print(f"[INFO] Held-out evaluation: {json.dumps(report['policy'])}")


class PushSteerRunner(PushRunner):
    turns = True  # the Steer task: speeds, turns and the figure-8 course


class PushGlideRunner(PushRunner):
    glide = True


class PushSteerGlideRunner(PushSteerRunner):
    glide = True
