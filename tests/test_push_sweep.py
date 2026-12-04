"""The push reward sweep: reward sets, stages, command-line overrides, gates and ranking."""

import argparse
import json
import sys
from pathlib import Path

import pytest

from experiments.push import sweep

ROOT = Path(__file__).resolve().parents[1]


def test_reward_sets_parse_left_to_right_and_keep_the_core():
    simple = ("track_bike_speed", "failure", "on_line", "saddle_load", "action_rate_l2")
    assert sweep.parse_set("simple") == simple
    gait = tuple(t for t in sweep.GROUPS["gait"] if t != sweep.GLIDE)  # Form has no glide
    assert sweep.parse_set("simple+gait") == simple + gait
    terms = sweep.parse_set("all-form-arm_effort")
    assert "arm_effort" not in terms and not set(terms) & set(sweep.GROUPS["form"])
    assert sweep.parse_set("core+torque_near_limit") == (
        "track_bike_speed",
        "failure",
        "torque_near_limit",
    )
    for bad in ("simple-failure", "simple+nonsense", "simple++gait", ""):
        with pytest.raises(ValueError):
            sweep.parse_set(bad)


def test_steer_sets_swap_the_line_for_the_turn_rate():
    steer = sweep.STEER_TASK_ID
    assert sweep.parse_set("core", steer) == ("track_bike_speed", sweep.TURN, "failure")
    simple = sweep.parse_set("simple", steer)
    assert "on_line" not in simple and sweep.TURN in simple
    assert sweep.TURN not in sweep.parse_set("all")  # the Form task has no turn rate
    with pytest.raises(ValueError):
        sweep.parse_set("simple-track_bike_turn_rate", steer)  # core
    with pytest.raises(ValueError):
        sweep.parse_set("simple+on_line", steer)
    terms = [c.name for c in sweep.make_stage("terms", "simple", steer)]
    assert terms == ["base", "no-saddle_load", "no-action_rate_l2"]
    groups = {c.name: c for c in sweep.make_stage("groups", task=steer)}
    assert groups["all"].terms == sweep.parse_set("all", steer)
    assert set(groups["all"].terms) | set(sweep.SETS["stride"]) == set(sweep.TASK_TERMS[steer])
    defaults = {t: 1.0 for t in sweep.TASK_TERMS[steer]}
    args = sweep.overrides(groups["simple"], defaults)
    assert "--env.rewards.on-line.weight" not in args
    assert "--env.rewards.track-bike-turn-rate.weight" not in args  # kept at its default
    with pytest.raises(ValueError):  # a Form config against the Steer task's rewards
        sweep.overrides(sweep.make_stage("groups")[1], defaults)


def test_stages_have_the_expected_configs():
    groups = {c.name: c for c in sweep.make_stage("groups")}
    assert len(groups) == 2 + 2 * len(sweep.GROUPS)
    assert groups["all-no-form"].terms == sweep.parse_set("all-form")
    assert groups["simple"].terms == sweep.parse_set("simple")
    assert "track_bike_turn_rate" not in groups["all"].terms
    terms = sweep.make_stage("terms", "simple+balance")
    assert [c.name for c in terms] == ["base", "no-on_line", "no-saddle_load"] + [
        "no-action_rate_l2",
        "no-bike_upright",
    ]
    weights = {c.name: c for c in sweep.make_stage("weights", "core+bike_upright")}
    assert set(weights) == {
        "base",
        *(f"{t}-x{f:g}" for t in ("track_bike_speed", "bike_upright") for f in (0.5, 2.0)),
    }
    assert weights["bike_upright-x2"].scales["bike_upright"] == 2.0
    assert weights["bike_upright-x2"].terms == weights["base"].terms


def test_overrides_switch_off_and_rescale_only_what_changes():
    form_terms = sweep.TASK_TERMS[sweep.FORM_TASK_ID]
    defaults = {t: 1.0 for t in form_terms} | {"failure": -250.0, "leg_band": -0.5}
    config = sweep.make_stage("weights", "simple+leg_band")
    by_name = {c.name: c for c in config}
    args = sweep.overrides(by_name["leg_band-x2"], defaults)
    pairs = dict(zip(args[::2], args[1::2], strict=True))
    assert pairs["--env.rewards.leg-band.weight"] == "-1"
    assert pairs["--env.rewards.step-symmetry.weight"] == "0"
    assert "--env.rewards.failure.weight" not in pairs  # unchanged
    assert all(v != "-0" for v in pairs.values())
    with pytest.raises(ValueError):
        sweep.overrides(by_name["base"], {"track_bike_speed": 2.0})


def test_overrides_match_the_form_task_rewards():
    pytest.importorskip("mjlab")
    from experiments.push import task as push

    rewards = push.push_env_cfg(shaped=True, form=True).rewards
    assert set(rewards) == set(sweep.TASK_TERMS[push.FORM_TASK_ID])
    shaped = push.push_env_cfg(shaped=True).rewards
    assert set(sweep.parse_set("all-form")) == {t for t, r in shaped.items() if r.weight}
    simple = push.push_env_cfg().rewards
    assert set(sweep.parse_set("simple")) == set(simple)
    assert set(push.push_env_cfg(steer=True).rewards) == set(sweep.TASK_TERMS[push.STEER_TASK_ID])
    assert (sweep.FORM_TASK_ID, sweep.STEER_TASK_ID) == (push.FORM_TASK_ID, push.STEER_TASK_ID)


def _row(v, **over):
    row = {
        "command_mps": v,
        "success_fraction": 1.0,
        "mean_speed_mps": v,
        "speed_error_mps": 0.02 if v else 0.001,
        "lateral_deviation_m": 0.05,
        "torque_above_90_share": 0.0,
        "both_feet_off_share": 0.01,
        "bike_collision_share": 0.0,
        "step_phase_asymmetry": 0.05 if v else None,
        "step_force_asymmetry": 0.1 if v else None,
    }
    row.update(over)
    return row


def test_gates_fail_a_policy_on_the_torque_limit_or_hopping():
    good = sweep.judge({"policy": [_row(0.0), _row(0.2), _row(0.4)]})
    assert good["passed"] and good["quality"] == pytest.approx(0.925)
    # As the archived Simple run: tracks the speed, but at the torque limit and hopping.
    simple = sweep.judge(
        {
            "policy": [
                _row(0.0, torque_above_90_share=0.59),
                _row(0.2, torque_above_90_share=1.0, both_feet_off_share=0.39),
                _row(0.4, torque_above_90_share=1.0, both_feet_off_share=0.45),
            ]
        }
    )
    assert not simple["passed"]
    assert any("torque" in f for f in simple["failures"])
    assert any("hops" in f for f in simple["failures"])
    still = sweep.judge({"policy": [_row(0.0), _row(0.2, speed_error_mps=0.2)]})
    assert not still["passed"] and still["quality"] == pytest.approx(0.0)


def _turn(v, w, yaw, **over):
    return _row(
        v,
        command_yaw_rate_rad_s=w,
        mean_yaw_rate_rad_s=yaw,
        lateral_deviation_m=None,
        heading_drift_deg=10.0,
        **over,
    )


def test_gates_check_the_turn_rate_and_skip_the_line_when_turning():
    rows = [_row(0.0), _row(0.2), _turn(0.2, 0.1, 0.09), _turn(0.4, -0.2, -0.2)]
    good = sweep.judge({"policy": rows})
    assert good["passed"], good["failures"]
    assert good["quality"] == pytest.approx((0.9 + (0.9 + 0.9) / 2 + (0.95 + 1.0) / 2) / 3)
    assert good["worst_heading_drift_deg"] == 10.0
    straight = sweep.judge({"policy": [*rows[:2], _turn(0.2, 0.1, 0.0)]})
    assert not straight["passed"]
    assert straight["failures"] == ["turns at +0.00 rad/s at 0.2 m/s +0.1 rad/s"]
    wrong_way = sweep.judge({"policy": [_turn(0.4, -0.2, 0.2)]})
    assert not wrong_way["passed"]
    drifting = sweep.judge({"policy": [_row(0.2, lateral_deviation_m=0.5)]})
    assert any("off the line" in f for f in drifting["failures"])


def _write_run(root, run_name, rows):
    folder = root / f"2026-11-26_10-00-00_{run_name}"
    folder.mkdir()
    (folder / "evaluation.json").write_text(json.dumps({"policy": rows}))


def test_collect_ranks_passing_configs_by_fewest_terms(tmp_path):
    good = [_row(0.0), _row(0.2), _row(0.4)]
    bad = [_row(0.0), _row(0.2, both_feet_off_share=0.5), _row(0.4)]
    runs = []
    for config, terms, results in (
        ("big", sweep.SETS["all"], [good, good]),
        ("small", sweep.SETS["simple"], [good, good]),
        ("flaky", sweep.SETS["core"], [good, bad]),
        ("unfinished", sweep.SETS["core"], [good, None]),
    ):
        for seed, rows in enumerate(results):
            name = f"sw-{config}-s{seed}"
            runs.append({"config": config, "seed": seed, "run_name": name, "terms": list(terms)})
            if rows:
                _write_run(tmp_path, name, rows)
    ranked = sweep.collect({"runs": runs}, tmp_path)
    assert [r["config"] for r in ranked[:2]] == ["small", "big"]
    flaky = next(r for r in ranked if r["config"] == "flaky")
    assert flaky["passed"] == 1 and not flaky["passes_all_seeds"]
    unfinished = next(r for r in ranked if r["config"] == "unfinished")
    assert not unfinished["complete"] and unfinished["done"] == 1
    text = sweep.results_markdown(ranked, "sw")
    assert "Simplest passing set: " + " + ".join(sweep.SETS["simple"]) in text
    # Reports from before step length was measured show "-" instead of a number.
    assert ranked[0]["step_length_m"] is None and "| - | - |" in text


def test_step_length_is_averaged_over_moving_rows_and_seeds(tmp_path):
    def rows(step):
        return [
            _row(0.0, step_length_m=None, steps_per_second=0.0),
            _row(0.2, step_length_m=step, steps_per_second=1.0),
            _row(0.4, step_length_m=step + 0.1, steps_per_second=2.0),
        ]

    judged = sweep.judge({"policy": rows(0.1)})
    assert judged["passed"], "step length is reported, not gated"
    assert judged["step_length_m"] == pytest.approx(0.15)
    assert judged["steps_per_second"] == pytest.approx(1.5)
    runs = []
    for seed, step in enumerate((0.1, 0.3)):
        name = f"sw-long-s{seed}"
        runs.append({"config": "long", "seed": seed, "run_name": name, "terms": ["failure"]})
        _write_run(tmp_path, name, rows(step))
    (row,) = sweep.collect({"runs": runs}, tmp_path)
    assert row["step_length_m"] == pytest.approx(0.25)
    assert "| 0.250 | 1.50 |" in sweep.results_markdown([row], "sw")


def test_submit_builds_one_sbatch_job_per_run():
    pytest.importorskip("mjlab")
    sys.path.insert(0, str(ROOT / "scripts"))
    import sweep_push

    ns = argparse.Namespace(
        stage="terms",
        base="simple",
        only="base,no-on_line",
        seeds=2,
        seed=42,
        iterations=100,
        init_policy_from=None,
        task=sweep.FORM_TASK_ID,
        local=False,
        cpu=False,
        num_envs=None,
        time="06:00:00",
        test_only=True,
    )
    name, runs = sweep_push.plan(ns)
    assert [(r["config"], r["seed"]) for r in runs] == [
        ("base", 42),
        ("base", 43),
        ("no-on_line", 42),
        ("no-on_line", 43),
    ]
    command = sweep_push.job_command(ns, name, runs[2])
    assert command[:2] == ["sbatch", "--parsable"] and "--test-only" in command
    assert "--time=06:00:00" in command
    assert f"--export=ALL,WANDB_RUN_GROUP={name},WANDB_TAGS=terms" in command
    i = command.index("cluster/train.slurm")
    assert command[i + 1] == "LAAI-K1-Push-Puky-Form"
    assert "--env.rewards.on-line.weight" in command
    assert command[command.index("--agent.run-name") + 1] == f"{name}-no-on_line-s42"

    ns.task, ns.only = sweep.STEER_TASK_ID, "base,no-saddle_load"
    name, runs = sweep_push.plan(ns)
    assert name.startswith("sweep-steer-terms-")
    command = sweep_push.job_command(ns, name, runs[2])
    assert command[command.index("cluster/train.slurm") + 1] == "LAAI-K1-Push-Puky-Steer"
    assert "--env.rewards.saddle-load.weight" in command
    assert "--env.rewards.on-line.weight" not in command


def test_glide_stage_varies_the_threshold_with_and_without_the_reward():
    task = sweep.GLIDE_TASK_ID
    configs = {c.name: c for c in sweep.make_stage("glide", task=task)}
    assert set(configs) == {
        f"glide{v:g}{s}" for v in sweep.GLIDE_SPEEDS for s in ("", "-no-reward")
    }
    assert sweep.GLIDE in configs["glide0.8"].terms
    assert sweep.GLIDE not in configs["glide0.8-no-reward"].terms
    assert "both_feet_off" in configs["glide0.8-no-reward"].terms  # still on below 0.4 m/s
    defaults = {t: 0.0 if t in sweep.OPT_IN_WEIGHTS else 1.0 for t in sweep.TASK_TERMS[task]}
    args = sweep.overrides(configs["glide1-no-reward"], defaults)
    assert args == [
        "--env.rewards.glide.weight",
        "0",
        "--env.rewards.both-feet-off.params.min-speed",
        "1",
        "--env.rewards.feet-air-time.params.min-speed",
        "1",
        "--env.rewards.glide.params.min-speed",
        "1",
    ]
    with pytest.raises(ValueError):
        sweep.make_stage("glide", task=sweep.FORM_TASK_ID)  # Form never glides
    steer_glide = sweep.make_stage("glide", task=sweep.STEER_GLIDE_TASK_ID)
    assert all(sweep.TURN in c.terms and "on_line" not in c.terms for c in steer_glide)
    assert sweep.GLIDE not in sweep.parse_set("all", sweep.STEER_TASK_ID)


def test_glide_tasks_rewards_match_the_sweep():
    pytest.importorskip("mjlab")
    from experiments.push import task as push

    for task, steer in ((push.GLIDE_TASK_ID, False), (push.STEER_GLIDE_TASK_ID, True)):
        rewards = push.push_env_cfg(steer=steer, glide=True).rewards
        assert set(rewards) == set(sweep.TASK_TERMS[task])
        assert rewards["both_feet_off"].func is push.both_feet_off_slow
        assert rewards["feet_air_time"].func is push.feet_air_time_glide
        thresholds = {n for n, t in rewards.items() if "min_speed" in t.params}
        assert {n.replace("_", "-") for n in thresholds} == set(sweep.GLIDE_THRESHOLD_TERMS)
    assert (sweep.GLIDE_TASK_ID, sweep.STEER_GLIDE_TASK_ID) == (
        push.GLIDE_TASK_ID,
        push.STEER_GLIDE_TASK_ID,
    )


def test_gates_allow_both_feet_off_only_from_the_glide_speed():
    rows = [_row(0.0), _row(0.2), _row(0.8, both_feet_off_share=0.6, glide_share=0.55)]
    gliding = sweep.judge({"policy": rows, "glide_speed_mps": 0.5})
    assert gliding["passed"], gliding["failures"]
    assert gliding["max_glide_share"] == 0.55
    assert not sweep.judge({"policy": rows})["passed"]  # no threshold: hopping, as before
    slow = [_row(0.0), _row(0.2, both_feet_off_share=0.4), rows[2]]
    hopping = sweep.judge({"policy": slow, "glide_speed_mps": 0.5})
    assert hopping["failures"] == ["hops at 0.2 m/s (40% feet off)"]


def test_gates_check_the_figure_eight():
    course = {"finished_fraction": 1.0, "cross_track_mean_m": 0.2}
    report = {"policy": [_row(0.0), _row(0.2)], "figure_eight": {"policy": course}}
    good = sweep.judge(report)
    assert good["passed"] and good["figure_eight_cross_track_m"] == 0.2
    course.update(finished_fraction=0.5, cross_track_mean_m=0.8)
    bad = sweep.judge(report)
    assert bad["failures"] == ["figure 8: 50% finish", "figure 8: 0.80 m off the path"]


def test_gliding_rows_judge_the_mean_speed():
    swinging = _row(1.2, speed_error_mps=0.5, mean_speed_mps=1.1, both_feet_off_share=0.5)
    report = {"policy": [_row(0.0), _row(0.2), swinging], "glide_speed_mps": 0.8}
    judged = sweep.judge(report)
    assert judged["passed"], judged["failures"]  # 0.1 m/s off on average, within 30%
    assert judged["quality"] == pytest.approx((0.9 + (1 - 0.1 / 1.2)) / 2)
    slow = dict(swinging, mean_speed_mps=0.6)
    assert sweep.judge({**report, "policy": [slow]})["failures"] == [
        "speed at 1.2 m/s off by 0.60 m/s"
    ]
