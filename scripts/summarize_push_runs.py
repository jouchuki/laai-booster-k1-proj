"""One table of every push run's final evaluation, judged like a sweep.

Reads logs/laai_push/<run>/evaluation.json for every run folder (sweep or not), applies the
sweep's gates and quality score (experiments/push/sweep.py `judge`), and prints a ranked
Markdown table: passing runs first, then by speed tracking. Runs still training (no
evaluation.json yet) and reports the judge cannot read are listed at the end.

    uv run --no-sync --group train python scripts/summarize_push_runs.py
    uv run --no-sync --group train python scripts/summarize_push_runs.py --since 2026-12-03 \
        --out logs/laai_push/summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.push import sweep

LOG_ROOT = ROOT / "logs" / "laai_push"
ROBOT_SPEED_MAX = 0.3  # m/s: the robot's keyboard and stick top out here


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(run_dir: Path) -> dict:
    row = {"run": run_dir.name, "status": "running or failed"}
    evaluation = run_dir / "evaluation.json"
    if not evaluation.is_file():
        return row
    try:
        report = json.loads(evaluation.read_text())
        row.update(sweep.judge(report), status="done")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        row["status"] = f"unreadable ({type(error).__name__}: {error})"
        return row
    moving = [r for r in report["policy"] if r["command_mps"] > 0]
    slow = [r for r in moving if r["command_mps"] <= ROBOT_SPEED_MAX + 1e-6]
    row["saddle_load"] = _mean(r.get("saddle_load") for r in moving)
    row["top_speed_mps"] = max((r["command_mps"] for r in moving), default=None)
    # Speed tracking in the robot's range: 1 - error / command, as `judge`'s quality.
    row["slow_quality"] = _mean(
        1.0 - min(1.0, r["speed_error_mps"] / r["command_mps"]) for r in slow
    )
    return row


def markdown(rows: list[dict]) -> str:
    def fmt(value, spec):
        return format(value, spec) if value is not None else "-"

    done = [r for r in rows if r["status"] == "done"]
    done.sort(key=lambda r: (not r["passed"], -(r["quality"] or 0.0)))
    lines = [
        "# Push runs",
        "",
        "Ranked: passing the sweep gates first, then speed (and turn-rate) tracking over all",
        f"moving speeds (Quality, 1 = perfect). Slow: the same at {ROBOT_SPEED_MAX:g} m/s and below",
        "(the robot's range). Saddle: mean saddle load while moving. Step: a foot's travel from",
        "lift-off to touchdown. Glide: largest share of time gliding. Fig 8: share finishing the",
        "figure 8 and mean distance from the path (Steer tasks with the course only).",
        "",
        (
            "| # | Run | Pass | Quality | Slow | Top m/s | Saddle | Step (m) | Steps/s | Glide "
            "| Fig 8 | Failures |"
        ),
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for i, r in enumerate(done, 1):
        eight = (
            f"{r['figure_eight_finished']:.0%} / {r['figure_eight_cross_track_m']:.2f} m"
            if r.get("figure_eight_finished") is not None
            else "-"
        )
        failures = "; ".join(r["failures"][:2]) + (" ..." if len(r["failures"]) > 2 else "")
        lines.append(
            f"| {i} | {r['run']} | {'yes' if r['passed'] else 'no'} | "
            f"{fmt(r['quality'], '.2f')} | {fmt(r['slow_quality'], '.2f')} | "
            f"{fmt(r['top_speed_mps'], 'g')} | {fmt(r['saddle_load'], '.2f')} | "
            f"{fmt(r.get('step_length_m'), '.3f')} | {fmt(r.get('steps_per_second'), '.2f')} | "
            f"{fmt(r.get('max_glide_share'), '.0%')} | {eight} | {failures} |"
        )
    other = [r for r in rows if r["status"] != "done"]
    if other:
        lines += ["", "Not judged:", ""]
        lines += [f"- {r['run']}: {r['status']}" for r in other]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--logs", type=Path, default=LOG_ROOT, help="push log folder")
    parser.add_argument("--since", help="only runs from this date on, e.g. 2026-12-03")
    parser.add_argument("--match", help="only runs whose folder name contains this text")
    parser.add_argument("--out", type=Path, help="also write the table here")
    args = parser.parse_args(argv)
    runs = sorted(
        p
        for p in args.logs.iterdir()
        if p.is_dir()
        and p.name != "sweeps"
        and (not args.since or p.name[:10] >= args.since)
        and (not args.match or args.match in p.name)
    )
    text = markdown([summarize(p) for p in runs])
    print(text)
    if args.out:
        args.out.write_text(text)
        print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
