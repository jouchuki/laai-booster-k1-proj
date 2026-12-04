#!/usr/bin/env bash
# Linux and macOS: install an experiment's robot-side files into the booster_deploy checkout.
#
# Copies experiments/<experiment>/deploy/*.py (booster_deploy task files), robot/dry_run.py, the
# solved seated poses (models/k1_on_bike/*.json -> models/seated_poses/) and a policy into
# booster_deploy, so its scripts/deploy.py can run them in MuJoCo and, after
# robot/setup_robot.sh, on the robot. The policy is installed as models/laai_<experiment>.pt;
# an experiment without trained runs installs without one (sit's laai_sit_hold needs none).
#
# Usage (from anywhere):
#   bash robot/install.sh walk                                        # policy of the newest run
#   bash robot/install.sh walk experiments/walk/runs/run1/policy.pt   # a specific policy
#   bash robot/install.sh sit                                         # sit tasks, poses, newest sit policy if any
#   bash robot/install.sh push                                        # bundled no-step-symmetry task and launcher
#   bash robot/install.sh push experiments/push/runs/<run>/policy.pt  # push tasks (+ sit's file), a push policy
set -euo pipefail

EXPERIMENT="${1:?Usage: bash robot/install.sh <experiment> [policy.pt]}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO_ROOT/scripts/booster_paths.sh"
DEPLOY_DIR="$(booster_checkout_path "$REPO_ROOT" booster_deploy)"
EXP_DIR="$REPO_ROOT/experiments/$EXPERIMENT"
K1_DIR="$DEPLOY_DIR/tasks/locomotion/robots/k1"

if [ ! -d "$EXP_DIR/deploy" ]; then
  echo "No robot-side files for experiment '$EXPERIMENT' (expected $EXP_DIR/deploy/)." >&2
  exit 1
fi
if [ ! -d "$K1_DIR" ]; then
  echo "booster_deploy not found at $DEPLOY_DIR. Run first: bash scripts/setup_booster.sh" >&2
  exit 1
fi

# Default policy: policy.pt of the highest-numbered run that has one.
if [ $# -ge 2 ]; then
  POLICY="$2"
else
  POLICY=""
  best=-1
  for p in "$EXP_DIR"/runs/run*/policy.pt; do
    [ -f "$p" ] || continue
    n="${p%/policy.pt}"
    n="${n##*/run}"
    if [ "$n" -gt "$best" ]; then best="$n"; POLICY="$p"; fi
  done
fi
if [ -n "$POLICY" ] && [ ! -f "$POLICY" ]; then
  echo "Policy file not found: $POLICY" >&2
  exit 1
fi
if [ -z "$POLICY" ] && compgen -G "$EXP_DIR/runs/run*" > /dev/null; then
  echo "No policy.pt in any of $EXP_DIR/runs/run*; give one as the second argument." >&2
  exit 1
fi

# Task files: the experiment's own, plus those it builds on (push reuses laai_sit.py's classes).
DEPLOY_FILES=("$EXP_DIR"/deploy/*.py)
if [ "$EXPERIMENT" = push ]; then
  DEPLOY_FILES+=("$REPO_ROOT"/experiments/sit/deploy/*.py)
  SWEEP_POLICY="$EXP_DIR/runs/no-step_symmetry-s42/policy.pt"
  if [ ! -f "$SWEEP_POLICY" ]; then
    echo "Bundled no-step-symmetry policy missing: $SWEEP_POLICY" >&2
    exit 1
  fi
fi

mkdir -p "$K1_DIR/models/seated_poses"
if [ "$EXPERIMENT" = push ]; then
  cp "$SWEEP_POLICY" "$K1_DIR/models/laai_push_no_step_symmetry.pt"
  cp "$EXP_DIR/deploy/run_push_no_step_symmetry.sh" "$DEPLOY_DIR/scripts/"
fi
cp "${DEPLOY_FILES[@]}" "$K1_DIR/"
cp "$REPO_ROOT"/models/k1_on_bike/*.json "$K1_DIR/models/seated_poses/"
if [ -n "$POLICY" ]; then cp "$POLICY" "$K1_DIR/models/laai_${EXPERIMENT}.pt"; fi
cp "$REPO_ROOT/robot/dry_run.py" "$DEPLOY_DIR/scripts/dry_run.py"

echo "Installed experiment '$EXPERIMENT' into $DEPLOY_DIR:"
for f in "${DEPLOY_FILES[@]}"; do echo "  tasks/locomotion/robots/k1/$(basename "$f")"; done
for f in "$REPO_ROOT"/models/k1_on_bike/*.json; do echo "  tasks/locomotion/robots/k1/models/seated_poses/$(basename "$f")"; done
if [ -n "$POLICY" ]; then
  echo "  tasks/locomotion/robots/k1/models/laai_${EXPERIMENT}.pt  <- $POLICY"
elif [ "$EXPERIMENT" != push ]; then
  echo "  (no policy: experiment '$EXPERIMENT' has no trained runs)"
fi
if [ "$EXPERIMENT" = push ]; then
  echo "  tasks/locomotion/robots/k1/models/laai_push_no_step_symmetry.pt  <- $SWEEP_POLICY"
  echo "  scripts/run_push_no_step_symmetry.sh"
fi
echo "  scripts/dry_run.py"
