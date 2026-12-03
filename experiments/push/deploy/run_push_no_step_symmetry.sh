#!/usr/bin/env bash
# Robot (Linux). Installed into ~/booster_deploy/scripts/ by robot/install.sh push.
set -eo pipefail

usage() {
  echo "Usage: bash scripts/run_push_no_step_symmetry.sh {dry-run|run}"
  echo "  dry-run  Read live sensors on the seated K1 for 10 seconds and save the report."
  echo "  run      Start the seated Booster controller; X prepares, A starts the policy."
}

if [[ $# == 1 && ( $1 == --help || $1 == -h ) ]]; then usage; exit 0; fi
if [[ $# != 1 || ( $1 != dry-run && $1 != run ) ]]; then usage >&2; exit 2; fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
source /opt/booster/BoosterRos2Interface/install/setup.bash
task=laai_push_no_step_symmetry

if [[ $1 == dry-run ]]; then
  mkdir -p logs
  python3 scripts/dry_run.py --task "$task" --source ros --seconds 10 --fail-on-checks \
    | tee "logs/dry_run_report_${task}_$(date +%Y%m%d_%H%M%S).txt"
else
  exec python3 scripts/deploy.py --task "$task" --exit-mode damping
fi
