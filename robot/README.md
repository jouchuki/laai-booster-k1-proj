# Robot: tools for the real K1

Booster's `booster_deploy` (cloned by `scripts/setup_booster.sh`, gitignored) runs our
policies in MuJoCo and on the robot. Each experiment keeps its own booster_deploy task files in
`experiments/<experiment>/deploy/`; the tools here install and test them for any experiment.

Commands for every step (install, Booster's MuJoCo, copy to the robot, dry run, robot test,
controls, logs) are in [docs/commands.md](../docs/commands.md).
For university lab equipment and arena access, follow the
[Hex equipment-booking rules](../cluster/README.md#equipment-bookings).

| File | What |
|---|---|
| `install.sh <experiment> [policy.pt]` | Copies `experiments/<experiment>/deploy/*.py` (for `push`, also `experiments/sit/deploy/*.py`, which it builds on), `dry_run.py`, the seated poses (`models/seated_poses/`) and a policy (default: the newest run's `policy.pt`; none for an experiment without trained runs) into booster_deploy; the policy becomes `models/laai_<experiment>.pt` |
| `setup_robot.sh <robot-ip> <experiment> [policy.pt]` | Runs `install.sh`, copies booster_deploy to the robot and installs its Python packages there |
| `dry_run.py` | Runs any task's policy on live robot sensors without sending motor commands, then prints a check report |
| `robot_info.py` | Connects with Booster's `boosteros` SDK and prints the robot's model, mode and joint count (Linux, on the robot's network) |

Edit task files in `experiments/<experiment>/deploy/`, never the copies inside `booster_deploy`.
For `push`, the installer bundles the seed-42 actor as `models/laai_push_no_step_symmetry.pt`
with its launcher. An explicit `push POLICY.pt` also installs that file as `models/laai_push.pt`
for the general push tasks. Both use the seated controller.
See the [push deployment commands](../docs/commands.md#robot-test-puky-push-without-step-symmetry).
Robot logins (user, IP, password) are never committed; see [docs/handover/](../docs/handover/README.md)
for the local credentials file.
