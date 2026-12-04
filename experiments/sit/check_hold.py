"""Rehearse the robot tasks "laai_sit_hold" and "laai_sit" in simulation, on the bike, before a
robot test.

booster_deploy's own MuJoCo mode loads the robot alone (no bike), so it cannot show these tasks.
This script runs the same task file (experiments/sit/deploy/laai_sit.py) through booster_deploy's
controller interface in our K1 + bike scene, with booster_deploy's control law (PD at 500 Hz,
policy at 50 Hz, effort limits), in the same order as on the robot:

  1. the robot starts near the seated pose, joints off by up to --offset rad (placed by hand);
  2. "X": booster_deploy's standing preparation slides all joints to the seated pose in 1 s,
     while a helper holds the bike upright;
  3. "A": the task runs for --seconds, safety stops active. The helper lets go of the bike,
     or keeps holding it with --bike-held (as in the robot test, and as stage 0 trained).

--task laai_sit runs a trained policy (--policy, default: policy.pt of the newest sit run)
instead of holding the pose. It prints the weight split (saddle, feet, hands), the tilt, the
largest torque against its limit, the fastest joint, the policy's actions and any safety stop.
--push N pushes the trunk sideways with N newtons for 0.3 s halfway through.

--task laai_push (experiments/push/deploy/laai_push.py) runs a push policy (--policy, required)
with --speed m/s on the stick from 1 s after A, and also prints the bike's speed and distance.
The bundled laai_push_no_step_symmetry takes its forward speed at A.

Linux and macOS, from the repository root (headless report):
    uv run --group sim python experiments/sit/check_hold.py
    uv run --group sim python experiments/sit/check_hold.py --offset 0.15 --push 60
    uv run --group sim python experiments/sit/check_hold.py --task laai_sit --bike-held
    uv run --group sim python experiments/sit/check_hold.py --task laai_sit --policy experiments/sit/runs/run1/policy.pt
    uv run --group sim python experiments/sit/check_hold.py --task laai_push_ankle_kd15 --policy POLICY.pt --speed 0.2 --seconds 10

macOS host, with the viewer:
    uv run --group sim mjpython experiments/sit/check_hold.py --viewer
Linux host, with the viewer:
    uv run --group sim python experiments/sit/check_hold.py --viewer
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TASK_FILE = REPO_ROOT / "experiments" / "sit" / "deploy" / "laai_sit.py"
PUSH_DIR = REPO_ROOT / "experiments" / "push"
PUSH_TASK_FILE = PUSH_DIR / "deploy" / "laai_push.py"
PUSH_TASK = "laai_push_no_step_symmetry"
PREPARE_STEPS = 500  # booster_deploy's standing preparation: 500 commands, 2 ms apart (1 s)
# Policy tasks and their ankle damping, as registered in laai_sit.py and laai_push.py (None:
# k1_walk's 1.0).
SIT_TASKS = {"laai_sit": None, "laai_sit_ankle_kd15": 1.5}
PUSH_TASKS = {"laai_push": None, "laai_push_ankle_kd15": 1.5, "laai_push_soft_arms": 1.5}
ARM_STIFFNESS = {"laai_push_soft_arms": 0.5}  # arm stiffness share (default 1)
POLICY_TASKS = {**SIT_TASKS, **PUSH_TASKS}


def booster_deploy_dir() -> Path | None:
    for path in (REPO_ROOT / "booster_deploy", REPO_ROOT / "booster" / "booster_deploy"):
        if (path / "booster_deploy").is_dir():
            return path
    return None


def load_task_module(task_file: Path = TASK_FILE):
    """Import a repository task file (laai_sit.py, or laai_push.py) as booster_deploy's task
    module, without installing it."""
    root = booster_deploy_dir()
    if root is None:
        raise ModuleNotFoundError("booster_deploy not found; run: bash scripts/setup_booster.sh")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if task_file != TASK_FILE:
        load_task_module()  # laai_push.py imports laai_sit.py from the same package
    name = f"tasks.locomotion.robots.k1.{task_file.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, task_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def newest_policy() -> Path | None:
    """policy.pt of the highest-numbered sit run (as robot/install.sh sit picks it)."""
    runs = []
    for path in (REPO_ROOT / "experiments" / "sit" / "runs").glob("run*/policy.pt"):
        number = path.parent.name[3:]
        if number.isdigit():
            runs.append((int(number), path))
    return max(runs)[1] if runs else None


def task_cfg(task, task_name: str, bike: str, policy: Path | str | None = None):
    """The registered task's config for `bike`; for laai_sit, with `policy` as its model."""
    if task_name == "laai_sit_hold":
        return task.LaaiSitHoldTaskCfg(bike=bike)
    if task_name == PUSH_TASK:
        module = load_task_module(PUSH_DIR / "deploy" / f"{PUSH_TASK}.py")
        policy = policy or PUSH_DIR / "runs" / "no-step_symmetry-s42" / "policy.pt"
        return module.PushNoStepSymmetryTaskCfg(bike=bike, policy_file=str(Path(policy).resolve()))
    if task_name in PUSH_TASKS:
        if policy is None:
            raise FileNotFoundError("No push policy: give --policy (an exported push policy.pt)")
        push = load_task_module(PUSH_TASK_FILE)
        return push.LaaiPushTaskCfg(
            bike=bike,
            policy_file=str(Path(policy).resolve()),
            ankle_kd=PUSH_TASKS[task_name],
            arm_stiffness_scale=ARM_STIFFNESS.get(task_name, 1.0),
        )
    if task_name in SIT_TASKS:
        policy = policy or newest_policy()
        if policy is None:
            raise FileNotFoundError(
                "No sit policy: give --policy, or keep one as experiments/sit/runs/runN/policy.pt"
            )
        return task.LaaiSitTaskCfg(
            bike=bike, policy_file=str(Path(policy).resolve()), ankle_kd=POLICY_TASKS[task_name]
        )
    raise ValueError(f"unknown task {task_name!r} (laai_sit_hold, {', '.join(POLICY_TASKS)})")


def make_controller(task, bike: str, task_name: str = "laai_sit_hold", policy=None):
    """A booster_deploy controller that drives the K1 in our K1 + bike scene."""
    import torch
    from booster_deploy.controllers.base_controller import BaseController

    from k1bike.paths import BIKES
    from k1bike.scene import k1_seated_bike_scene

    class SeatedSceneController(BaseController):
        def __init__(self, cfg):
            super().__init__(cfg)
            spec = k1_seated_bike_scene(bike_xml=BIKES[bike])
            # A helper holding the bike upright (welded to the world), as a person does during
            # X; released when the task starts.
            spec.add_equality(
                name="helper_holds_bike",
                type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_BODY,
                name1="bike/frame",
            )
            self.model = spec.compile()
            self.model.opt.timestep = cfg.mujoco.physics_dt  # 2 ms, as in booster_deploy's MuJoCo
            self.data = mujoco.MjData(self.model)
            names = list(cfg.robot.joint_names)
            joints = [self.model.joint(n).id for n in names]
            self.qadr = np.array([self.model.jnt_qposadr[j] for j in joints])
            self.dadr = np.array([self.model.jnt_dofadr[j] for j in joints])
            by_joint = {self.model.actuator_trnid[a, 0]: a for a in range(self.model.nu)}
            self.act = np.array([by_joint[j] for j in joints])
            self.root = self.model.jnt_qposadr[self.model.joint("world_joint").id]
            self.root_dof = self.model.jnt_dofadr[self.model.joint("world_joint").id]
            self.kp = self.robot.joint_stiffness.numpy()
            self.kd = self.robot.joint_damping.numpy()
            self.limit = self.robot.effort_limit.numpy()
            self.push = np.zeros(3)
            self.torque_ratio = 0.0

        def update_state(self):
            d, r, rd = self.data, self.root, self.root_dof
            data = self.robot.data
            data.joint_pos = torch.from_numpy(d.qpos[self.qadr].astype(np.float32))
            data.joint_vel = torch.from_numpy(d.qvel[self.dadr].astype(np.float32))
            data.root_pos_w = torch.from_numpy(d.qpos[r : r + 3].astype(np.float32))
            data.root_quat_w = torch.from_numpy(d.qpos[r + 3 : r + 7].astype(np.float32))
            data.root_lin_vel_b = torch.from_numpy(d.qvel[rd : rd + 3].astype(np.float32))
            data.root_ang_vel_b = torch.from_numpy(d.qvel[rd + 3 : rd + 6].astype(np.float32))

        def pd_steps(self, targets: np.ndarray, steps: int) -> None:
            trunk = self.model.body("trunk").id
            for _ in range(steps):
                q, dq = self.data.qpos[self.qadr], self.data.qvel[self.dadr]
                tau = np.clip(self.kp * (targets - q) - self.kd * dq, -self.limit, self.limit)
                self.torque_ratio = max(self.torque_ratio, float(np.max(np.abs(tau) / self.limit)))
                self.data.ctrl[self.act] = tau
                self.data.xfrc_applied[trunk, :3] = self.push
                mujoco.mj_step(self.model, self.data)

        def ctrl_step(self, dof_targets):
            self.pd_steps(dof_targets.cpu().numpy(), self.cfg.mujoco.decimation)

        def run(self):
            raise NotImplementedError("use rehearse()")

    from copy import deepcopy

    return SeatedSceneController(deepcopy(task_cfg(task, task_name, bike, policy)))


def load_split(model, data) -> dict:
    """Vertical load on the saddle and the feet (N); the hands carry the rest of the weight."""
    from k1bike.saddle import saddle_geom_ids

    saddle = set(saddle_geom_ids(model, "bike/"))
    floor = model.geom("floor").id
    force, out = np.zeros(6), {"saddle": 0.0, "feet": 0.0}
    for i, c in enumerate(data.contact[: data.ncon]):
        bodies = {model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]}
        if all(b == 0 or model.body(b).name.startswith("bike/") for b in bodies):
            continue
        mujoco.mj_contactForce(model, data, i, force)
        if floor in (c.geom1, c.geom2):
            out["feet"] += force[0] * abs(c.frame[2])
        elif saddle & {c.geom1, c.geom2}:
            out["saddle"] += force[0] * abs(c.frame[2])
    return out


def rehearse(
    bike: str = "puky_bike",
    seconds: float = 6.0,
    offset: float = 0.1,
    push: float = 0.0,
    seed: int = 0,
    viewer: bool = False,
    task_name: str = "laai_sit_hold",
    policy: Path | str | None = None,
    bike_held: bool = False,
    start_offsets: dict[str, float] | None = None,
    speed: float = 0.0,
    *,
    forward_speed: float | None = None,
) -> dict:
    """Run the robot sequence (placed by hand, X, A, task) and return what happened. `speed`
    (m/s, laai_push only) is the stick's command from 1 s after A, as an operator would give
    it once the policy runs. The named no-step-symmetry task takes the command at A.
    `forward_speed` is an alias for `speed`."""
    task = load_task_module()
    ctl = make_controller(task, bike, task_name, policy)
    if forward_speed is not None:
        if speed and speed != forward_speed:
            raise ValueError("speed and forward_speed must agree")
        speed = forward_speed
    if task_name == PUSH_TASK and not 0 <= speed <= ctl.vel_command.vx_forward_max:
        raise ValueError(f"Unsupported forward speed {speed} for {task_name}")
    if speed and ctl.vel_command is None:
        raise ValueError(f"{task_name} takes no speed command (laai_push does)")
    args = (ctl, bike, seconds, offset, push, seed, bike_held, start_offsets, speed)
    if not viewer:
        return _rehearse(*args, None)
    import mujoco.viewer

    with mujoco.viewer.launch_passive(ctl.model, ctl.data) as window:
        return _rehearse(*args, window)


def placement_from_log(path: Path | str, seconds: float = 1.0) -> dict[str, float]:
    """Placement offsets from the seated pose (rad, by joint name) measured by a robot dry run
    (robot/dry_run.py's logs/dry_run_<task>_ros_<time>.npz): mean over its first `seconds`."""
    import json

    log = np.load(path, allow_pickle=True)
    meta = json.loads(str(log["meta"]))
    names = meta["joint_names"]
    t = np.asarray(log["t"])
    q = np.asarray(log["q"])[t - t[0] < seconds].mean(0)
    seated = meta["default_joint_pos"]  # the task's default pose: the seated pose
    return {n: float(a - s) for n, a, s in zip(names, q, seated, strict=True)}


def _rehearse(
    ctl, bike, seconds, offset, push, seed, bike_held, start_offsets, speed, viewer
) -> dict:
    m, d = ctl.model, ctl.data
    seated = np.array(ctl.cfg.robot.default_joint_pos)

    # 1. Placed by hand: the seated keyframe with every joint off by up to `offset` rad, or by
    #    `start_offsets` (rad, by joint name; joints not named start in the pose).
    mujoco.mj_resetDataKeyframe(m, d, m.key("seated").id)
    if start_offsets is None:
        rng = np.random.default_rng(seed)
        d.qpos[ctl.qadr] = seated + rng.uniform(-offset, offset, size=seated.size)
    else:
        names = list(ctl.cfg.robot.joint_names)
        unknown = set(start_offsets) - set(names)
        if unknown:
            raise ValueError(f"unknown joints in start_offsets: {sorted(unknown)}")
        d.qpos[ctl.qadr] = seated + np.array([start_offsets.get(n, 0.0) for n in names])
    mujoco.mj_forward(m, d)
    # 2. X: slide from the current joint angles to the seated pose (prepare gains = hold gains).
    start = d.qpos[ctl.qadr].copy()
    for i in range(PREPARE_STEPS):
        ctl.pd_steps(start + (i + 1) / PREPARE_STEPS * (seated - start), 1)
        if viewer is not None and i % 10 == 0:
            viewer.sync()
    # 3. A: the task runs; the helper lets go of the bike unless it stays held.
    d.eq_active[m.equality("helper_holds_bike").id] = int(bike_held)
    ctl.update_state()
    ctl.start()
    weight = m.body_subtreemass[m.body("trunk").id] * 9.81
    loads, tilts, actions, bike_speeds, commands, joint_speeds = [], [], [], [], [], []
    frame = m.body("bike/frame").id
    start_xy = d.xpos[frame, :2].copy()
    velocity = np.zeros(6)
    steps = int(seconds / ctl.cfg.policy_dt)
    command_start_s = 0.0 if ctl.policy.task_name == PUSH_TASK else 1.0
    for k in range(steps):
        ctl.push[:] = [0, push, 0] if push and steps // 2 <= k < steps // 2 + 15 else 0
        ctl.update_state()
        if ctl.vel_command is not None:
            # The stick, as booster_deploy reads it on the robot (the task clamps it further).
            stick = speed if k * ctl.cfg.policy_dt >= command_start_s else 0.0
            ctl.vel_command.lin_vel_x = ctl.vel_command.clamp_vx(stick)
        targets = ctl.policy_step()
        if ctl.vel_command is not None:
            commands.append(ctl.vel_command.lin_vel_x)  # as the policy saw it
        joint_speeds.append(np.abs(d.qvel[ctl.dadr]))
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, frame, velocity, 0)
        bike_speeds.append(float(np.linalg.norm(velocity[3:5])))
        ctl.ctrl_step(targets)
        tilts.append(ctl.policy.tilt_change_deg())
        actions.append(ctl.policy.last_action.detach().cpu().numpy().copy())
        if k * ctl.cfg.policy_dt >= 1.0:
            loads.append(load_split(m, d))
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(ctl.cfg.policy_dt)
        if not ctl.is_running:
            break
    split = {
        key: float(np.mean([x[key] for x in loads])) / weight if loads else float("nan")
        for key in ("saddle", "feet")
    }
    split["hands"] = 1.0 - split["saddle"] - split["feet"]
    acts = np.array(actions)
    jumps = np.linalg.norm(np.diff(acts, axis=0), axis=1) if len(acts) > 1 else np.zeros(1)
    settled = bike_speeds[int((command_start_s + 2.0) / ctl.cfg.policy_dt) :]
    speeds = np.array(joint_speeds)
    fastest = int(speeds.max(0).argmax()) if len(speeds) else 0
    return {
        "max_joint_speed": float(speeds.max()) if len(speeds) else float("nan"),
        "fastest_joint": ctl.cfg.robot.joint_names[fastest],
        "command_mps": float(commands[-1]) if commands else 0.0,
        "bike_speed_mps": float(np.mean(settled)) if settled else float("nan"),
        "forward_distance_m": float(d.xpos[frame, 0] - start_xy[0]),
        "bike_distance_m": float(np.linalg.norm(d.xpos[frame, :2] - start_xy)),
        "bike": bike,
        "task": ctl.policy.task_name,
        "stopped": ctl.policy.stop_reason,
        "held_s": len(tilts) * ctl.cfg.policy_dt,
        "split": split,
        "max_tilt_change_deg": float(np.max(tilts)) if tilts else float("nan"),
        "max_torque_ratio": ctl.torque_ratio,
        "max_action": float(np.abs(acts).max()) if len(acts) else float("nan"),
        "mean_action_jump": float(jumps.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--task", default="laai_sit_hold", choices=["laai_sit_hold", *POLICY_TASKS, PUSH_TASK]
    )
    ap.add_argument(
        "--policy",
        default=None,
        help="TorchScript policy (sit defaults to its newest run, no-step-symmetry to seed 42)",
    )
    ap.add_argument(
        "--speed",
        "--forward-speed",
        type=float,
        default=0.0,
        help="forward command in m/s, at A for no-step-symmetry and 1 s after A for other push tasks",
    )
    ap.add_argument("--bike", default="puky_bike")
    ap.add_argument("--seconds", type=float, default=6.0, help="how long the task runs")
    ap.add_argument("--offset", type=float, default=0.1, help="start posture error per joint, rad")
    ap.add_argument("--push", type=float, default=0.0, help="sideways push on the trunk, N")
    ap.add_argument(
        "--bike-held", action="store_true", help="the helper keeps holding the bike after A"
    )
    ap.add_argument(
        "--start-from",
        default=None,
        help="start in the placement a robot dry run measured (its dry_run_*.npz log); "
        "replaces --offset",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viewer", action="store_true")
    args = ap.parse_args()
    start = placement_from_log(args.start_from) if args.start_from else None
    if start:
        far = sorted(start.items(), key=lambda kv: -abs(kv[1]))[:5]
        print("start placement from the log: " + ", ".join(f"{n} {v:+.2f}" for n, v in far))
    result = rehearse(
        bike=args.bike,
        seconds=args.seconds,
        offset=args.offset,
        push=args.push,
        seed=args.seed,
        viewer=args.viewer,
        task_name=args.task,
        policy=args.policy,
        bike_held=args.bike_held,
        start_offsets=start,
        speed=args.speed,
    )
    s = result["split"]
    held = "held by the helper" if args.bike_held else "released"
    print(f"{args.task} on {result['bike']} (bike {held}): ran {result['held_s']:.1f} s")
    print(f"  weight: saddle {s['saddle']:.0%}, feet {s['feet']:.0%}, hands {s['hands']:.0%}")
    print(
        f"  largest trunk tilt from the seated orientation: {result['max_tilt_change_deg']:.1f} deg"
    )
    print(f"  largest joint torque: {result['max_torque_ratio']:.0%} of its limit")
    print(f"  fastest joint: {result['max_joint_speed']:.1f} rad/s ({result['fastest_joint']})")
    if result["task"] in ("laai_sit", "laai_push", PUSH_TASK):
        print(
            f"  policy actions: max |action| {result['max_action']:.2f}, "
            f"mean jump per step {result['mean_action_jump']:.3f}"
        )
    if result["task"] == PUSH_TASK:
        print(f"  commanded {args.speed:g} m/s; bike advanced {result['forward_distance_m']:.2f} m")
    elif result["task"] == "laai_push":
        print(
            f"  command {result['command_mps']:.2f} m/s: bike speed {result['bike_speed_mps']:.2f} "
            f"m/s (from 2 s after the command), {result['bike_distance_m']:.2f} m travelled"
        )
    print(f"  safety stop: {result['stopped'] or 'none'}")
    if args.task == PUSH_TASK and result["stopped"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
