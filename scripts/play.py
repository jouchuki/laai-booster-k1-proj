"""Watch a trained policy in mjlab's viewer, with our K1 tasks registered.

Wraps mjlab's `play` command. Run from the repository root and replace CHECKPOINT.pt.

Linux host (native viewer):
    uv run --group train python scripts/play.py LAAI-K1-Walk-Flat --checkpoint-file CHECKPOINT.pt --viewer native

macOS host (native viewer):
    uv run --group train mjpython scripts/play.py LAAI-K1-Walk-Flat --checkpoint-file CHECKPOINT.pt --viewer native

Linux and macOS (headless help; ordinary Python on both platforms):
    uv run --group train python scripts/play.py LAAI-K1-Walk-Flat --help

For tasks with a velocity command, Up/Down arrows in the native viewer set the forward speed
command (printed in the terminal); the browser viewer (--viewer viser) has sliders instead.
Pass --forward-speed MPS to hold a fixed command for the entire playback. In a task with the
lift button (experiments/push/david.py), L in the native viewer holds it down and the next L
lets it go: both feet stay off the floor in between, if the speed command is at least 0.5 m/s.
For the push tasks the native viewer shows, top right, the speed command, the bike's speed and
whether each foot is on the floor, and marks the floor: a footprint where each foot lands (left
blue, right red) and a line along every glide (both feet off the floor) with its length.

See docs/commands.md for CPU playback and the browser viewer alternative.
"""

import argparse
import dataclasses
import math
import sys
from pathlib import Path

from mjlab.scripts.play import main
from mjlab.tasks.velocity.mdp import UniformVelocityCommand
from mjlab.viewer import NativeMujocoViewer

# mjlab's viser joystick builds each axis's "Max" slider on [0.1, 10] starting at the axis's
# upper range, so it crashes when a range is fixed at zero (the push task's sideways speed and
# turn rate). Widen such ranges to 0.1 only while the panel is built; sampling is unchanged.
_create_gui = UniformVelocityCommand.create_gui


def _create_gui_zero_safe(self, *args, **kwargs):
    ranges = self.cfg.ranges
    gui_ranges = dataclasses.replace(
        ranges,
        **{
            axis: (lo, max(hi, 0.1))
            for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
            for lo, hi in [getattr(ranges, axis)]
        },
    )
    self.cfg.ranges = gui_ranges
    try:
        return _create_gui(self, *args, **kwargs)
    finally:
        self.cfg.ranges = ranges


UniformVelocityCommand.create_gui = _create_gui_zero_safe

# Native viewer: Up/Down arrows set the forward speed command, which then holds instead of
# resampling (sideways speed and turn rate are held at zero). Before the first press the commands
# resample as in training. The steps are 0 plus 0.05 m/s steps across the task's lin_vel_x range,
# so the push task's 0.15-0.6 m/s range gives 0, 0.15, 0.2, ... 0.6.
_forward_speed: float | None = None
_keyboard = {"speed": None}  # None: commands as in training
_velocity_terms: list = []  # every velocity command term, recorded on its first compute
_compute = UniformVelocityCommand.compute


def _compute_with_keyboard(self, dt, env_ids=None):
    if self not in _velocity_terms:
        _velocity_terms.append(self)
    speed = _forward_speed if _forward_speed is not None else _keyboard["speed"]
    if hasattr(self, "held_speed"):  # the lift button is allowed by the held speed
        self.held_speed = speed
    _compute(self, dt, env_ids)
    if env_ids is None:
        _track_ride(self._env)
    if speed is not None:
        self.vel_command_b[:, 0] = speed
        self.vel_command_b[:, 1:] = 0.0
        if hasattr(self, "write_lift_flag"):  # the lift button's flag lives in this command
            self.write_lift_flag()


UniformVelocityCommand.compute = _compute_with_keyboard


def _speed_steps() -> list[float]:
    lo, hi = _velocity_terms[0].cfg.ranges.lin_vel_x
    steps = {0.0} | {round(lo + 0.05 * i, 3) for i in range(round((hi - lo) / 0.05) + 1)}
    return sorted(steps)


def _speed_key(key: int) -> None:
    from mjlab.viewer.native.keys import KEY_DOWN, KEY_UP

    if _forward_speed is not None or key not in (KEY_UP, KEY_DOWN) or not _velocity_terms:
        return
    steps = _speed_steps()
    current = _keyboard["speed"]
    if current is None:  # first press: start from standing still
        index = steps.index(0.0) + (1 if key == KEY_UP else 0)
    else:
        index = min(range(len(steps)), key=lambda i: abs(steps[i] - current))
        index += 1 if key == KEY_UP else -1
    _keyboard["speed"] = steps[max(0, min(index, len(steps) - 1))]
    print(f"[keyboard] forward speed command: {_keyboard['speed']:.2f} m/s", flush=True)


def _lift_key(key: int) -> None:
    from mjlab.viewer.native.keys import KEY_L

    terms = [term for term in _velocity_terms if hasattr(term, "hold_lift")]
    if key != KEY_L or not terms:
        return
    # The viewer reports key presses only, not releases: one press holds the button down, the
    # next lets it go.
    _keyboard["lift"] = not _keyboard.get("lift", False)
    for term in terms:
        term.hold_lift(_keyboard["lift"])
    if not _keyboard["lift"]:
        state = "feet down"
    elif any(bool((term.lift_left > 0.0).any()) for term in terms):
        state = "feet up until L is pressed again"
    else:
        state, _keyboard["lift"] = "ignored, speed command too low", False
    print(f"[keyboard] lift: {state}", flush=True)


_native_init = NativeMujocoViewer.__init__


def _native_init_with_keys(self, *args, key_callback=None, **kwargs):
    def callback(key: int) -> None:
        _speed_key(key)
        _lift_key(key)
        if key_callback is not None:
            key_callback(key)

    _native_init(self, *args, key_callback=callback, **kwargs)


NativeMujocoViewer.__init__ = _native_init_with_keys


# Native viewer, push tasks: marks on the floor. A footprint where each foot lands (left blue,
# right red) and a line along every glide: the stretch the bike rolls with both feet off the
# floor, green while it lasts and yellow once a foot is down again. World 0 only.
_ride = {"glides": [], "open": None, "prints": [], "was_down": None, "last_x": None}
_MAX_GLIDES, _MAX_PRINTS = 30, 60


def _track_ride(env) -> None:
    try:
        bike = env.scene["bike"].data.root_link_pos_w[0, :2].tolist()
        down = (env.scene.sensors["feet_floor_contact"].data.found[0] > 0).tolist()
    except (KeyError, AttributeError):
        return  # not a push task
    robot = env.scene["robot"]
    sites = robot.find_sites(("left_foot", "right_foot"))[0]
    feet = robot.data.site_pos_w[0, sites, :2].tolist()
    if _ride["last_x"] is not None and bike[0] < _ride["last_x"] - 0.5:  # the episode restarted
        _ride.update(glides=[], open=None, prints=[], was_down=None)
    _ride["last_x"] = bike[0]
    was_down = _ride["was_down"] or down
    for foot in (0, 1):
        if down[foot] and not was_down[foot]:
            _ride["prints"] = (_ride["prints"] + [(foot, feet[foot])])[-_MAX_PRINTS:]
    if not any(down):  # gliding: start a line, or stretch the open one
        start = _ride["open"][0] if _ride["open"] else bike
        _ride["open"] = (start, bike)
    elif _ride["open"]:
        _ride["glides"] = (_ride["glides"] + [_ride["open"]])[-_MAX_GLIDES:]
        _ride["open"] = None
    _ride["was_down"] = down


def _glide_length(glide) -> float:
    (x0, y0), (x1, y1) = glide
    return math.hypot(x1 - x0, y1 - y0)


def _draw_ride(scn) -> None:
    import mujoco
    import numpy as np

    def add(kind, rgba, label=""):
        if scn.ngeom >= scn.maxgeom:
            return None
        geom = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        mujoco.mjv_initGeom(
            geom=geom,
            type=kind,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array(rgba, dtype=np.float32),
        )
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.label = label
        return geom

    for foot, (x, y) in _ride["prints"]:
        geom = add(
            mujoco.mjtGeom.mjGEOM_CYLINDER.value,
            [0.2, 0.4, 1, 0.9] if foot == 0 else [1, 0.25, 0.2, 0.9],
        )
        if geom is not None:
            geom.size[:] = [0.03, 0.03, 0.003]
            geom.pos[:] = [x, y, 0.003]
    glides = [(g, [1.0, 0.85, 0.1, 1.0]) for g in _ride["glides"]]
    if _ride["open"]:
        glides.append((_ride["open"], [0.2, 1.0, 0.3, 1.0]))
    for glide, rgba in glides:
        length = _glide_length(glide)
        if length < 0.02:
            continue
        (x0, y0), (x1, y1) = glide
        geom = add(mujoco.mjtGeom.mjGEOM_CAPSULE.value, rgba, f"{length:.2f} m")
        if geom is not None:
            mujoco.mjv_connector(
                geom=geom,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE.value,
                width=0.015,
                from_=np.array([x0, y0, 0.01]),
                to=np.array([x1, y1, 0.01]),
            )


_selection_marker = NativeMujocoViewer._add_env_selection_marker


def _selection_marker_with_ride(self, viewer) -> None:
    _selection_marker(self, viewer)
    _draw_ride(viewer.user_scn)


NativeMujocoViewer._add_env_selection_marker = _selection_marker_with_ride


# Native viewer, push tasks: a second text box (top right) with the speed command, the bike's
# speed, whether each foot is on the floor and its height, and the lift button.
def _ride_overlay(viewer_self) -> tuple | None:
    import mujoco

    env = viewer_self.env.unwrapped
    i = viewer_self.env_idx
    try:
        bike = env.scene["bike"].data
        feet = env.scene.sensors["feet_floor_contact"].data
        command = env.command_manager.get_command("twist")[i]
    except (KeyError, AttributeError):
        return None  # not a push task
    robot = env.scene["robot"]
    sites = robot.find_sites(("left_foot", "right_foot"))[0]
    height = 100.0 * (robot.data.site_pos_w[i, sites, 2] - env.scene.env_origins[i, 2])
    down = feet.found[i] > 0
    rows = {
        "Speed command": f"{float(command[0]):.2f} m/s",
        "Bike speed": f"{float(bike.root_link_lin_vel_b[i, 0]):.2f} m/s",
        "Left foot": f"{'ON FLOOR' if down[0] else 'in the air'}  {float(height[0]):4.1f} cm",
        "Right foot": f"{'ON FLOOR' if down[1] else 'in the air'}  {float(height[1]):4.1f} cm",
    }
    current = _glide_length(_ride["open"]) if _ride["open"] else 0.0
    done = [_glide_length(g) for g in _ride["glides"]]
    rows["Glide now"] = f"{current:.2f} m" if _ride["open"] else "-"
    rows["Last glide"] = f"{done[-1]:.2f} m" if done else "-"
    rows["Longest glide"] = f"{max(done + [current]):.2f} m" if done or current else "-"
    if any(hasattr(term, "hold_lift") for term in _velocity_terms):
        rows["Lift button (L)"] = "HELD" if float(command[1]) > 0.5 else "off"
    return (
        mujoco.mjtFontScale.mjFONTSCALE_150.value,
        mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,
        "\n".join(rows),
        "\n".join(rows.values()),
    )


_status_overlay = NativeMujocoViewer._set_status_overlay


def _status_overlay_with_ride(self, viewer) -> None:
    class Capture:  # mjlab sets its own box through set_texts; add ours to the same call
        texts = None

        def set_texts(self, texts):
            self.texts = texts

    capture = Capture()
    _status_overlay(self, capture)
    ride = _ride_overlay(self)
    viewer.set_texts([t for t in (capture.texts, ride) if t is not None])


NativeMujocoViewer._set_status_overlay = _status_overlay_with_ride

# Repository root on the import path, so the tasks in experiments/ can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiments  # noqa: F401  (registers every experiment's task with mjlab)
from k1bike.paths import LOGS_DIR

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--forward-speed",
        type=float,
        metavar="MPS",
        help="Hold a fixed forward-speed command in m/s during playback.",
    )
    options, remaining = parser.parse_known_args()
    _forward_speed = options.forward_speed
    if _forward_speed is not None:
        if not math.isfinite(_forward_speed) or _forward_speed < 0.0:
            parser.error("--forward-speed must be a finite, nonnegative number")
        print(f"[playback] Fixed forward-speed command: {_forward_speed:g} m/s")
    if "--help" in remaining or "-h" in remaining:
        print(parser.format_help())
    sys.argv[1:] = remaining
    # Logs in logs/<experiment>/ instead of mjlab's default logs/rsl_rl/<experiment>/.
    if not any(arg.startswith("--log-root") for arg in sys.argv[1:]):
        sys.argv += ["--log-root", str(LOGS_DIR)]
    main()
