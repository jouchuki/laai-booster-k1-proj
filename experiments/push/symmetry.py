"""Left-right mirroring of the push tasks' observations and actions, for rsl_rl's symmetry.

rsl_rl's `Symmetry` extension (Mittal et al., "Symmetry Considerations for Learning Task
Symmetric Robot Policies", ICRA 2024) calls `mirror` on every PPO mini-batch: it appends the
mirrored copy of each sample, so the policy and the critic also learn from the mirror image of
every situation (data augmentation).

The mirror plane is the robot's sagittal plane (x forward, y left, z up): y flips, so do the
roll and yaw components of rotations. Left and right joints swap. Their axes are the same on
both sides in the K1 model, so pitch joints keep their sign and roll and yaw joints flip it.

Joint positions and actions are mirrored as deviations from each side's own seated default
pose. The legs' default pose is an exact mirror image; the arms' differs by up to 0.18 rad
between sides (the hands are welded to the scanned grips), so a mirrored arm state is the
same deviation from the other arm's seated pose, not the exact mirror image of its angle.
"""

from __future__ import annotations

import torch

# Mirror of one frame of each observation term: (index permutation, sign) or a joint term.
_VECTOR = ([0, 1, 2], [1.0, -1.0, 1.0])  # linear velocity, gravity direction: y flips
_ROTATION = ([0, 1, 2], [-1.0, 1.0, -1.0])  # angular velocity: roll and yaw flip
_TERMS = {
    "base_ang_vel": _ROTATION,
    "projected_gravity": _VECTOR,
    "base_lin_vel": _VECTOR,
    "command": ([0, 1, 2], [1.0, -1.0, -1.0]),  # forward speed, sideways speed, turn rate
    "saddle_load": ([0], [1.0]),
    "feet_contact": ([1, 0], [1.0, 1.0]),  # left foot, right foot
    # The bike's gravity direction, angular velocity and linear velocity, in its own frame.
    "bike_lean": (
        _VECTOR[0] + [3 + i for i in _ROTATION[0]] + [6 + i for i in _VECTOR[0]],
        _VECTOR[1] + _ROTATION[1] + _VECTOR[1],
    ),
    "bike_line": ([0, 1], [-1.0, -1.0]),  # sideways offset from the line, heading
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")


def joint_mirror(names: list[str]) -> tuple[list[int], list[float]]:
    """Index of each joint's partner on the other side, and the sign to apply."""
    swap = {"left_": "right_", "right_": "left_"}
    perm, sign = [], []
    for name in names:
        side = "left_" if "left_" in name else "right_" if "right_" in name else None
        partner = name.replace(side, swap[side]) if side else name
        perm.append(names.index(partner))
        sign.append(-1.0 if ("roll" in name or "yaw" in name) else 1.0)
    return perm, sign


def _group_mirror(env, group: str, joints) -> tuple[torch.Tensor, torch.Tensor]:
    """Permutation and signs that mirror one observation group's flat vector."""
    manager = env.observation_manager
    perm, sign, start = [], [], 0
    for name, (dim,), cfg in zip(
        manager.active_terms[group],
        manager.group_obs_term_dim[group],
        manager._group_obs_term_cfgs[group],
        strict=True,
    ):
        if name in _JOINT_TERMS:
            frame_perm, frame_sign = joints
        elif name in _TERMS:
            frame_perm, frame_sign = _TERMS[name]
        else:
            raise KeyError(f"No left-right mirror defined for observation term '{group}/{name}'")
        frames = max(cfg.history_length, 1)
        size = len(frame_perm)
        if dim != frames * size:
            raise ValueError(f"'{group}/{name}': {dim} values, expected {frames} x {size}")
        for frame in range(frames):  # history is stored oldest first, one whole frame each
            perm += [start + frame * size + i for i in frame_perm]
            sign += frame_sign
        start += dim
    return torch.tensor(perm), torch.tensor(sign)


def mirror_maps(env) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Mirror maps of every observation group and of the actions (cached on the env)."""
    maps = getattr(env, "_laai_mirror_maps", None)
    if maps is None:
        joints = joint_mirror(list(env.action_manager.get_term("joint_pos").target_names))
        maps = {g: _group_mirror(env, g, joints) for g in env.observation_manager.active_terms}
        maps["_actions"] = (torch.tensor(joints[0]), torch.tensor(joints[1]))
        env._laai_mirror_maps = maps
    return maps


def _apply(x: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return x[..., perm.to(x.device)] * sign.to(x.device, x.dtype)


def mirror(env, obs=None, actions=None):
    """rsl_rl data augmentation function: the batch followed by its mirror image.

    `obs` is a TensorDict of observation groups, `actions` a [batch, 20] tensor; either may be
    None. Each returned batch is twice as long: the originals, then their mirrored copies.
    """
    maps = mirror_maps(env.unwrapped)
    if obs is not None:
        mirrored = obs.clone()
        for group in obs.keys():
            mirrored[group] = _apply(obs[group], *maps[group])
        obs = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        actions = torch.cat([actions, _apply(actions, *maps["_actions"])], dim=0)
    return obs, actions
