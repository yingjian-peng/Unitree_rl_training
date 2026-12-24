"""Weighted X2 reference windows in Isaac Lab 2.3 WXYZ convention."""

import json
from pathlib import Path

import numpy as np
import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_apply_inverse, quat_conjugate, quat_mul

AMP_STEPS = 4
KEY_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
)


def _slerp(q0, q1, alpha):
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    angle = dot.abs().clamp_max(1.0).acos()
    sine = angle.sin()
    blended = (((1 - alpha) * angle).sin() * q0 + (alpha * angle).sin() * q1) / sine.clamp_min(1e-8)
    # Match the source's midpoint fallback for nearly identical rotations.
    blended = torch.where(sine < 0.001, (q0 + q1) * 0.5, blended)
    return torch.nn.functional.normalize(torch.where(dot.abs() >= 1, q0, blended), dim=-1)


class X2Motion:
    """Keep the clip fixed during an episode and resample a continuous start time each step."""

    def __init__(self, directory, robot, num_envs, device, step_dt):
        directory = Path(directory)
        meta = json.loads((directory / "manifest.json").read_text())
        self.fps = meta["fps"]
        if meta["root_rot_convention"] != "wxyz" or meta["loop_mode"] != 0 or self.fps != 50:
            raise ValueError("X2 requires clamped 50 Hz WXYZ reference clips")
        if list(robot.joint_names) != meta["joint_names"] or tuple(meta["key_body_names"]) != KEY_BODY_NAMES:
            raise ValueError("X2 motion joint or key body order mismatch")
        robot.find_bodies(list(KEY_BODY_NAMES), preserve_order=True)
        self.weights = torch.tensor([c["weight"] for c in meta["clips"]], device=device, dtype=torch.float32)
        if not torch.isfinite(self.weights).all() or (self.weights <= 0).any():
            raise ValueError("Expected positive finite X2 motion weights")
        self.weights /= self.weights.sum()
        path = directory / "motions.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing X2 reference data {path}. See {directory / 'README.md'}")
        with np.load(path, allow_pickle=False) as archive:
            if archive["names"].tolist() != [c["name"] for c in meta["clips"]]:
                raise ValueError("X2 motion archive and manifest differ")
            lengths = archive["lengths"]
            if lengths.shape != (len(self.weights),) or (lengths <= AMP_STEPS * step_dt * self.fps + 1).any():
                raise ValueError("Invalid X2 motion lengths")
            self.lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
            self.starts = self.lengths.cumsum(0) - self.lengths
            self.frames = {}
            for name, shape in (("root_pos", (3,)), ("root_rot", (4,)), ("dof_pos", (31,)), ("key_body_pos", (6, 3))):
                values = archive[name]
                if values.shape != (lengths.sum(), *shape) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid X2 motion field {name}")
                self.frames[name] = torch.as_tensor(values, dtype=torch.float32, device=device)

        q = self.frames["root_rot"]
        if (q.norm(dim=-1) - 1).abs().max() > 1e-4:
            raise ValueError("Non-unit X2 root quaternion")
        # Repeat the penultimate velocity at every clip boundary. Never differentiate across clips.
        index = torch.arange(len(q), device=device)
        index[self.starts + self.lengths - 1] -= 1
        for src, dst in (("root_pos", "root_vel"), ("dof_pos", "dof_vel")):
            self.frames[dst] = self.frames[src].diff(dim=0)[index] * self.fps
        delta = quat_mul(quat_conjugate(q[:-1]), q[1:])
        self.frames["root_ang_vel"] = quat_apply(q[:-1], axis_angle_from_quat(delta))[index] * self.fps
        self.step_frames = step_dt * self.fps
        self.offsets = torch.arange(AMP_STEPS, device=device) * self.step_frames
        self.clip_ids = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.positions = torch.zeros(num_envs, AMP_STEPS, device=device)
        self.state = {
            name: value.new_zeros((num_envs, AMP_STEPS, *value.shape[1:])) for name, value in self.frames.items()
        }
        self.state["root_rot"][..., 0] = 1.0

    def reset(self, ids):
        self.clip_ids[ids] = torch.multinomial(self.weights, len(ids), replacement=True)
        self.sample(ids)

    def sample(self, ids=slice(None)):
        clips = self.clip_ids[ids]
        last = self.lengths[clips] - 1
        start = torch.rand(clips.shape, device=clips.device) * (last - AMP_STEPS * self.step_frames)
        positions = start[:, None] + self.offsets
        self.positions[ids] = positions
        lower = positions.long()
        alpha = (positions - lower.float()).unsqueeze(-1)
        left = self.starts[clips, None] + lower
        right = self.starts[clips, None] + torch.minimum(lower + 1, last[:, None])
        for name, frames in self.frames.items():
            a, b = frames[left], frames[right]
            if name == "root_rot":
                result = _slerp(a, b, alpha)
            else:
                result = torch.lerp(a, b, alpha.unsqueeze(-1) if name == "key_body_pos" else alpha)
            self.state[name][ids] = result

    @property
    def key_body_pos_b(self):
        q = self.state["root_rot"].unsqueeze(-2).expand(-1, -1, len(KEY_BODY_NAMES), -1)
        return quat_apply_inverse(q, self.state["key_body_pos"] - self.state["root_pos"].unsqueeze(-2))
