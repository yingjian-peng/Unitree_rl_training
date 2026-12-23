"""Hiking in the Wild G1 clips in the local pelvis frame, at the 50 Hz control rate."""

from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

HISTORY = 10
WIDTHS = (3, 29, 29, 3, 3)
FPS = 50


def pelvis_pose(position, wxyz, joints, names):
    """Follow the source URDF's reversed torso -> pitch -> roll -> yaw -> pelvis chain."""
    yaw, roll, pitch = [names.index(f"waist_{axis}_joint") for axis in ("yaw", "roll", "pitch")]
    torso = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]])
    waist = torso * Rotation.from_euler("YX", joints[:, [pitch, roll]])
    pelvis = waist * Rotation.from_euler("Z", joints[:, yaw])
    local = joints.copy()
    local[:, [yaw, roll, pitch]] *= -1
    return position + waist.apply([0.0039635, 0, -0.044]), pelvis, local


def mirror_pose(position, rotation, joints, names):
    """Reflect across the sagittal plane before subtracting the local default posture."""
    swap = [
        names.index(name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_"))
        for name in names
    ]
    signs = [-1 if name.endswith(("_roll_joint", "_yaw_joint")) else 1 for name in names]
    mirrored = Rotation.from_quat(rotation.as_quat() * [-1, 1, -1, 1])
    return position * [1, -1, 1], mirrored, joints[:, swap] * signs


def motion_frames(position, rotation, joints, ends):
    """Store poses for replay and forward differences in world coordinates, never across joins."""
    nxt = np.arange(len(position)) + 1
    nxt[ends] = ends
    linear = (position[nxt] - position) * FPS
    angular = (rotation[nxt] * rotation.inv()).as_rotvec() * FPS
    velocity = (joints[nxt] - joints) * FPS
    return np.column_stack((position, rotation.as_quat()[:, [3, 0, 1, 2]], linear, angular, joints, velocity))


def load_motion(manifest, names, device):
    """The official no-run manifest selects a single NPZ containing concatenated clips."""
    manifest = Path(manifest).expanduser()
    files = yaml.safe_load(manifest.read_text())["selected_files"]
    if len(files) != 1:
        raise ValueError("Expected the single Hiking in the Wild no-run file")
    with np.load(manifest.parent / files[0], allow_pickle=False) as data:
        if data["framerate"].item() != FPS:
            raise ValueError("Parkour reference must be sampled at 50 Hz")
        source = data["joint_names"].tolist()
        if len(source) != 29 or len(names) != 29 or set(source) != set(names) or len(set(source)) != 29:
            raise ValueError("Expected exactly the 29 local G1 joint names")
        pos, quat, joints = (data[key].astype(np.float64) for key in ("base_pos_w", "base_quat_w", "joint_pos"))
    for array, width in ((pos, 3), (quat, 4), (joints, 29)):
        if array.shape != (len(pos), width) or not np.isfinite(array).all():
            raise ValueError("Invalid G1 motion shape or non-finite samples")
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-3):
        raise ValueError("Invalid reference quaternions")
    # The release has no clip metadata. No within-clip displacement exceeds 0.075 m.
    cuts = np.flatnonzero(np.linalg.norm(np.diff(pos, axis=0), axis=1) > 0.1) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, len(pos)] - 1
    if np.any(ends - starts + 1 < HISTORY):
        raise ValueError("Reference clip shorter than the AMP history")
    pose = pelvis_pose(pos, quat, joints[:, [source.index(n) for n in names]], names)
    frames = np.stack([motion_frames(*p, ends) for p in (pose, mirror_pose(*pose, names))])
    return (
        torch.as_tensor(frames, dtype=torch.float32, device=device),
        torch.as_tensor(starts, device=device),
        torch.as_tensor(ends, device=device),
    )


class MotionSampler:
    """Sample by clip duration with independent clocks and per-clip mirror flags."""

    def __init__(self, starts, ends, count, seed):
        self.starts, self.ends = starts, ends
        self.ids = torch.arange(count, device=starts.device)
        self.generator = torch.Generator(device=starts.device).manual_seed(seed)
        self.first = torch.zeros_like(self.ids)
        self.last = torch.zeros_like(self.ids)
        self.mirror = torch.zeros_like(self.ids)
        self.origin = torch.zeros_like(self.ids)
        self.ages = torch.arange(HISTORY - 1, -1, -1, device=starts.device)
        self.reset(self.ids, 0)

    def reset(self, ids, step):
        random = torch.rand((3, len(ids)), device=self.ids.device, generator=self.generator)
        clip = torch.searchsorted(self.ends, (random[0] * (self.ends[-1] + 1)).long())
        start, end = self.starts[clip], self.ends[clip]
        self.first[ids] = start + (random[1] * 0.9 * (end - start)).long()
        self.last[ids] = end
        self.mirror[ids] = (random[2] < 0.5).long()
        self.origin[ids] = step

    def indices(self, step):
        current = self.first + (step - self.origin)
        expired = self.ids[current > self.last]
        if len(expired):
            self.reset(expired, step)
            current[expired] = self.first[expired]
        return torch.maximum(current[:, None] - self.ages, self.first[:, None])
