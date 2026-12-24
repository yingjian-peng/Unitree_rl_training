"""X2 depth noise and per-environment, one-frame sensor latency."""

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul


@configclass
class DepthDRCfg:
    enabled: bool = True
    noise_sigma_range: tuple[float, float] = (0.0, 0.02)
    hole_prob_range: tuple[float, float] = (0.0, 0.05)
    scale_range: tuple[float, float] = (0.98, 1.02)
    delay_k_max: int = 1
    extrinsics_pos_m: float = 0.01
    extrinsics_angle_rad: float = 0.0174533
    enable_extrinsics: bool = True


def normalize_depth(depth, max_depth):
    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    return depth.clamp(0.0, max_depth) / max_depth - 0.5


class DepthDRState:
    def __init__(self, camera, cfg: DepthDRCfg):
        if cfg.delay_k_max not in (0, 1):
            raise ValueError("The X2 depth buffer supports zero or one frame of delay.")
        self.cfg = cfg
        self.scale = torch.ones_like(camera.frame, dtype=torch.float32)
        self.delay = torch.zeros_like(camera.frame)
        self.frame = torch.full_like(camera.frame, -1)
        self.previous = self.scale.new_zeros((len(camera.frame), *camera.image_shape, 1))
        self.output = torch.zeros_like(self.previous)
        self.nominal = None

    def reset(self, camera, ids):
        cfg = self.cfg
        self.frame[ids] = -1
        self.previous[ids] = 0
        self.output[ids] = 0
        self.scale[ids] = torch.empty(len(ids), device=self.frame.device).uniform_(*cfg.scale_range)
        self.delay[ids] = torch.randint(cfg.delay_k_max + 1, (len(ids),), device=self.frame.device)
        if cfg.enable_extrinsics:
            # Isaac Lab 2.3 exposes world pose setters only. Use the camera's local XForm view
            # so the perturbation follows the moving head and never accumulates across resets.
            view = camera._view
            if self.nominal is None:
                self.nominal = tuple(t.clone().to(self.frame.device) for t in view.get_local_poses())
            pos, quat = self.nominal
            delta = torch.empty(len(ids), 3, device=self.frame.device)
            translation = pos[ids] + delta.uniform_(-cfg.extrinsics_pos_m, cfg.extrinsics_pos_m)
            angles = delta.uniform_(-cfg.extrinsics_angle_rad, cfg.extrinsics_angle_rad)
            rotation = quat_mul(quat_from_euler_xyz(*angles.unbind(-1)), quat[ids])
            view.set_local_poses(translations=translation, orientations=rotation, indices=ids)
            camera.reset(ids)

    def process(self, depth, frame, max_depth):
        cfg = self.cfg
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0) * self.scale[:, None, None, None]
        sample = torch.empty_like(self.scale)
        if cfg.noise_sigma_range[1] > 0:
            sigma = sample.uniform_(*cfg.noise_sigma_range)[:, None, None, None]
            depth = depth + torch.randn_like(depth) * sigma
        if cfg.hole_prob_range[1] > 0:
            probability = sample.uniform_(*cfg.hole_prob_range)[:, None, None, None]
            depth = depth.masked_fill(torch.rand_like(depth) < probability, 0.0)
        current = normalize_depth(depth, max_depth)
        # Isaac Lab can query observations more than once per render, including on partial reset.
        fresh = (frame != self.frame)[:, None, None, None]
        delayed = ((self.delay == 1) & (self.frame >= 0))[:, None, None, None]
        self.output.copy_(torch.where(fresh, torch.where(delayed, self.previous, current), self.output))
        self.previous.copy_(torch.where(fresh, current, self.previous))
        self.frame.copy_(frame)
        return self.output


def depth_image_5d(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg):
    """Return normalized optical-axis depth in (batch, time, height, width, channel) order."""
    camera = env.scene[sensor_cfg.name]
    depth = camera.data.output["distance_to_image_plane"]
    far = camera.cfg.spawn.clipping_range[1]
    state = getattr(env, "depth_dr_state", None)
    # PLAY and the initial observation shape probe have no randomization state.
    image = normalize_depth(depth, far) if state is None else state.process(depth, camera.frame, far)
    return image.unsqueeze(1)
