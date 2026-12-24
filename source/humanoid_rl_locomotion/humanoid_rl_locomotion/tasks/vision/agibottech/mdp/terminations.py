"""Terrain-relative fall detection for X2."""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


def root_height_below_minimum_adaptive(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Measure pelvis height above mean valid terrain hits, falling back to world zero."""
    z = env.scene.sensors[sensor_cfg.name].data.ray_hits_w[..., 2]
    valid = torch.isfinite(z)
    ground = z.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return env.scene[asset_cfg.name].data.root_pos_w[:, 2] - ground < minimum_height
