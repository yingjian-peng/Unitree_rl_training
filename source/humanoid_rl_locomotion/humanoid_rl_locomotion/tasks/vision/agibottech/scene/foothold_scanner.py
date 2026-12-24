"""Foot-mounted ray patterns for the opposite foot's landing area."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from ..mdp.rewards.foothold import FootholdCfg


def foothold_grid_pattern(cfg, device):
    x = torch.arange(cfg.x_range[0], cfg.x_range[1] + 1e-9, cfg.resolution, device=device)
    y = torch.arange(cfg.y_range[0], cfg.y_range[1] + 1e-9, cfg.resolution, device=device)
    xx, yy = torch.meshgrid(x, y, indexing="xy")
    starts = torch.stack((xx, yy, torch.zeros_like(xx)), dim=-1).reshape(-1, 3)
    directions = torch.zeros_like(starts)
    directions[:, 2] = -1
    return starts, directions


@configclass
class FootholdGridPatternCfg:
    func: Callable = foothold_grid_pattern
    x_range: tuple[float, float] = (0.05, 0.65)
    y_range: tuple[float, float] = (-1.10, -0.20)
    resolution: float = 0.02


def foothold_scanner(side: str, cfg: FootholdCfg) -> RayCasterCfg:
    band = {"left": cfg.left_ray_y_range, "right": cfg.right_ray_y_range}[side]
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{side}_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, cfg.ray_origin_z)),
        ray_alignment="yaw",
        pattern_cfg=FootholdGridPatternCfg(x_range=cfg.ray_x_range, y_range=band, resolution=cfg.ray_resolution),
        mesh_prim_paths=["/World/ground"],
        max_distance=cfg.ray_max_distance,
    )
