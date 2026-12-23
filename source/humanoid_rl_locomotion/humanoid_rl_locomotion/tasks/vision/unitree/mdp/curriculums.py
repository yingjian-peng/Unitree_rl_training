"""Parkour terrain progression from per-episode command tracking scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tracking_terrain_levels(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    linear_thresholds: tuple[float, float],
    yaw_threshold: float,
) -> torch.Tensor:
    """Move only reset environments. Isaac Lab handles the bottom and top rows."""
    terrain = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")
    linear = command.metrics["tracking_exp_vel_xy"][env_ids]
    yaw = command.metrics["tracking_exp_vel_yaw"][env_ids]
    # The initial reset has no episode to score.
    played = env.episode_length_buf[env_ids] > 0
    low, high = linear_thresholds
    promote = played & (linear > high) & (yaw > yaw_threshold)
    demote = played & (linear < low)
    terrain.update_env_origins(env_ids, promote, demote)
    return terrain.terrain_levels.float().mean()
