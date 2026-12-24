"""Terrain progression for X2."""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import terrain_levels_vel


def terrain_levels_after_episode(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Ignore pre-spawn root positions when Isaac Lab runs the initial reset."""
    active = env.episode_length_buf[env_ids] > 0
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    else:
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    return terrain_levels_vel(env, env_ids[active])
