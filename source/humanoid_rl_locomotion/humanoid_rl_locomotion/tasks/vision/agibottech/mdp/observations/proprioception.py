"""X2 body-frame orientation and privileged key-point positions."""

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, quat_conjugate, quat_mul, yaw_quat


def root_local_rot_tan_norm(env: ManagerBasedEnv) -> torch.Tensor:
    """Root tangent and normal in the heading frame, using Isaac Lab's WXYZ convention."""
    q = env.scene["robot"].data.root_quat_w
    rotation = matrix_from_quat(quat_mul(quat_conjugate(yaw_quat(q)), q))
    return torch.cat((rotation[:, :, 0], rotation[:, :, 2]), dim=-1)


def key_body_pos_b(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Express ordered key points relative to the root in its full body frame."""
    data = env.scene[asset_cfg.name].data
    offsets = data.body_pos_w[:, asset_cfg.body_ids] - data.root_pos_w[:, None]
    return quat_apply_inverse(data.root_quat_w[:, None].expand(-1, offsets.size(1), -1), offsets).flatten(1)
