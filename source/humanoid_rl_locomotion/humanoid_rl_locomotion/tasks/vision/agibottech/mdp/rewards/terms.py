"""X2 joint penalties and foothold rewards."""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply

from .foothold import FootholdCfg
from .foothold_fsm import FootholdState


def waist_sway_hinge_l2(env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Allow small waist excursions and penalize only the excess."""
    data = env.scene[asset_cfg.name].data
    offset = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    return (offset.abs() - threshold).clamp_min(0).square().sum(dim=1)


def sole_positions(asset, body_ids, z_sole):
    """Transform the sole offset with each ankle's full orientation."""
    position = asset.data.body_pos_w[:, body_ids]
    offset = torch.zeros_like(position)
    offset[..., 2] = z_sole
    return position + quat_apply(asset.data.body_quat_w[:, body_ids], offset)


class FootholdPlacementReward(ManagerTermBase):
    """Keep foothold state private to the reward manager, including partial resets."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.state = FootholdState(env.num_envs, env.device, cfg.params["foothold_cfg"])

    def reset(self, env_ids=None):
        self.state.reset(slice(None) if env_ids is None else env_ids)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        left_ray_cfg: SceneEntityCfg,
        right_ray_cfg: SceneEntityCfg,
        foothold_cfg: FootholdCfg,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        sensor = env.scene[sensor_cfg.name]
        feet = sensor_cfg.body_ids
        return self.state.step(
            soles=sole_positions(asset, asset_cfg.body_ids, foothold_cfg.z_sole),
            yaw=euler_xyz_from_quat(asset.data.root_quat_w)[2],
            velocity=env.command_manager.get_command(command_name)[:, :2],
            first_air=sensor.compute_first_air(env.step_dt)[:, feet],
            first_contact=sensor.compute_first_contact(env.step_dt)[:, feet],
            contact=sensor.data.current_contact_time[:, feet] > 0,
            air=sensor.data.current_air_time[:, feet] > 0,
            scanners=(env.scene[left_ray_cfg.name], env.scene[right_ray_cfg.name]),
        )
