"""Parkour reward terms for the pelvis-rooted G1."""

import torch

from isaaclab.utils.math import quat_apply_inverse, yaw_quat


# Task tracking and standing


def heading_error(env, command_name):
    """Match the reference's saturated yaw command, including turn-in-place."""
    return env.command_manager.get_command(command_name)[:, 2].abs()


def dont_wait(env, command_name):
    forward = env.command_manager.get_command(command_name)[:, 0] > 0.3
    speed = env.scene["robot"].data.root_lin_vel_b[:, 0]
    return forward * ((speed < 0.15).float() + (speed < 0).float() + (speed < -0.15).float())


def stand_still(env, command_name, offset):
    data = env.scene["robot"].data
    cmd = env.command_manager.get_command(command_name)
    idle = (cmd[:, :2].norm(dim=1) < 0.15) & (cmd[:, 2].abs() < 0.15)
    return idle * ((data.joint_pos - data.default_joint_pos).abs().sum(dim=1) - offset)


# Posture, joints and actuators


def link_tilt(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    quat = data.body_quat_w[:, asset_cfg.body_ids[0]]
    return quat_apply_inverse(quat, data.GRAVITY_VEC_W)[:, :2].square().sum(dim=1)


def hip_deviation(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    return (data.joint_pos - data.default_joint_pos)[:, asset_cfg.joint_ids].square().sum(dim=1)


def normalized_power(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    power = (data.applied_torque * data.joint_vel)[:, ids]
    return (power / data.joint_stiffness[:, ids].clamp_min(1e-6)).square().sum(dim=1)


def torque_excess(env, limit_ratio):
    data = env.scene["robot"].data
    excess = data.applied_torque.abs() - limit_ratio * data.joint_effort_limits
    return excess.clamp_min(0).square().sum(dim=1)


# Foot support and virtual terrain edges


def single_support_time(env, command_name, sensor_cfg):
    data = env.scene[sensor_cfg.name].data
    contact = data.current_contact_time[:, sensor_cfg.body_ids]
    air = data.current_air_time[:, sensor_cfg.body_ids]
    single = (contact > 0).sum(dim=1) == 1
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=1) > 0.15) | (cmd[:, 2].abs() > 0.15)
    return (air + contact).amin(dim=1) * (single & moving)


def support_gap(ankle_z, hits_z, contact, sole_offset):
    gap = (ankle_z.unsqueeze(-1) - sole_offset - hits_z).clamp(0.0, 0.3)
    valid = torch.isfinite(hits_z) & contact.unsqueeze(-1)
    return torch.where(valid, gap, 0.0).sum(dim=(1, 2))


def feet_at_plane(env, sole_offset):
    sensor = env.scene["foot_scanner"]
    data = sensor.robot.data
    pos = data.body_link_pos_w[:, sensor.feet]
    return support_gap(pos[..., 2], sensor.data[..., 2], sensor.contacts(), sole_offset)


def feet_flat_ori(env):
    sensor = env.scene["foot_scanner"]
    data = sensor.robot.data
    quat = data.body_link_quat_w[:, sensor.feet]
    gravity = data.GRAVITY_VEC_W[:, None].expand(-1, 2, -1)
    tilt = quat_apply_inverse(quat, gravity)[..., :2].norm(dim=-1)
    return (tilt * sensor.contacts()).sum(dim=1)


def feet_close_xy(env, threshold, variance):
    sensor = env.scene["foot_scanner"]
    data = sensor.robot.data
    left, right = data.body_link_pos_w[:, sensor.feet].unbind(1)
    lateral = quat_apply_inverse(yaw_quat(data.root_quat_w), left - right)[:, 1].abs()
    return torch.expm1((lateral - threshold).clamp_max(0) / variance)


def volume_points_penetration(env):
    samples = env.scene["leg_volume_points"].data
    return ((samples.speed + 1e-6) * samples.depth).sum(dim=(1, 2))
