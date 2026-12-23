"""Planar G1 target tracking, independent of simulator state."""

import torch


def target_velocity(delta_xy, yaw, speed_limit, distance_gain, heading_gain, yaw_limit, stop_radius):
    """Return forward-only body commands for world-frame offsets."""
    dx, dy = delta_xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    forward = dx * c + dy * s
    lateral = dy * c - dx * s
    error = torch.atan2(lateral, forward)
    speed = torch.minimum((forward * distance_gain).clamp_min(0), speed_limit)
    turn = (error * heading_gain).clamp(-yaw_limit, yaw_limit)
    moving = delta_xy.norm(dim=-1) > stop_radius
    command = torch.stack((speed, torch.zeros_like(speed), turn), dim=-1)
    return command * moving[:, None]
