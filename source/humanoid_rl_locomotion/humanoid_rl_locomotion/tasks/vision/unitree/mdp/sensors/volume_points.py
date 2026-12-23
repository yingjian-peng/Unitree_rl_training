"""Rigid-body sample points and their interaction with virtual terrain edges."""

from dataclasses import MISSING
from typing import NamedTuple

import torch

from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat

from ..terrains.edges import EdgeCylinders


class VolumePointsData(NamedTuple):
    speed: torch.Tensor
    depth: torch.Tensor


class VolumePoints(SensorBase):
    def _initialize_impl(self):
        super()._initialize_impl()
        self.local = torch.cartesian_prod(
            *[
                torch.linspace(*bounds, count, device=self.device)
                for bounds, count in zip(self.cfg.bounds, self.cfg.counts, strict=True)
            ]
        )
        shape = (self._num_envs, len(self.cfg.body_names), len(self.local))
        self._data = VolumePointsData(torch.empty(shape, device=self.device), torch.empty(shape, device=self.device))

    def bind(self, robot, segments):
        self.robot = robot
        self.body_ids = robot.find_bodies(self.cfg.body_names, preserve_order=True)[0]
        self.edges = EdgeCylinders(segments, self.cfg.edge_radius, self.device)

    def sample(self, pos, quat, linear, angular):
        offsets = self.local @ matrix_from_quat(quat).transpose(-2, -1)
        points = pos.unsqueeze(-2) + offsets
        velocity = linear.unsqueeze(-2) + torch.linalg.cross(angular.unsqueeze(-2), offsets)
        return velocity.norm(dim=-1), self.edges.depth(points)

    def _update_buffers_impl(self, env_ids):
        data = self.robot.data
        ids = env_ids[:, None], self.body_ids
        speed, depth = self.sample(
            data.body_link_pos_w[ids],
            data.body_link_quat_w[ids],
            data.body_link_lin_vel_w[ids],
            data.body_link_ang_vel_w[ids],
        )
        self._data.speed[env_ids] = speed
        self._data.depth[env_ids] = depth

    @property
    def data(self):
        """Point speed and penetration depth, each shaped (environments, bodies, points)."""
        self._update_outdated_buffers()
        return self._data


@configclass
class VolumePointsCfg(SensorBaseCfg):
    class_type: type = VolumePoints
    body_names: tuple[str, ...] = MISSING
    bounds: tuple[tuple[float, float], ...] = MISSING
    counts: tuple[int, int, int] = MISSING
    edge_radius: float = MISSING
