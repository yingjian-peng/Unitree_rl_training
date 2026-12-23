"""Paired ankle height scans using the scene's existing terrain mesh."""

from dataclasses import MISSING

import torch

from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, yaw_quat
from isaaclab.utils.warp import raycast_mesh


class FootScanner(SensorBase):
    """Read left/right ground hits at the configured ankle-frame offsets."""

    def _initialize_impl(self):
        super()._initialize_impl()
        self.ray_x = torch.tensor(self.cfg.ray_x, device=self.device)
        self._hits = torch.empty(self._num_envs, 2, len(self.cfg.ray_x), 3, device=self.device)

    def bind(self, robot, contact, mesh):
        self.robot = robot
        self.contact = contact
        self.mesh = mesh
        self.feet = robot.find_bodies(self.cfg.body_names, preserve_order=True)[0]
        self.contact_ids = contact.find_bodies(self.cfg.body_names, preserve_order=True)[0]

    def contacts(self):
        forces = self.contact.data.net_forces_w_history[:, :, self.contact_ids]
        return forces.norm(dim=-1).amax(dim=1) > self.cfg.contact_threshold

    def scan(self, pos, quat):
        heading = matrix_from_quat(yaw_quat(quat))[..., :, 0]
        starts = pos.unsqueeze(-2) + heading.unsqueeze(-2) * self.ray_x[:, None]
        starts[..., 2] += self.cfg.ray_height
        down = torch.zeros_like(starts)
        down[..., 2] = -1
        return raycast_mesh(starts, down, self.mesh)[0]

    def _update_buffers_impl(self, env_ids):
        data = self.robot.data
        ids = env_ids[:, None], self.feet
        self._hits[env_ids] = self.scan(data.body_link_pos_w[ids], data.body_link_quat_w[ids])

    @property
    def data(self):
        """World-space hit positions, shaped (environments, feet, rays, xyz)."""
        self._update_outdated_buffers()
        return self._hits


@configclass
class FootScannerCfg(SensorBaseCfg):
    class_type: type = FootScanner
    body_names: tuple[str, str] = MISSING
    ray_x: tuple[float, ...] = MISSING
    ray_height: float = 20.0
    contact_threshold: float = 1.0
