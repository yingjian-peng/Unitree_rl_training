"""Terrain-conditioned velocity commands for the Parkour task."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

from ..terrains import terrain_columns
from .target_velocity import target_velocity


class ParkourVelocityCommand(CommandTerm):
    """Sample a world target on the current tile and steer in the robot's yaw frame."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.terrain = env.scene.terrain
        self.targets = self.terrain.flat_patches["target"]
        grid = self.terrain.cfg.terrain_generator
        if not grid.curriculum:
            raise ValueError("Parkour commands require deterministic terrain columns.")
        weights = {name: tile.proportion for name, tile in grid.sub_terrains.items()}
        self.columns = terrain_columns(weights, grid.num_cols)
        self.speed_ranges = torch.tensor(
            [cfg.speed_ranges[k] for k in self.columns], device=self.device
        )
        self.turn_columns = torch.tensor(
            [k == cfg.turn_terrain for k in self.columns], device=self.device
        )
        self.target_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._command = torch.zeros_like(self.target_w)
        self.speed_limit = torch.zeros(self.num_envs, device=self.device)
        self.random_yaw = torch.zeros_like(self.speed_limit)
        self.standing = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.turn_only = torch.zeros_like(self.standing)
        self.metrics["tracking_exp_vel_xy"] = torch.zeros_like(self.speed_limit)
        self.metrics["tracking_exp_vel_yaw"] = torch.zeros_like(self.speed_limit)

    @property
    def command(self):
        return self._command

    def _resample_command(self, env_ids):
        col = self.terrain.terrain_types[env_ids]
        level = self.terrain.terrain_levels[env_ids]
        slot = torch.randint(self.targets.shape[2], col.shape, device=self.device)
        self.target_w[env_ids] = self.targets[level, col, slot]
        low, high = self.speed_ranges[col].unbind(-1)
        self.speed_limit[env_ids] = torch.lerp(low, high, torch.rand_like(low))
        self.turn_only[env_ids] = self.turn_columns[col]
        self.standing[env_ids] = (
            torch.rand_like(low) < self.cfg.stand_probability
        ) & ~self.turn_only[env_ids]
        turn = torch.empty_like(low).uniform_(-self.cfg.yaw_limit, self.cfg.yaw_limit)
        self.random_yaw[env_ids] = turn * (turn.abs() > self.cfg.turn_deadband)

    def reset(self, env_ids=None):
        # The first observation after env.reset() precedes the first command manager compute().
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        extras = super().reset(env_ids)
        self._track(env_ids)
        return extras

    def _track(self, ids):
        delta = self.target_w[ids, :2] - self.robot.data.root_pos_w[ids, :2]
        cmd = target_velocity(
            delta,
            self.robot.data.heading_w[ids],
            self.speed_limit[ids],
            self.cfg.distance_gain,
            self.cfg.heading_gain,
            self.cfg.yaw_limit,
            self.cfg.stop_radius,
        )
        cmd[:, 2] = torch.where(self.turn_only[ids], self.random_yaw[ids], cmd[:, 2])
        self._command[ids] = cmd * ~self.standing[ids, None]

    def _update_command(self):
        self._track(slice(None))

    def _update_metrics(self):
        # Isaac Lab computes commands after resetting done environments. Skip their
        # initial state. Normalize by the full horizon so short episodes score less.
        xy_error = (self.command[:, :2] - self.robot.data.root_lin_vel_b[:, :2]).square().sum(dim=-1)
        yaw_error = (self.command[:, 2] - self.robot.data.root_ang_vel_b[:, 2]).square()
        weight = (self._env.episode_length_buf > 0).float() / self._env.max_episode_length
        self.metrics["tracking_exp_vel_xy"] += weight * torch.exp(-xy_error / self.cfg.linear_std**2)
        self.metrics["tracking_exp_vel_yaw"] += weight * torch.exp(-yaw_error / self.cfg.yaw_std**2)

    def _set_debug_vis_impl(self, debug_vis):
        if debug_vis and not hasattr(self, "markers"):
            green = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2))
            red = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.1))
            orange = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0))
            self.markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/ParkourCommands",
                    markers={
                        "target": sim_utils.SphereCfg(radius=0.12, visual_material=red),
                        "shaft": sim_utils.CylinderCfg(
                            axis="X", radius=0.025, height=0.8, visual_material=green
                        ),
                        "tip": sim_utils.ConeCfg(
                            axis="X", radius=0.07, height=0.2, visual_material=green
                        ),
                        "turn": sim_utils.ConeCfg(
                            axis="X", radius=0.06, height=0.25, visual_material=orange
                        ),
                    },
                )
            )
        if hasattr(self, "markers"):
            self.markers.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        base = self.robot.data.root_pos_w.clone()
        base[:, 2] += 0.85
        yaw = self.robot.data.heading_w
        zero = torch.zeros_like(yaw)
        forward = torch.stack((yaw.cos(), yaw.sin(), zero), dim=1)
        arrow = self.command[:, :1] * forward
        target = self.target_w.clone()
        target[:, 2] += 0.12
        # Orange indicates the heading one second ahead at the commanded yaw rate.
        turn = yaw + self.command[:, 2]
        tip = base + 0.4 * torch.stack((turn.cos(), turn.sin(), zero), dim=1)
        tip[:, 2] += 0.18
        angle = torch.cat((zero, yaw, yaw, turn)) / 2
        zeros = torch.zeros_like(angle)
        quat = torch.stack((angle.cos(), zeros, zeros, angle.sin()), dim=1)
        active = ~(self.turn_only | self.standing)
        scales = torch.cat(
            (active, self.command[:, 0], self.command[:, 0], self.command[:, 2] != 0)
        )
        self.markers.visualize(
            translations=torch.cat(
                (target, base + 0.4 * arrow, base + 0.9 * arrow, tip)
            ),
            orientations=quat,
            scales=scales[:, None].repeat(1, 3),
            marker_indices=torch.arange(4, device=self.device).repeat_interleave(
                self.num_envs
            ),
        )


@configclass
class ParkourVelocityCommandCfg(CommandTermCfg):
    class_type: type = ParkourVelocityCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (8.0, 12.0)
    linear_std: float = 0.5
    yaw_std: float = 0.5
    distance_gain: float = 2.0
    heading_gain: float = 2.0
    stop_radius: float = 0.4
    stand_probability: float = 0.05
    yaw_limit: float = 1.0
    turn_deadband: float = 0.5
    turn_terrain: str = "perlin_rough_stand"
    speed_ranges: dict = {
        "perlin_rough": (0.45, 1.0),
        "perlin_rough_stand": (0.0, 0.0),
        "square_gaps": (0.45, 0.8),
        "pyramid_stairs": (0.45, 0.8),
        "pyramid_stairs_high": (0.45, 0.8),
        "pyramid_stairs_inv": (0.45, 0.8),
        "pyramid_stairs_inv_high": (0.45, 0.8),
        "boxes": (0.45, 0.8),
        "mesh_boxes": (0.45, 0.8),
        "hf_pyramid_slope_inv": (0.45, 0.8),
    }

    @property
    def ranges(self):
        """Global command envelope consumed by the training script's deployment exporter."""
        from isaaclab.envs.mdp import UniformVelocityCommandCfg

        return UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, max(high for _, high in self.speed_ranges.values())),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-self.yaw_limit, self.yaw_limit),
        )
