"""Velocity targets for X2 reference resets and timed command changes."""

import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse


class X2VelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()
        first = self.command_counter[env_ids] == 0
        timed_ids = env_ids[~first]
        if timed_ids.numel():
            super()._resample_command(timed_ids)
        ids = env_ids[first]
        if not ids.numel():
            return

        # Frame zero must be the same sample used by the reference reset event.
        state = self._env.motion.state
        quat = state["root_rot"][ids, 0]
        linear = quat_apply_inverse(quat, state["root_vel"][ids, 0])
        angular = quat_apply_inverse(quat, state["root_ang_vel"][ids, 0])
        limits = self.cfg.ranges
        self.vel_command_b[ids, 0] = linear[:, 0].clamp(*limits.lin_vel_x)
        self.vel_command_b[ids, 1] = linear[:, 1].clamp(*limits.lin_vel_y)
        self.vel_command_b[ids, 2] = angular[:, 2].clamp(*limits.ang_vel_z)
        self.is_standing_env[ids] = False


@configclass
class X2VelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = X2VelocityCommand
