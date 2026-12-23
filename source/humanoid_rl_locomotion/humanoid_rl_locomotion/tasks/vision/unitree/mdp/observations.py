"""Parkour depth, pelvis and AMP observations."""

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse

from .amp_motion import FPS, WIDTHS, MotionSampler, load_motion


def depth_image(env):
    # ObservationManager probes term shapes before the startup events run.
    camera = env.scene["camera"]
    camera.bind(env.scene)
    return camera.data


def pelvis_linear_velocity(env):
    """Match the reference pelvis origin, which differs from the link center of mass."""
    return env.scene["robot"].data.root_link_lin_vel_b


class AmpReference(ManagerTermBase):
    """Read an AMP window by simulation step so repeated observation queries are idempotent."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if abs(env.step_dt * FPS - 1) > 1e-6:
            raise ValueError("AMP expects a 20 ms control step")
        robot = env.scene["robot"]
        self.frames, starts, ends = load_motion(cfg.params["manifest"], robot.joint_names, env.device)
        self.sampler = MotionSampler(starts, ends, env.num_envs, int(env.cfg.seed or 0))
        flat = self.frames.flatten(0, 1)
        quat = flat[:, 3:7]
        gravity = flat.new_tensor([0, 0, -1]).expand(len(flat), 3).contiguous()
        self.features = torch.cat(
            (
                quat_apply_inverse(quat, gravity),
                flat[:, 13:42],
                flat[:, 42:],
                quat_apply_inverse(quat, flat[:, 7:10]),
                quat_apply_inverse(quat, flat[:, 10:13]),
            ),
            dim=1,
        ).view(2, -1, sum(WIDTHS))

    def reset(self, env_ids=None):
        ids = self.sampler.ids if env_ids is None else self.sampler.ids[env_ids]
        self.sampler.reset(ids, self._env.common_step_counter)

    def __call__(self, env, manifest):
        ids = self.sampler.indices(env.common_step_counter)
        window = self.features[self.sampler.mirror[:, None], ids]
        gravity, pos, vel, linear, angular = window.split(WIDTHS, dim=-1)
        data = env.scene["robot"].data
        fields = (
            gravity,
            pos - data.default_joint_pos[:, None],
            (vel - data.default_joint_vel[:, None]) * 0.05,
            linear,
            angular,
        )
        return torch.cat([field.flatten(1) for field in fields], dim=1)
