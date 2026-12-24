"""Real and reference motion windows for the AMP discriminator."""

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse

from ..motion import AMP_STEPS


class DiscriminatorHistory(ManagerTermBase):
    """Append once per control step, even when observations are read again during a partial reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.history = torch.zeros(env.num_envs, AMP_STEPS, 65, device=env.device)
        self.last_step = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        self.last_step[env_ids if env_ids is not None else slice(None)] = -1

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        data = env.scene["robot"].data
        current = torch.cat((data.root_ang_vel_b, data.joint_pos, data.joint_vel), dim=-1)[:, None]
        window = torch.cat((self.history[:, 1:], current), dim=1)
        # Match Isaac Lab circular-buffer initialization by repeating the first new frame.
        first = (self.last_step < 0)[:, None, None]
        fresh = (self.last_step != env.common_step_counter)[:, None, None]
        self.history.copy_(torch.where(first, current, torch.where(fresh, window, self.history)))
        self.last_step.fill_(env.common_step_counter)
        return self.history


def discriminator_demo(env: ManagerBasedEnv) -> torch.Tensor:
    """Four chronological samples from the same expert clip."""
    state = env.motion.state
    angular = quat_apply_inverse(state["root_rot"], state["root_ang_vel"])
    return torch.cat((angular, state["dof_pos"], state["dof_vel"]), dim=-1)
