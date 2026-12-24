"""X2 reference-state initialization and depth randomization at reset."""

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg

from .observations.depth import DepthDRCfg, DepthDRState


def reset_depth_domain_randomization(env: ManagerBasedEnv, env_ids, sensor_cfg: SceneEntityCfg, dr_cfg: DepthDRCfg):
    if not dr_cfg.enabled:
        return
    camera = env.scene[sensor_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "depth_dr_state"):
        env.depth_dr_state = DepthDRState(camera, dr_cfg)
    env.depth_dr_state.reset(camera, env_ids)


def reset_from_reference(env: ManagerBasedEnv, env_ids, height_offset: float):
    """Place the reference pelvis over the current terrain origin, preserving its recorded height."""
    robot = env.scene["robot"]
    env.motion.reset(env_ids)
    state = env.motion.state
    position = env.scene.env_origins[env_ids].clone()
    position[:, 2] += state["root_pos"][env_ids, 0, 2] + height_offset
    pose = torch.cat((position, state["root_rot"][env_ids, 0]), dim=-1)
    velocity = torch.cat((state["root_vel"][env_ids, 0], state["root_ang_vel"][env_ids, 0]), dim=-1)
    robot.write_root_pose_to_sim(pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim(velocity, env_ids=env_ids)
    joints = state["dof_pos"][env_ids, 0]
    robot.write_joint_state_to_sim(joints, state["dof_vel"][env_ids, 0], env_ids=env_ids)
    robot.set_joint_position_target(joints, env_ids=env_ids)
    robot.set_joint_velocity_target(torch.zeros_like(joints), env_ids=env_ids)
