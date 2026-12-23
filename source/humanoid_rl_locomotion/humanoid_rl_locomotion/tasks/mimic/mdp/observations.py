from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from humanoid_rl_locomotion.tasks.mimic.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv



# ---------------------------------------------------------------------------------------------------
# 机器人锚点在世界坐标系下的方向观测，返回旋转矩阵的前两列展开后的 6 维表示。
# ---------------------------------------------------------------------------------------------------
def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)



# ---------------------------------------------------------------------------------------------------
# 机器人锚点在世界坐标系下的线速度观测，返回前 3 维线速度。
# ---------------------------------------------------------------------------------------------------
def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)



# ---------------------------------------------------------------------------------------------------
# 机器人锚点在世界坐标系下的角速度观测，返回前 3 维角速度。
# ---------------------------------------------------------------------------------------------------
def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)



# ---------------------------------------------------------------------------------------------------
# 机器人连杆在当前锚点坐标系下的位置观测，返回各连杆的 3 维相对位置。
# ---------------------------------------------------------------------------------------------------
def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)  # 按连杆顺序展开 XYZ 坐标



# ---------------------------------------------------------------------------------------------------
# 机器人连杆在当前锚点坐标系下的方向观测，返回旋转矩阵的前两列展开后的 6 维表示。
# ---------------------------------------------------------------------------------------------------
def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)  # 每个跟踪连杆占 6 维



# ---------------------------------------------------------------------------------------------------
# 参考锚点在机器人当前锚点坐标系下的位置观测，返回 3 维相对位置。
# ---------------------------------------------------------------------------------------------------
def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)



# ---------------------------------------------------------------------------------------------------
# 参考锚点在机器人当前锚点坐标系下的方向观测，返回旋转矩阵的前两列展开后的 6 维表示。
# ---------------------------------------------------------------------------------------------------
def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)



