from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ===================================================================================================
# 参考动作读取，将 NPZ 中的逐帧数据加载到训练设备上，供训练过程中使用
# ===================================================================================================
class MotionLoader:
    # ---------------------------------------------------------------------------------------------------
    # 初始化参考动作加载器，读取 NPZ 文件中的逐帧数据，并根据任务配置选取需要跟踪的连杆索引
    # motion_file: NPZ 文件路径，包含参考动作的逐帧数据
    # body_indexes: 需要跟踪的连杆索引列表
    # device: 数据加载到的设备，默认为 CPU
    # ---------------------------------------------------------------------------------------------------
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)
        self.fps = data["fps"]                                          # 转换脚本写入的参考动作帧率（Hz）
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)    # 关节角（rad）
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)    # 关节角速度（rad/s）
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)     # 连杆在世界坐标系下的位置（m）
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)   # 连杆在世界坐标系下的四元数姿态（wxyz）
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device) # 连杆在世界坐标系下的线速度（m/s）
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device) # 连杆在世界坐标系下的角速度（rad/s）
        self._body_indexes = body_indexes                               # 按任务配置顺序选取跟踪连杆
        self.time_step_total = self.joint_pos.shape[0]                  # 参考动作总帧数
    
    # ---------------------------------------------------------------------------------------------------
    # 获取参考动作中选定连杆在世界坐标系下的位置张量，按任务配置顺序返回
    # ---------------------------------------------------------------------------------------------------
    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    # ---------------------------------------------------------------------------------------------------
    # 获取参考动作中选定连杆在世界坐标系下的四元数姿态张量，按任务配置顺序返回
    # ---------------------------------------------------------------------------------------------------
    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    # ---------------------------------------------------------------------------------------------------
    # 获取参考动作中选定连杆在世界坐标系下的线速度张量，按任务配置顺序返回
    # ---------------------------------------------------------------------------------------------------
    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    # ---------------------------------------------------------------------------------------------------
    # 获取参考动作中选定连杆在世界坐标系下的角速度张量，按任务配置顺序返回
    # ---------------------------------------------------------------------------------------------------
    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]



# ===================================================================================================
# 动作指令管理，为每个环境维护参考帧索引、对齐后的连杆目标与跟踪统计
# ===================================================================================================
class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg
    # ---------------------------------------------------------------------------------------------------
    # 初始化动作指令管理器，负责为每个环境维护参考帧索引、对齐后的连杆目标以及跟踪统计信息
    # cfg: 动作指令配置，包含参考动作文件路径、跟踪连杆列表、锚点连杆名称等信息
    # env: 强化学习环境实例，用于获取机器人模型和环境数量
    # ---------------------------------------------------------------------------------------------------
    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # 锚点分别在机器人完整连杆列表和参考跟踪连杆列表中索引
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 每个环境当前的参考帧
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # 用每秒策略步数估算动作分段数量，供重置时按片段统计失败次数
        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)      # 平滑后的失败计数
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)   # 本步失败计数
        # 按距离的幂次衰减生成平滑权重，归一化后用于采样分布的卷积
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        # 为各环境记录跟踪误差和起始片段的采样分布
        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    # ---------------------------------------------------------------------------------------------------
    # 当前参考帧的指令与状态
    # ---------------------------------------------------------------------------------------------------
    @property
    def command(self) -> torch.Tensor:                              # TODO 评估当前指令是否适合作为策略观测
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    # NPZ 位置以单环境原点为基准，加上各环境原点偏移后得到世界位置
    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    # 从当前参考帧单独取出锚点位姿与速度，供观测和全局跟踪奖励使用
    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    # ---------------------------------------------------------------------------------------------------
    # 仿真中机器人的实际状态，跟踪连杆顺序与参考动作一致。
    # ---------------------------------------------------------------------------------------------------
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    # ---------------------------------------------------------------------------------------------------
    # 跟踪误差诊断，每项指标为每个环境的一个误差值。
    # ---------------------------------------------------------------------------------------------------
    def _update_metrics(self):
        # 锚点的位置、姿态和速度直接在世界坐标系下比较。
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        # 连杆的位姿使用对齐后的参考目标，对各连杆误差取平均。
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        # 速度误差直接使用世界坐标系下的参考和仿真速度。
        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    # ---------------------------------------------------------------------------------------------------
    # 自适应起始帧采样，失败较多的片段在后续重置时更容易被抽中
    # ---------------------------------------------------------------------------------------------------
    def _adaptive_sampling(self, env_ids: Sequence[int]):
        # 用失败环境终止时的参考帧索引统计失败片段，普通超时由框架另行标记
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # 为所有片段加上均匀的基础权重，然后对加权结果平滑并归一化
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # 右侧填充，核宽大于 1 时参考后续片段
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)  # 有放回抽取片段

        # 在抽中的片段内均匀采样，再换算成参考动作的整数帧索引
        self.time_steps[env_ids] = (
            (sampled_bins + sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
            / self.bin_count
            * (self.motion.time_step_total - 1)
        ).long()

        # 记录归一化熵、最高采样概率及最常采样片段在动作中的相对位置
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    # ---------------------------------------------------------------------------------------------------
    # 从采样的参考帧恢复仿真状态，并对重置位姿、速度和关节角施加扰动。
    # ---------------------------------------------------------------------------------------------------
    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        self._adaptive_sampling(env_ids)

        # 跟踪连杆列表首项为骨盆，其位姿和速度用于恢复机器人的根状态。
        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        # 平移扰动直接叠加到根位置，欧拉角扰动转为四元数后与参考姿态组合。
        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        # 前 3 个分量叠加到线速度，后 3 个分量叠加到角速度。
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        # 参考关节角加扰动后按软限位裁剪，关节速度沿用参考帧数值。
        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        # 只将本次重置的环境写回仿真。
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    # ---------------------------------------------------------------------------------------------------
    # 推进参考帧，并按机器人锚点的水平位置和偏航对齐连杆目标。
    # ---------------------------------------------------------------------------------------------------
    def _update_command(self):
        # 每个策略步推进一帧，到达动作末尾的环境重新采样参考帧。
        self.time_steps += 1
        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        self._resample_command(env_ids)

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        # 使用当前机器人锚点的 XY 和参考锚点的 Z，只应用两锚点之间的偏航差。
        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        # 围绕参考锚点旋转各连杆，再平移到对齐的锚点位置。
        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        # 将本步的失败计数并入指数移动平均，然后清空本步计数。
        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )
        self._current_bin_failed.zero_()

    # ---------------------------------------------------------------------------------------------------
    # 调试可视化，分别绘制机器人实际位姿和参考目标位姿。
    # ---------------------------------------------------------------------------------------------------
    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        # 锚点坐标轴显示原始全局目标，连杆坐标轴显示对齐后的目标
        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])



# ===================================================================================================
# 动作指令参数，供各任务的环境配置指定参考数据和重置范围
# ===================================================================================================
@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand                                # 指定该配置对应的动作指令类类型
    asset_name: str = MISSING                                       # 场景中的机器人资产名
    motion_file: str = MISSING                                      # 参考动作的 NPZ 路径
    anchor_body_name: str = MISSING                                 # 用作跟踪坐标锚点的连杆名
    body_names: list[str] = MISSING                                 # 有序的跟踪连杆列表，首项用于根状态重置

    pose_range: dict[str, tuple[float, float]] = {}                 # 根刚体的位姿扰动范围，前三轴对应平移，后三轴对应旋转
    velocity_range: dict[str, tuple[float, float]] = {}             # 根刚体的速度扰动范围，前三轴对应线速度，后三轴对应角速度

    joint_position_range: tuple[float, float] = (-0.52, 0.52)       # 重置关节角的扰动范围（rad）

    adaptive_kernel_size: int = 1                                   # 平滑核覆盖的片段数，1 表示保留各片段自己的权重
    adaptive_lambda: float = 0.8                                    # 相邻片段平滑权重的衰减系数
    adaptive_uniform_ratio: float = 0.1                             # 所有片段合计的采样基础权重
    adaptive_alpha: float = 0.001                                   # 新一批失败计数在移动平均中的权重

    # 锚点使用比普通跟踪连杆更大的坐标轴标记
    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
