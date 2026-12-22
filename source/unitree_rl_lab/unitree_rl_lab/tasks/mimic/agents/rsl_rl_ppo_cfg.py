# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg



# ===================================================================================================
# 基于 PPO 的 RSL-RL 训练器配置，适用于平地场景下的 G1 本体和接触传感器任务
# ===================================================================================================
@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24                          # 每个环境每次采样的步数
    max_iterations = 30000                          # 最大训练迭代次数
    save_interval = 500                             # 模型保存间隔
    experiment_name = ""                            # 实验名称，通常与任务名称相同  
    empirical_normalization = False                 # 是否启用经验归一化，用于对观测进行标准化处理
    policy = RslRlPpoActorCriticCfg(                # PPO 策略网络和价值网络的配置，包括初始化噪声、隐藏层维度和激活函数等参数
        init_noise_std=1.0,                         # 噪声标准差，用于增加探索性
        actor_hidden_dims=[512, 256, 128],          # 策略网络隐藏层维度
        critic_hidden_dims=[512, 256, 128],         # 价值网络隐藏层维度
        activation="elu",                           # 激活函数类型
    )
    algorithm = RslRlPpoAlgorithmCfg(               # PPO 算法的配置，包括价值损失系数、裁剪参数、熵系数、学习率调度、折扣因子等超参数
        value_loss_coef=1.0,                        # 价值损失系数，用于平衡策略损失和价值损失
        use_clipped_value_loss=True,                # 是否使用裁剪的价值损失，通常与 PPO 的裁剪策略配合使用
        clip_param=0.2,                             # PPO 裁剪参数，用于限制策略更新幅度
        entropy_coef=0.005,                         # 熵系数，用于鼓励策略的探索性
        num_learning_epochs=5,                      # 每次策略更新的学习轮数
        num_mini_batches=4,                         # 每次策略更新的迷你批次数量
        learning_rate=1.0e-3,                       # 学习率
        schedule="adaptive",                        # 学习率调度策略
        gamma=0.99,                                 # 折扣因子
        lam=0.95,                                   # GAE 的衰减系数
        desired_kl=0.01,                            # 期望的 KL 散度，用于自适应学习率调节
        max_grad_norm=1.0,                          # 梯度裁剪的最大范数
    )
