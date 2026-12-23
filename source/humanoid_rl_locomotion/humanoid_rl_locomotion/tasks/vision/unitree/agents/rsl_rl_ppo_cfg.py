# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class ParkourActorCriticCfg(RslRlPpoActorCriticCfg):
    # Set to zero to reproduce the single-MLP visual baseline in the same task.
    num_moe_experts: int = 4
    legacy_pooling: bool = False  # Restored automatically for old 576-input checkpoints.


@configclass
class AmpCfg:
    enabled: bool = True
    hidden_dims: list[int] = [1024, 512]
    reward_coef: float = 0.25
    gradient_penalty: float = 5.0
    weight_decay: float = 3e-4
    logit_weight_decay: float = 0.04
    learning_rate: float = 1.0e-4
    betas: tuple[float, float] = (0.9, 0.999)
    adamw_decay: float = 0.01


@configclass
class ParkourVisionPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    class_name = "ParkourVisionRunner"
    experiment_name = "unitree_g1_29dof_parkour_vision"
    obs_groups = {"policy": ["policy", "vision"], "critic": ["critic", "vision"]}
    policy = ParkourActorCriticCfg(
        class_name="ParkourActorCritic",
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    amp: AmpCfg = AmpCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
