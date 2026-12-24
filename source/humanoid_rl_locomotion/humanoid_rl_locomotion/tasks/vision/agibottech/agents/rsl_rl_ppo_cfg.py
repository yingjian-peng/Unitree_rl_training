"""X2 control interface with a recurrent visual actor and a feed-forward critic."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class X2DepthPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "X2DepthActorCritic"
    cnn_channels: list[int] = [16, 32, 64]
    cnn_proj_dim: int = 128
    cnn_batch_size: int = 512  # Maximum valid depth frames per convolution during recurrent PPO.
    rnn_hidden_dim: int = 256


@configclass
class X2AmpCfg:
    hidden_dims: list[int] = [1024, 512]
    grad_penalty_scale: float = 40.0
    disc_trunk_weight_decay: float = 1.0e-4
    disc_linear_weight_decay: float = 1.0e-1
    disc_learning_rate: float = 1.0e-5
    disc_max_grad_norm: float = 1.0
    disc_update_interval: int = 10
    style_reward_scale: float = 2.0
    task_style_lerp: float = 0.5


@configclass
class X2PPOAmpCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "X2PPOAmp"
    amp_cfg: X2AmpCfg = X2AmpCfg()
    mirror_loss_coeff: float = 0.1


@configclass
class X2DepthPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "X2DepthRunner"
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 200
    experiment_name = "agibot_x2_31dof_depth_vision"
    obs_groups = {"policy": ["policy", "depth"], "critic": ["critic"]}
    policy = X2DepthPolicyCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = X2PPOAmpCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
