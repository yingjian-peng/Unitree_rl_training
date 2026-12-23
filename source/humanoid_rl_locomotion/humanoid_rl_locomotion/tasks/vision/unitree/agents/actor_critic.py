"""Parkour depth encoders and RSL-RL observation fusion."""

import torch
from rsl_rl.modules import ActorCritic
from torch import nn

from .moe import MixtureOfExperts


class DepthEncoder(nn.Sequential):
    """Treat the eight depth frames as channels in chronological order."""

    output_size = 128

    def __init__(self, legacy_pooling=False):
        super().__init__(
            nn.Conv2d(8, 4, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            # Instinct's stride 1 skips pooling. Only pre-fix checkpoints used stride 2 pooling.
            *([nn.MaxPool2d(2)] if legacy_pooling else []),
            nn.Flatten(),
            nn.Linear(576 if legacy_pooling else 2304, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.output_size),
        )


class ParkourActorCritic(ActorCritic):
    """Keep raw images in PPO storage and re-encode each minibatch with gradients."""

    def __init__(self, obs, obs_groups, num_actions, num_moe_experts=4, legacy_pooling=False, **kwargs):
        if obs_groups != {
            "policy": ["policy", "vision"],
            "critic": ["critic", "vision"],
        }:
            raise ValueError(f"Unexpected Parkour observation mapping: {obs_groups}")
        for key, shape in (
            ("policy", (768,)),
            ("critic", (792,)),
            ("vision", (8, 18, 32)),
        ):
            if obs[key].shape[1:] != shape:
                raise ValueError(
                    f"Expected {key} shape (N, {shape}), got {obs[key].shape}"
                )
        # RSL-RL infers MLP dimensions from a flat sample during construction.
        sample = obs.copy()
        sample["vision"] = obs["vision"].new_zeros(
            (len(obs["vision"]), DepthEncoder.output_size)
        )
        super().__init__(sample, obs_groups, num_actions, **kwargs)
        self.actor_encoder = DepthEncoder(legacy_pooling)
        self.critic_encoder = DepthEncoder(legacy_pooling)

        # Zero selects the single-MLP policy.
        if num_moe_experts != 0:
            if self.state_dependent_std:
                raise ValueError("Parkour MoE expects a separate action standard deviation")
            self.actor = MixtureOfExperts(self.actor, num_moe_experts)
            self.critic = MixtureOfExperts(self.critic, num_moe_experts)

    def get_actor_obs(self, obs):
        return torch.cat((obs["policy"], self.actor_encoder(obs["vision"])), dim=-1)

    def get_critic_obs(self, obs):
        return torch.cat((obs["critic"], self.critic_encoder(obs["vision"])), dim=-1)
