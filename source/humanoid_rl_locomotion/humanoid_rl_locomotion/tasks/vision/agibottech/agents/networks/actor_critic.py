"""X2 depth policy with a recurrent actor and a privileged feed-forward critic."""

import torch
from torch import nn
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import Memory
from rsl_rl.utils import unpad_trajectories


class X2DepthActorCritic(ActorCritic):
    is_recurrent = True

    def __init__(
        self, obs, obs_groups, num_actions, cnn_channels, cnn_proj_dim, rnn_hidden_dim, cnn_batch_size=512, **kwargs
    ):
        if obs_groups["policy"] != ["policy", "depth"] or obs_groups["critic"] != ["critic"]:
            raise ValueError("X2 requires policy + depth for the actor and critic alone for the value function.")
        if (obs["policy"].shape[1:], obs["depth"].shape[1:], obs["critic"].shape[1:], num_actions) != (
            (525,),
            (1, 40, 64, 1),
            (817,),
            31,
        ):
            raise ValueError("Unexpected X2 observation or action dimensions.")
        if kwargs["actor_obs_normalization"] or kwargs["critic_obs_normalization"]:
            raise ValueError("X2 uses raw proprioception and preprocessed depth without running normalization.")

        # The local ActorCritic infers its MLP input sizes from example tensors.
        # Its Gaussian head consumes the GRU output, never the flattened camera.
        self.num_envs = obs["policy"].size(0)
        head_inputs = {"latent": obs["policy"].new_empty(self.num_envs, rnn_hidden_dim), "critic": obs["critic"]}
        super().__init__(head_inputs, {"policy": ["latent"], "critic": ["critic"]}, num_actions, **kwargs)
        self.obs_groups = obs_groups

        if cnn_batch_size < 1:
            raise ValueError("cnn_batch_size must be positive.")
        self.cnn_batch_size = cnn_batch_size
        layers = []
        channels = 1
        for out_channels in cnn_channels:
            layers.extend([nn.Conv2d(channels, out_channels, kernel_size=3, stride=2), nn.ELU()])
            channels = out_channels
        self.cnn = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            flat_dim = self.cnn(torch.zeros(1, 1, 40, 64)).size(1)
        self.cnn_proj = nn.Sequential(nn.Linear(flat_dim, cnn_proj_dim), nn.LayerNorm(cnn_proj_dim), nn.ELU())
        self.memory = Memory(obs["policy"].size(-1) + cnn_proj_dim, rnn_hidden_dim, type="gru")

    def _encode_depth(self, depth, masks):
        frames = depth.reshape(-1, 1, 40, 64)
        if masks is None:
            return self.cnn_proj(self.cnn(frames))

        # RSL-RL pads trajectories after a reset. Only encode real frames, then
        # restore their time/trajectory positions for the GRU. Each convolution
        # sees a bounded batch even when many episodes end in the same rollout.
        valid = masks.flatten().nonzero(as_tuple=True)[0]
        frames = frames.index_select(0, valid)
        features = torch.cat([self.cnn_proj(self.cnn(chunk)) for chunk in frames.split(self.cnn_batch_size)])
        padded = features.new_zeros(masks.numel(), features.size(-1))
        return padded.index_copy_(0, valid, features).view(*masks.shape, -1)

    def get_actor_obs(self, obs, masks=None, hidden_state=None):
        proprio = obs["policy"]
        visual = self._encode_depth(obs["depth"], masks)
        latent = self.memory(torch.cat((proprio, visual), dim=-1), masks, hidden_state)
        return latent.squeeze(0) if masks is None else latent

    def act(self, obs, masks=None, hidden_state=None):
        self._update_distribution(self.get_actor_obs(obs, masks, hidden_state))
        return self.distribution.sample()

    def evaluate(self, obs, masks=None, hidden_state=None):
        critic = obs["critic"]
        if masks is not None:
            critic = unpad_trajectories(critic, masks)
        return self.critic(critic)

    def get_hidden_states(self):
        state = self.memory.hidden_state
        if state is None:
            state = self.memory.rnn.weight_ih_l0.new_zeros(1, self.num_envs, self.memory.rnn.hidden_size)
        # RSL-RL 3.x stores a pair of states even when only the actor is recurrent.
        return state, state.new_zeros(1, state.size(1), 1)

    def reset(self, dones=None):
        self.memory.reset(None if dones is None else dones.flatten())
