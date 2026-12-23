"""Parkour's least-squares AMP discriminator and the RSL-RL PPO integration."""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.networks import MLP


class AmpDiscriminator(MLP):
    """Classify ten frames of robot motion (-1) and reference motion (+1)."""

    def __init__(self, input_dim, hidden_dims):
        super().__init__(input_dim, 1, hidden_dims, activation="relu")

    @torch.no_grad()
    def style_reward(self, state):
        return (1.0 - 0.25 * (self(state).squeeze(-1) - 1.0).square()).clamp_min(0.0)

    def losses(self, policy, reference):
        states = torch.cat((policy, reference)).detach().requires_grad_(True)
        scores = self(states)
        fake, real = scores.chunk(2)
        mse = 0.5 * ((fake + 1).square().mean() + (real - 1).square().mean())
        gradient = torch.autograd.grad(scores.sum(), states, create_graph=True)[0]
        return {
            "mse": mse,
            "gradient_penalty": gradient.square().sum(dim=1).mean(),
            "weight_decay": sum(p.square().sum() for p in self.parameters()),
            "logit_weight_decay": self[-1].weight.square().sum(),
            "policy_score": fake.detach().mean(),
            "reference_score": real.detach().mean(),
        }


class AmpPPO(PPO):
    """Collect post-step AMP pairs alongside pre-step policy inputs, then update PPO and AMP."""

    def __init__(self, policy, amp, **kwargs):
        super().__init__(policy, **kwargs)
        self.discriminator = AmpDiscriminator(670, amp["hidden_dims"]).to(self.device)
        self.discriminator_optimizer = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=amp["learning_rate"],
            betas=tuple(amp["betas"]),
            weight_decay=amp["adamw_decay"],
        )
        self.reward_coef = amp["reward_coef"]
        self.penalties = {key: amp[key] for key in ("gradient_penalty", "weight_decay", "logit_weight_decay")}
        self.reward_sums = torch.zeros(2, device=self.device)

    @torch.no_grad()
    def process_env_step(self, obs, rewards, dones, extras):
        style = self.discriminator.style_reward(obs["amp_policy"]) * self.reward_coef
        self.reward_sums += torch.stack((rewards.mean(), style.mean()))
        # Replace just the AMP fields. PPO needs the original inputs used to sample the action.
        transition = self.transition.observations.copy()
        for key in ("amp_policy", "amp_reference"):
            transition[key] = obs[key]
        self.transition.observations = transition
        super().process_env_step(obs, rewards + style, dones, extras)

    def broadcast_parameters(self):
        super().broadcast_parameters()
        for param in self.discriminator.parameters():
            torch.distributed.broadcast(param.data, src=0)

    def update(self):
        storage = self.storage
        if storage.step != storage.num_transitions_per_env:
            raise RuntimeError("AMP requires a complete PPO rollout")
        # RSL-RL 3.1 clears the write cursor after PPO, leaving these buffers intact.
        policy = storage.observations["amp_policy"].flatten(0, 1)
        reference = storage.observations["amp_reference"].flatten(0, 1)
        stats = self.reward_sums / storage.step
        result = super().update()
        self.reward_sums.zero_()
        result.update(amp_task_reward=stats[0].item(), amp_style_reward=stats[1].item())
        totals = {}
        for _ in range(self.num_learning_epochs):
            indices = torch.randperm(len(policy), device=self.device)
            for ids in indices.tensor_split(self.num_mini_batches):
                losses = self.discriminator.losses(policy[ids], reference[ids])
                total = losses["mse"] + sum(weight * losses[key] for key, weight in self.penalties.items())
                self.discriminator_optimizer.zero_grad(set_to_none=True)
                total.backward()
                if self.is_multi_gpu:
                    for param in self.discriminator.parameters():
                        torch.distributed.all_reduce(param.grad)
                        param.grad.div_(self.gpu_world_size)
                self.discriminator_optimizer.step()
                for name, value in dict(losses, total=total).items():
                    totals[name] = totals.get(name, 0.0) + value.detach()
        count = self.num_learning_epochs * self.num_mini_batches
        result.update({f"amp_{key}": (value / count).item() for key, value in totals.items()})
        return result
