"""Least-squares AMP on four consecutive X2 joint and angular velocity frames."""

import torch
from torch import nn
from rsl_rl.networks import EmpiricalNormalization


class X2Discriminator(nn.Module):
    def __init__(self, hidden_dims):
        super().__init__()
        self.normalizer = EmpiricalNormalization(65, until=100_000_000)
        layers = []
        width = 4 * 65
        for size in hidden_dims:
            layers.extend([nn.Linear(width, size), nn.ELU()])
            width = size
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

    def normalize(self, frames):
        return self.normalizer(frames.reshape(-1, 65)).reshape(-1, 260)

    def forward(self, normalized):
        return self.head(self.trunk(normalized)).squeeze(-1)

    @torch.no_grad()
    def style_reward(self, frames, dt, scale):
        score = self(self.normalize(frames))
        return dt * scale * (1 - 0.25 * (score - 1).square()).clamp_min(0)

    def loss(self, agent, demo, penalty_scale):
        # Penalize the gradient w.r.t. normalized expert inputs only.
        expert = self.normalize(demo).detach().requires_grad_(True)
        real = self(expert)
        fake = self(self.normalize(agent))
        grad = torch.autograd.grad(real.sum(), expert, create_graph=True)[0]
        penalty = penalty_scale * grad.square().sum(dim=-1).mean()
        loss = 0.5 * ((fake + 1).square().mean() + (real - 1).square().mean())
        return loss, penalty, fake.detach().mean(), real.detach().mean()
