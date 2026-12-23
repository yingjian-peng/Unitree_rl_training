"""Dense output mixing for Parkour's actor and critic."""

from copy import deepcopy

import torch
from torch import nn


class MixtureOfExperts(nn.Module):
    """Use the RSL-RL MLP as expert zero and independently initialize its peers."""

    def __init__(self, expert: nn.Sequential, num_experts: int):
        super().__init__()
        if num_experts < 2:
            raise ValueError("A mixture requires at least two experts")
        self.gate = nn.Linear(expert[0].in_features, num_experts)
        self.experts = nn.ModuleList([expert])
        for _ in range(num_experts - 1):
            peer = deepcopy(expert)
            for layer in peer:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()
            self.experts.append(peer)

    def components(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.gate(inputs).softmax(dim=-1)
        outputs = torch.stack([expert(inputs) for expert in self.experts], dim=-2)
        return weights, outputs

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weights, outputs = self.components(inputs)
        return (weights.unsqueeze(-1) * outputs).sum(dim=-2)
