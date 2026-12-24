"""Left-right reflection for the X2 Rough CNN policy, including padded GRU batches."""

import torch


class X2Symmetry:
    def __init__(self, joint_names, device):
        # Resolve pairs against the actual articulation order, including midline waist/head joints.
        opposite = [
            name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_")
            for name in joint_names
        ]
        self.indices = torch.tensor([joint_names.index(name) for name in opposite], device=device)
        self.sign = torch.tensor(
            [-1.0 if "_roll_" in name or "_yaw_" in name else 1.0 for name in joint_names], device=device
        )
        self.base_sign = torch.tensor([-1, 1, -1] * 5 + [1, -1, 1, 1, -1, 1] * 5 + [1, -1, -1] * 5, device=device)

    def joints(self, data):
        return data.index_select(-1, self.indices) * self.sign

    def proprio(self, data):
        base, joints = data.split((60, 465), dim=-1)
        mirrored = self.joints(joints.unflatten(-1, (15, 31)))
        return torch.cat((base * self.base_sign, mirrored.flatten(-2)), dim=-1)

    @torch.no_grad()
    def augment(self, obs, actions, masks, hidden):
        # Observations are padded by trajectory, actions are unpadded by environment.
        # Both use axis 1. The reference duplicates privileged inputs unchanged.
        # AMP windows are sampled separately by the discriminator.
        policy_inputs = obs.select("policy", "depth", "critic")
        batch = torch.cat((policy_inputs, policy_inputs), dim=1)
        n = masks.size(1)
        batch["policy"][:, n:] = self.proprio(obs["policy"])
        batch["depth"][:, n:] = obs["depth"].flip(-2)
        actions = torch.cat((actions, self.joints(actions)), dim=1)
        states = tuple(torch.cat((state, state), dim=1) for state in hidden)
        return batch, actions, torch.cat((masks, masks), dim=1), states
