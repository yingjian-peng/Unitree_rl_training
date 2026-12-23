"""Identify local Parkour policy layouts before constructing RSL-RL networks."""

import torch


def restore_policy_config(cfg, path):
    """Use actual tensor shapes even when the run's agent.yaml is unavailable."""
    state = torch.load(path, map_location="meta", weights_only=True)["model_state_dict"]
    layouts = []
    for head in ("actor", "critic"):
        gate = state.get(f"{head}.gate.weight")
        experts = 0 if gate is None else gate.shape[0]
        prefix = head if gate is None else f"{head}.experts.0"
        if experts == 1 or f"{prefix}.0.weight" not in state:
            raise ValueError(f"Invalid Parkour {head} head in {path}")
        encoder = f"{head}_encoder"
        if f"{encoder}.3.weight" in state and state[f"{encoder}.3.weight"].shape == (256, 2304):
            legacy = False
        elif f"{encoder}.4.weight" in state and state[f"{encoder}.4.weight"].shape == (256, 576):
            legacy = True
        else:
            raise ValueError(f"Unsupported Parkour {encoder} layout in {path}")
        layouts.append((experts, legacy))
    if layouts[0] != layouts[1]:
        raise ValueError(f"Inconsistent actor and critic layouts in {path}")
    cfg.num_moe_experts, cfg.legacy_pooling = layouts[0]
    print(f"Parkour checkpoint: experts={cfg.num_moe_experts}, legacy_pooling={cfg.legacy_pooling}")
