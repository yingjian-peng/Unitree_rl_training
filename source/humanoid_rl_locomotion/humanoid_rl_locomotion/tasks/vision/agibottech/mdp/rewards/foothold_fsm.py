"""Per-foot search, frozen swing target and one-shot touchdown scoring."""

import torch

from .foothold import FootholdCfg, extract_candidates, select_foothold, window_starts


class FootholdState:
    def __init__(self, num_envs: int, device, cfg: FootholdCfg):
        self.cfg = cfg
        self.starts = [window_starts(cfg, side, device) for side in range(2)]
        self.target = torch.zeros(num_envs, 2, 3, device=device)
        self.locked = torch.zeros(num_envs, 2, device=device, dtype=torch.bool)
        self.remaining = torch.zeros(num_envs, 2, device=device, dtype=torch.long)
        self.display = None
        if cfg.debug_vis:
            from .foothold_vis import FootholdDisplay

            self.display = FootholdDisplay(num_envs, device, max(len(w) for w in self.starts))

    def reset(self, ids):
        self.target[ids] = 0
        self.locked[ids] = False
        self.remaining[ids] = 0
        if self.display is not None:
            self.display.reset(ids)

    def step(self, soles, yaw, velocity, first_air, first_contact, contact, air, scanners):
        cfg = self.cfg
        self.locked[first_air] = False
        self.remaining[first_air] = cfg.lock_search_frames
        self.remaining[contact] = 0
        searching = (self.remaining > 0) & air & ~contact
        self.remaining[searching] -= 1
        if self.display is not None:
            self.display.clear_swing(first_air)

        for swing in range(2):
            stance = 1 - swing
            ids = (searching[:, swing] & contact[:, stance]).nonzero(as_tuple=True)[0]
            if not ids.numel():
                continue
            hits = scanners[stance].data.ray_hits_w
            # Bound the window membership tensor when many environments lift off together.
            for batch in ids.split(128):
                origin = soles[batch, stance]
                cmd = velocity[batch]
                standing = cmd.norm(dim=-1) < cfg.standing_cmd_threshold
                candidates, valid = extract_candidates(
                    hits[batch], origin, yaw[batch], standing, self.starts[stance], cfg
                )
                target, found, nominal = select_foothold(candidates, valid, origin, yaw[batch], cmd, cfg)
                selected = batch[found]
                self.target[selected, swing] = target[found]
                self.locked[selected, swing] = True
                self.remaining[selected, swing] = 0
                if self.display is not None:
                    self.display.freeze(selected, swing, nominal[found], candidates[found], valid[found])

        # A missed touchdown edge cancels the target without paying a delayed reward.
        landed = self.locked & contact
        scored = landed & first_contact
        distance = (soles[..., :2] - self.target[..., :2]).norm(dim=-1)
        reward = torch.where(scored, torch.exp(-distance / cfg.distance_scale), 0.0)
        self.locked[landed] = False
        if self.display is not None:
            self.display.update(self.target, soles, landed)
        return reward.sum(dim=1)
