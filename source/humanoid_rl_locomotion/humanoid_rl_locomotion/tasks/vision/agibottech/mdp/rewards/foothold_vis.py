"""PLAY markers persist until the next swing, independently of the reward lock."""

import torch
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


def _marker(name, color, radius):
    sphere = sim_utils.SphereCfg(radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
    return VisualizationMarkers(
        VisualizationMarkersCfg(prim_path=f"/Visuals/X2Footholds/{name}", markers={"point": sphere})
    )


class FootholdDisplay:
    def __init__(self, count, device, windows):
        self.points = torch.zeros(count, 2, windows, 3, device=device)
        self.valid = torch.zeros(count, 2, windows, device=device, dtype=torch.bool)
        self.nominal = torch.zeros(count, 2, 3, device=device)
        self.touchdown = torch.zeros_like(self.nominal)
        self.landed = torch.zeros(count, 2, device=device, dtype=torch.bool)
        self.markers = (
            _marker("Candidates", (0.1, 0.9, 0.1), 0.012),
            _marker("Target", (0.1, 0.3, 1.0), 0.035),
            _marker("Nominal", (1.0, 0.9, 0.1), 0.025),
            _marker("Touchdown", (1.0, 0.4, 0.0), 0.025),
        )

    def reset(self, ids):
        self.valid[ids] = False
        self.landed[ids] = False

    def clear_swing(self, mask):
        self.valid[mask] = False

    def freeze(self, ids, foot, nominal, points, valid):
        self.nominal[ids, foot] = nominal
        self.points[ids, foot, : points.shape[1]] = points
        self.valid[ids, foot, : points.shape[1]] = valid

    def update(self, target, soles, landed):
        self.touchdown[landed] = soles[landed]
        self.landed |= landed
        show = self.valid.any(-1)
        groups = (self.points[self.valid], target[show], self.nominal[show], self.touchdown[self.landed])
        for marker, points in zip(self.markers, groups):
            marker.set_visibility(len(points) > 0)
            if len(points):
                marker.visualize(points)
