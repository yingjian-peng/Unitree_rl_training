"""Support-plane fitting and landing target selection from ankle ray hits."""

import torch
from isaaclab.utils import configclass


@configclass
class FootholdCfg:
    # Lowest ankle collision spheres have center z=-0.068 m and radius 0.005 m.
    z_sole: float = -0.073
    ray_origin_z: float = 0.80
    ray_x_range: tuple[float, float] = (0.05, 0.65)
    left_ray_y_range: tuple[float, float] = (-1.10, -0.20)
    right_ray_y_range: tuple[float, float] = (0.20, 1.10)
    ray_resolution: float = 0.02
    ray_max_distance: float = 2.0

    # A left stance foot searches on its right (-Y), and conversely for right stance.
    stance_x_range: tuple[float, float] = (0.05, 0.45)
    left_stance_y_range: tuple[float, float] = (-1.0, -0.25)
    right_stance_y_range: tuple[float, float] = (0.25, 1.0)
    window_length_x: float = 0.24
    window_width_y: float = 0.10
    window_stride: float = 0.04
    min_points_per_window: int = 4
    slope_cos_threshold: float = 0.707
    plane_mse_threshold: float = 0.005
    d_min: float = 0.05
    standing_cmd_threshold: float = 0.05
    t_nom: float = 0.35
    stride_min: float = 0.05
    stride_max: float = 0.45
    lock_search_frames: int = 3
    distance_scale: float = 0.08
    debug_vis: bool = False


def window_starts(cfg: FootholdCfg, stance: int, device) -> torch.Tensor:
    x0, x1 = cfg.stance_x_range
    y0, y1 = (cfg.left_stance_y_range, cfg.right_stance_y_range)[stance]
    x = torch.arange(x0, x1 - cfg.window_length_x + 1e-9, cfg.window_stride, device=device)
    y = torch.arange(y0, y1 - cfg.window_width_y + 1e-9, cfg.window_stride, device=device)
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1).reshape(-1, 2)


def extract_candidates(hits, origin, yaw, standing, starts, cfg: FootholdCfg):
    """Fit planes from local first and second moments, one covariance per window."""
    finite = torch.isfinite(hits).all(-1)
    # A masked infinity would otherwise invalidate every window in the scan.
    points = torch.where(finite[..., None], hits - origin[:, None], 0.0)
    x, y, z = points.unbind(-1)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    forward, lateral = c * x + s * y, c * y - s * x
    x0, y0 = starts.unbind(-1)
    valid = finite & (x.square() + y.square() >= cfg.d_min**2)
    inside = (forward[:, None] >= x0[:, None]) & (forward[:, None] <= x0[:, None] + cfg.window_length_x)
    inside &= (lateral[:, None] >= y0[:, None]) & (lateral[:, None] <= y0[:, None] + cfg.window_width_y)
    inside &= valid[:, None]
    count = inside.sum(-1)
    moments = torch.stack((x, y, z, x * x, x * y, x * z, y * y, y * z, z * z), dim=-1)
    means = torch.bmm(inside.float(), moments) / count.clamp_min(1)[..., None]
    center = means[..., :3]
    xx, xy, xz, yy, yz, zz = means[..., 3:].unbind(-1)
    second = torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), dim=-1).unflatten(-1, (3, 3))
    covariance = second - center[..., :, None] * center[..., None, :]
    # The smallest eigenvalue is the mean squared orthogonal plane residual.
    values, axes = torch.linalg.eigh(covariance)
    ok = (count >= cfg.min_points_per_window) & (axes[..., 2, 0].abs() >= cfg.slope_cos_threshold)
    ok &= (values[..., 0] < cfg.plane_mse_threshold) & (values[..., 1] > 1e-9)
    candidates = center + origin[:, None]
    # The standing override uses the stance XY and nearest hit height.
    nearest = (x * x + y * y).masked_fill(~finite, torch.inf).argmin(1, keepdim=True)
    fallback = origin.clone()
    fallback[:, 2] += z.gather(1, nearest).squeeze(1)
    candidates[:, 0] = torch.where(standing[:, None], fallback, candidates[:, 0])
    ok &= ~standing[:, None]
    ok[:, 0] |= standing
    return candidates, ok


def select_foothold(candidates, valid, origin, yaw, velocity, cfg: FootholdCfg):
    """Choose the valid centroid nearest to the commanded stride in world XY."""
    step = velocity * cfg.t_nom
    length = step.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dx, dy = (step * (length.clamp(cfg.stride_min, cfg.stride_max) / length)).unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    nominal = origin + torch.stack((c * dx - s * dy, s * dx + c * dy, torch.zeros_like(dx)), dim=-1)
    distance = (candidates[..., :2] - nominal[:, None, :2]).square().sum(-1)
    best = distance.masked_fill(~valid, torch.inf).argmin(1)
    target = candidates.gather(1, best[:, None, None].expand(-1, 1, 3)).squeeze(1)
    return target, valid.any(dim=1), nominal
