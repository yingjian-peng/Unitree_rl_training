"""Pinhole rays, depth filtering and per-environment frame selection."""

import math

import torch
import torch.nn.functional as F


def pinhole_rays(size, fov_deg, device):
    """Unit vectors through pixel centers in the Isaac world camera convention (+X, +Y left, +Z up)."""
    height, width = size
    x = (1 - (torch.arange(width, device=device) + 0.5) * 2 / width) * math.tan(math.radians(fov_deg[0]) / 2)
    y = (1 - (torch.arange(height, device=device) + 0.5) * 2 / height) * math.tan(math.radians(fov_deg[1]) / 2)
    up, left = torch.meshgrid(y, x, indexing="ij")
    return F.normalize(torch.stack((torch.ones_like(up), left, up), dim=-1), dim=-1).reshape(-1, 3)


def gaussian_kernel(sigma, device):
    weights = torch.softmax(-0.5 * (torch.arange(-1, 2, device=device) / sigma).square(), dim=0)
    return torch.outer(weights, weights)[None, None]


def process_depth(raw, crop, kernel, depth_limit):
    """Crop top/bottom/left/right, blur with reflected boundaries, then normalize."""
    top, bottom, left, right = crop
    image = raw[:, None, top : raw.shape[1] - bottom, left : raw.shape[2] - right]
    blurred = F.conv2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), kernel)
    return blurred[:, 0].clamp(0, depth_limit) / depth_limit


class DepthHistory:
    """A ring per environment. Replicate the first valid frame across missing history."""

    def __init__(self, count, shape, frames, stride, max_delay, device):
        self.length = (frames - 1) * stride + max_delay + 1
        self.buffer = torch.zeros(count, self.length, *shape, device=device)
        self.cursor = torch.full((count,), -1, dtype=torch.long, device=device)
        self.delay = torch.zeros_like(self.cursor)
        self.ages = torch.arange(frames - 1, -1, -1, device=device) * stride
        self.max_delay = max_delay
        self.ids = torch.arange(count, device=device)

    def reset(self, ids):
        self.buffer[ids] = 0
        self.cursor[ids] = -1
        self.delay[ids] = torch.randint(self.max_delay + 1, self.delay[ids].shape, device=self.delay.device)

    def append(self, ids, image):
        first = self.cursor[ids] < 0
        self.buffer[ids[first]] = image[first, None]
        slots = (self.cursor[ids] + 1) % self.length
        self.buffer[ids, slots] = image
        self.cursor[ids] = slots

    def read(self):
        indices = (self.cursor[:, None] - self.delay[:, None] - self.ages) % self.length
        return self.buffer[self.ids[:, None], indices]
