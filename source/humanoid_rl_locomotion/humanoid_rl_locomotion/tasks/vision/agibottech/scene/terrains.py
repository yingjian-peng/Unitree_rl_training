"""X2 rough terrain generator with two-octave gradient noise."""

from __future__ import annotations

import numpy as np

import isaaclab.terrains as terrain
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


def _gradient_noise(cells: tuple[int, int], stride: int) -> np.ndarray:
    """Interpolate gradients at lattice corners using the quintic Perlin fade."""
    angles = np.random.uniform(0, 2 * np.pi, (cells[0] + 1, cells[1] + 1))
    dx, dy = np.cos(angles), np.sin(angles)
    values = np.zeros((cells[0] * stride, cells[1] * stride))
    offsets = np.arange(stride) / stride
    fade = offsets**3 * (10 - 15 * offsets + 6 * offsets**2)
    for i, x in enumerate(offsets):
        for j, y in enumerate(offsets):
            samples = values[i::stride, j::stride]
            for a, wx in enumerate((1 - fade[i], fade[i])):
                for b, wy in enumerate((1 - fade[j], fade[j])):
                    region = np.s_[a : a + cells[0], b : b + cells[1]]
                    samples += wx * wy * (dx[region] * (x - a) + dy[region] * (y - b))
    return 0.5 + values / np.sqrt(2)


@height_field_to_mesh
def perlin_terrain(difficulty: float, cfg: PerlinTerrainCfg) -> np.ndarray:
    """Center the complete noise field before cropping to the tile, as in X2 Rough."""
    cells = tuple(int(side * cfg.noise_frequency) for side in cfg.size)
    noise = _gradient_noise(cells, 4)
    noise += 0.25 * _gradient_noise((2 * cells[0], 2 * cells[1]), 2)
    nx, ny = (int(side / cfg.horizontal_scale) for side in cfg.size)
    scale = np.interp(difficulty, (0, 1), cfg.noise_scale)
    heights = ((noise[:nx, :ny] - noise.mean()) * scale / cfg.vertical_scale).astype(np.int16)
    if cfg.slope_range is None:
        return heights

    slope = np.interp(difficulty, (0, 1), cfg.slope_range)
    peak = int(slope * cfg.size[0] / (2 * cfg.vertical_scale))
    x = 1 - np.abs(np.arange(nx) - nx // 2) / (nx // 2)
    y = 1 - np.abs(np.arange(ny) - ny // 2) / (ny // 2)
    pyramid = peak * x[:, None] * y[None, :]
    half = int(cfg.platform_width / cfg.horizontal_scale / 2)
    plateau = pyramid[nx // 2 - half, ny // 2 - half]
    pyramid = np.minimum(pyramid, plateau)
    return np.rint(heights - pyramid if cfg.inverted else heights + pyramid).astype(np.int16)


@configclass
class PerlinTerrainCfg(HfTerrainBaseCfg):
    function = perlin_terrain
    border_width: float = 0.25
    noise_frequency: int = 20
    noise_scale: tuple[float, float] = (0.0, 0.10)
    slope_range: tuple[float, float] | None = None
    platform_width: float = 2.0
    inverted: bool = False


X2_ROUGH_TERRAINS_CFG = terrain.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=60.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain.MeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "boxes": terrain.MeshRandomGridTerrainCfg(
            proportion=0.2,
            grid_width=0.45,
            grid_height_range=(0.05, 0.2),
            platform_width=2.0,
        ),
        "random_rough": PerlinTerrainCfg(proportion=0.2),
        "hf_pyramid_slope": PerlinTerrainCfg(proportion=0.1, slope_range=(0.0, 0.4), noise_scale=(0.04, 0.04)),
        "hf_pyramid_slope_inv": PerlinTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.4),
            noise_scale=(0.04, 0.04),
            inverted=True,
        ),
    },
)
