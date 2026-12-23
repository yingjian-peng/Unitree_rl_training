"""Parkour terrain grids and target sampling for training and playback."""

from isaaclab.terrains import (
    FlatPatchSamplingCfg,
    HfTerrainBaseCfg,
    TerrainGeneratorCfg,
)
from isaaclab.utils import configclass

from .terrain import COLUMNS, parkour_tile
from .terrain_generator import ParkourTerrainGenerator


@configclass
class ParkourTileCfg(HfTerrainBaseCfg):
    function = parkour_tile
    kind: str = "perlin_rough"
    wall_probability: float = 0.3


def parkour_grid(play=False):
    tiles = {}
    for kind, columns in COLUMNS.items():
        directed = kind == "square_gaps" or kind.startswith("pyramid_stairs")
        radii = [0.05, 0.1, 0.15] if kind == "mesh_boxes" else [0.05, 0.1, 0.15, 0.2]
        target = FlatPatchSamplingCfg(
            num_patches=50,
            # Isaac Lab returns the last sampled height. Put the centre last.
            patch_radius=[*radii, 0.0],
            max_height_diff=0.05,
            **({"x_range": (3.7, 3.7), "y_range": (0.0, 0.0)} if directed else {}),
        )
        tiles[kind] = ParkourTileCfg(
            kind=kind,
            proportion=0.1 if play else columns / 20,
            wall_probability=0.0 if play else 0.3,
            flat_patch_sampling={"target": target},
        )
    # Equal play weights keep all ten types present even with only ten columns.
    return TerrainGeneratorCfg(
        class_type=ParkourTerrainGenerator,
        seed=0,
        size=(8.0, 8.0),
        border_width=3.0,
        num_rows=4 if play else 10,
        num_cols=10 if play else 20,
        horizontal_scale=0.05,
        vertical_scale=0.005,
        slope_threshold=1.0,
        curriculum=True,
        use_cache=False,
        sub_terrains=tiles,
    )
