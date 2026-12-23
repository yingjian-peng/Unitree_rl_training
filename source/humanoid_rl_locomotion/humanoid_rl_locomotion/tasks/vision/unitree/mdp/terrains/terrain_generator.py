"""Build the collision mesh and pass world-space virtual edges to the terrain importer."""

import numpy as np

from isaaclab.terrains import TerrainGenerator, TerrainImporter

from .edges import merge_edges, sharp_edges


class ParkourTerrainGenerator(TerrainGenerator):
    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        # Isaac Lab centers only the concatenated mesh. Apply the same translation
        # to the per-tile edge coordinates, without modifying collision triangles.
        rng = np.random.default_rng(cfg.seed)
        edges = np.concatenate([merge_edges(sharp_edges(tile), rng) for tile in self.terrain_meshes])
        edges[:, :, :2] -= np.array([cfg.num_rows, cfg.num_cols]) * cfg.size * 0.5
        self.terrain_mesh.metadata["parkour_edges"] = edges


class ParkourTerrainImporter(TerrainImporter):
    def import_mesh(self, name, mesh):
        self.edge_segments = mesh.metadata["parkour_edges"]
        super().import_mesh(name, mesh)
