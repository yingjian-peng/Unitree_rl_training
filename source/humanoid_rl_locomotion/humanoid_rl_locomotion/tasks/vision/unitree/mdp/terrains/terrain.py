"""G1 parkour tiles. Coordinates are in metres, relative to the centre until mesh export."""

import numpy as np
import trimesh

# Number of columns in the 20-column training grid, in terrain_types order.
COLUMNS = {
    "perlin_rough": 1,
    "perlin_rough_stand": 1,
    "square_gaps": 2,
    "pyramid_stairs": 3,
    "pyramid_stairs_high": 2,
    "pyramid_stairs_inv": 3,
    "pyramid_stairs_inv_high": 2,
    "boxes": 2,
    "mesh_boxes": 2,
    "hf_pyramid_slope_inv": 2,
}


def terrain_columns(weights, count):
    """Match Isaac Lab's curriculum generator, including its column boundary offset."""
    names = list(weights)
    cumulative = np.cumsum(
        np.asarray(list(weights.values()), dtype=float) / sum(weights.values())
    )
    indices = np.searchsorted(
        cumulative, np.arange(count) / count + 0.001, side="right"
    )
    return [names[i] for i in indices]


# Terrain algorithms adapted from project-instinct/InstinctLab b6ec4a4 (CC BY-NC 4.0).
# Local changes include isolated random streams and Isaac Lab 2.3 mesh conversion.
def _perlin(rng, cells, stride):
    """Evaluate one octave at stride samples per gradient cell."""
    angles = rng.uniform(0, 2 * np.pi, (cells + 1, cells + 1))
    gx, gy = np.cos(angles), np.sin(angles)
    i, sub = np.divmod(np.arange(cells * stride), stride)
    t = sub / stride
    fade = t**3 * (10 - 15 * t + 6 * t**2)
    field = np.zeros((len(t), len(t)))
    for a, wx in enumerate((1 - fade, fade)):
        for b, wy in enumerate((1 - fade, fade)):
            indices = np.ix_(i + a, i + b)
            dot = gx[indices] * (t - a)[:, None] + gy[indices] * (t - b)
            field += wx[:, None] * wy * dot
    return field / np.sqrt(2) + 0.5


def _noise(rng, n, scale):
    """Center the full two-octave field before cropping and truncating to 5 mm units."""
    field = _perlin(rng, n, 4) + 0.25 * _perlin(rng, 2 * n, 2)
    return ((field[:n, :n] - field.mean()) * scale / 0.005).astype(np.int16)


def _height_field(kind, difficulty, rng):
    # Isaac Lab pads one extra sample on both sides in addition to the configured border.
    border = (
        21 if kind.startswith("pyramid_stairs") or kind == "hf_pyramid_slope_inv" else 1
    )
    n = 161 - 2 * border
    grid = np.zeros((n, n), dtype=np.int16)
    if kind == "hf_pyramid_slope_inv":
        center = n // 2
        ramp = 1 - abs(np.arange(n) - center) / center
        depth = int(0.7 * difficulty * (n * 0.05) / 2 / 0.005)
        slope = -depth * ramp[:, None] * ramp
        # The 1.5 m platform clips at the height of its corner.
        grid[:] = np.rint(np.maximum(slope, slope[center - 15, center - 15]))
    elif kind.startswith("perlin_rough"):
        grid[:] = _noise(rng, n, 0.1 * difficulty)
    elif kind.startswith("pyramid_stairs"):
        high = kind.endswith("_high")
        tread, platform, maximum = (30, 80, 0.45) if high else (6, 50, 0.23)
        rise = round((0.05 + (maximum - 0.05) * difficulty) / 0.005)
        inset = 0
        while n - 2 * inset > platform:
            inset += tread
            grid[inset:-inset, inset:-inset] += -rise if "_inv" in kind else rise
        grid += _noise(rng, n, 0.05)
    elif kind == "boxes":
        height = round((0.05 + 0.4 * difficulty) / 0.005)
        for _ in range(20):
            w, h = rng.choice(np.arange(16, 30, 4), size=2)
            x, y = rng.choice(np.arange(1, n, 4), size=2)
            if x + w > n:
                x = n - w - 1
            if y + h > n:
                y = n - h - 1
            grid[x : x + w, y : y + h] = height
        pad = (n - 30) // 2
        grid[pad : pad + 30, pad : pad + 30] = 0
        grid += _noise(rng, n, 0.05)
    else:
        raise ValueError(f"Unsupported height field: {kind}")
    return np.pad(grid, border) * 0.005


def _mesh_boxes(rng, difficulty):
    """Sample oriented boxes continuously, skipping draws over the spawn platform."""
    for _ in range(int(0.3 * 8 * 8 / (0.4 * 0.4))):
        w, h = 0.4 + rng.uniform(-0.1, 0.1, 2)
        height = 0.1 + difficulty * (0.4 - 0.1) + rng.uniform(-0.05, 0.05)
        x, y = rng.uniform([w / 2, h / 2], [8 - w / 2, 8 - h / 2])
        if abs(x - 4) < 0.75 + w / 2 and abs(y - 4) < 0.75 + h / 2:
            continue
        rotation = trimesh.transformations.rotation_matrix(
            rng.uniform(0, 2 * np.pi), (0, 0, 1)
        )
        rotation[:3, 3] = (x, y, height / 2)
        yield trimesh.creation.box(extents=(w, h, height), transform=rotation)


def _box(center, size):
    return trimesh.creation.box(extents=size).apply_translation(center)


def tile_geometry(kind, difficulty, seed, wall_probability, resolution=0.05):
    """Return the 8 m height grid and additional collision meshes in tile coordinates."""
    if resolution != 0.05:
        raise ValueError("Parkour height fields require 5 cm horizontal samples")
    sequence = np.random.SeedSequence(
        [seed, list(COLUMNS).index(kind), int(difficulty * 2**32)]
    )
    rng = np.random.RandomState(sequence.generate_state(1)[0])
    z = np.zeros((161, 161))
    meshes = []
    if kind == "square_gaps":
        width = round((0.1 + 0.6 * difficulty) / resolution) * resolution
        # Explicit vertical faces keep the opening exact even for a two-cell gap.
        depth = rng.uniform(0.4, 0.6)
        z.fill(-depth)
        meshes.append(_box((4, 4, -depth / 2), (2.5, 2.5, depth)))
        outer = 1.25 + width
        rim = 4 - outer
        for pos in (rim / 2, 8 - rim / 2):
            meshes.append(_box((pos, 4, -depth / 2), (rim, 8, depth)))
            meshes.append(_box((4, pos, -depth / 2), (2 * outer, rim, depth)))
    elif kind == "mesh_boxes":
        meshes.extend(_mesh_boxes(rng, difficulty))
    else:
        z = _height_field(kind, difficulty, rng)
    for center, size in (
        ((-0.025, 4, 2.5), (0.05, 8, 5)),
        ((8.025, 4, 2.5), (0.05, 8, 5)),
        ((4, -0.025, 2.5), (8, 0.05, 5)),
        ((4, 8.025, 2.5), (8, 0.05, 5)),
    ):
        if rng.random() < wall_probability:
            meshes.append(_box(center, size))
    return z, meshes


def spawn_height(kind, grid, vertical_scale):
    """Keep the local G1 above its reset footprint without sampling distant obstacles."""
    if kind == "square_gaps":
        return 0.0  # The height field represents the bottom, the central mesh is at zero.
    # On 1.5 m platforms the reference 2 m window includes boxes or rising slopes.
    # The 1 m window covers both shoes and the ±0.1 m base jitter on the 5 cm grid.
    radius = 10 if kind in ("boxes", "hf_pyramid_slope_inv") else 20
    center = grid.shape[0] // 2
    window = slice(center - radius, center + radius)
    return grid[window, window].max() * vertical_scale


def parkour_tile(difficulty, cfg):
    from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh

    if cfg.size != (8.0, 8.0):
        raise ValueError("Parkour landing zones require 8 m square tiles")
    z, meshes = tile_geometry(
        cfg.kind, difficulty, cfg.seed, cfg.wall_probability, cfg.horizontal_scale
    )
    grid = np.rint(z / cfg.vertical_scale).astype(np.int16)
    vertices, faces = convert_height_field_to_mesh(
        grid, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold
    )
    meshes.append(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))
    spawn_z = spawn_height(cfg.kind, grid, cfg.vertical_scale)
    return meshes, np.array([4.0, 4.0, spawn_z])
