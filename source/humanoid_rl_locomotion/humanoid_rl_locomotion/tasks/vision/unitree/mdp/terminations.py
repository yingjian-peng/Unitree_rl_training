"""Height termination for terrain tiles with different spawn elevations."""


def low_root(env, minimum_height):
    # Descending stairs end at world zero. Depressed tiles start below it.
    floor = env.scene.env_origins[:, 2].clamp_max(0.0)
    return env.scene["robot"].data.root_pos_w[:, 2] - floor < minimum_height
