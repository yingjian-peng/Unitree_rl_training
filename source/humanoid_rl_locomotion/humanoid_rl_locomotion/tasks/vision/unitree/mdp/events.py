"""Parkour scene initialization events."""


def bind_foot_sensors(env, env_ids):
    """Connect the scene sensors after Isaac Lab has created the robot and the mesh."""
    scene = env.scene
    scene["foot_scanner"].bind(
        scene["robot"], scene["contact_forces"], scene["height_scanner"].meshes[scene.terrain.cfg.prim_path]
    )
    scene["leg_volume_points"].bind(scene["robot"], scene.terrain.edge_segments)
