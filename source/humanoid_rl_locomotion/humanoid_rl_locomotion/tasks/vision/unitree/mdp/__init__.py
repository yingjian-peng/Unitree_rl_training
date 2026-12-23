"""Isaac Lab manager terms and local Parkour implementations."""

from isaaclab.envs.mdp import *  # noqa: F401, F403
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import feet_slide, terrain_out_of_bounds  # noqa: F401

from .commands import ParkourVelocityCommandCfg as ParkourVelocityCommandCfg
from .curriculums import tracking_terrain_levels as tracking_terrain_levels
from .events import bind_foot_sensors as bind_foot_sensors
from .observations import AmpReference, depth_image, pelvis_linear_velocity  # noqa: F401
from .rewards import (  # noqa: F401
    dont_wait,
    feet_at_plane,
    feet_close_xy,
    feet_flat_ori,
    heading_error,
    hip_deviation,
    link_tilt,
    normalized_power,
    single_support_time,
    stand_still,
    torque_excess,
    volume_points_penetration,
)
from .terminations import low_root as low_root
