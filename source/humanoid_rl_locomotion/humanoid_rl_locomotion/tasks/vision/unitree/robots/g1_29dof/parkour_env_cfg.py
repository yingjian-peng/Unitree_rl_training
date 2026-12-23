"""G1 Parkour training and playback environments."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from humanoid_rl_locomotion.assets.robots.unitree_vision import (
    UNITREE_G1_29DOF_VISION_ACTION_SCALE,
    UNITREE_G1_29DOF_VISION_CFG,
)
from humanoid_rl_locomotion.tasks.vision.unitree import mdp
from humanoid_rl_locomotion.tasks.vision.unitree.mdp.sensors import DepthCameraCfg, FootScannerCfg, VolumePointsCfg
from humanoid_rl_locomotion.tasks.vision.unitree.mdp.terrains import ParkourTerrainImporter, parkour_grid

AMP_MANIFEST = str(Path(__file__).resolve().parent / "parkour_motion_reference/parkour_motion_without_run.yaml")
FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        class_type=ParkourTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=parkour_grid(),
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=None,
        debug_vis=False,
    )

    # robot
    robot: ArticulationCfg = UNITREE_G1_29DOF_VISION_CFG.copy().replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    camera = DepthCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        mount="torso_link",
        offset=(0.0487988662332928, 0.01, 0.4378029937970051),
        # Isaac Lab 2.3 wxyz, +X forward, pitched down about 48 degrees.
        rotation=(0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0),
        size=(36, 64),
        fov_deg=(89.51, 58.29),
        min_distance=0.1,
        crop=(18, 0, 16, 16),
        sigma=1.0,
        depth_limit=2.5,
        frames=8,
        stride=5,
        max_delay=1,
    )
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # Foot geometry in metres relative to each ankle roll link.
    foot_scanner = FootScannerCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        body_names=FOOT_LINKS,
        ray_x=(-0.02, 0.10),
        ray_height=20.0,
        contact_threshold=1.0,
    )
    leg_volume_points = VolumePointsCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        body_names=FOOT_LINKS,
        bounds=((-0.05, 0.14), (-0.03, 0.03), (-0.04, 0.0)),
        counts=(10, 5, 2),
        edge_radius=0.05,
    )

    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=None,
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    bind_foot_sensors = EventTerm(func=mdp.bind_foot_sensors, mode="startup")
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.05, 0.5),
            "make_consistent": True,
            "num_buckets": 64,
        },
    )

    # reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {k: (-0.1, 0.1) for k in ("x", "y", "yaw")},
            "velocity_range": {k: (-0.2, 0.2) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0)},
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.ParkourVelocityCommandCfg(debug_vis=False)


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=UNITREE_G1_29DOF_VISION_ACTION_SCALE, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Use the pelvis frame and field order expected by the local G1 controller."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.5, n_max=0.5))
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 8
            self.flatten_history_dim = True
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 8
            self.flatten_history_dim = True

    @configclass
    class VisionCfg(ObsGroup):
        depth_image = ObsTerm(func=mdp.depth_image)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    vision: VisionCfg = VisionCfg()

    @configclass
    class AmpPolicyCfg(ObsGroup):
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        base_lin_vel = ObsTerm(func=mdp.pelvis_linear_velocity)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)

        def __post_init__(self):
            self.history_length = 10
            self.flatten_history_dim = True
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class AmpReferenceCfg(ObsGroup):
        motion = ObsTerm(func=mdp.AmpReference, params={"manifest": AMP_MANIFEST})

    amp_policy: AmpPolicyCfg | None = AmpPolicyCfg()
    amp_reference: AmpReferenceCfg | None = AmpReferenceCfg()

    # privileged observations
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Parkour tracking, posture and actuator safety for the local G1."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    heading_error = RewTerm(func=mdp.heading_error, weight=-1.0, params={"command_name": "base_velocity"})
    dont_wait = RewTerm(func=mdp.dont_wait, weight=-0.5, params={"command_name": "base_velocity"})
    alive = RewTerm(func=mdp.is_alive, weight=3.0)
    stand_still = RewTerm(func=mdp.stand_still, weight=-0.3, params={"command_name": "base_velocity", "offset": 4.0})

    # -- feet and terrain edges
    feet_flat_ori = RewTerm(func=mdp.feet_flat_ori, weight=-0.4)
    feet_at_plane = RewTerm(func=mdp.feet_at_plane, weight=-0.1, params={"sole_offset": 0.035})
    feet_close_xy = RewTerm(func=mdp.feet_close_xy, weight=0.4, params={"threshold": 0.12, "variance": 0.05})
    volume_points_penetration = RewTerm(func=mdp.volume_points_penetration, weight=-4.0)
    feet_air_time = RewTerm(
        func=mdp.single_support_time,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.4,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
        },
    )

    # -- joint motion and actuator effort
    joint_deviation_hip = RewTerm(
        func=mdp.hip_deviation,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_(roll|yaw)_joint")},
    )
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|knee|ankle)_.*")},
    )
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.25e-7)
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)

    # -- posture and energy (the USD root is the pelvis)
    pelvis_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-3.0)
    torso_orientation_l2 = RewTerm(
        func=mdp.link_tilt, weight=-3.0, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")}
    )
    energy = RewTerm(
        func=mdp.normalized_power,
        weight=-5e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|knee|ankle)_.*")},
    )
    freeze_upper_body = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.004,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_(shoulder|elbow|wrist)_.*", "waist_.*"])},
    )

    # -- joint limits and collisions
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    dof_vel_limits = RewTerm(func=mdp.joint_vel_limits, weight=-1.0, params={"soft_ratio": 0.9})
    torque_limits = RewTerm(func=mdp.torque_excess, weight=-0.01, params={"limit_ratio": 0.8})
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*_ankle_roll_link).*"),
        },
    )


@configclass
class TerminationsCfg:
    """Timeouts and map exits truncate episodes. Falls terminate them."""

    # timeouts
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    terrain_out_bound = DoneTerm(func=mdp.terrain_out_of_bounds, time_out=True, params={"distance_buffer": 2.0})

    # falls
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    root_height = DoneTerm(func=mdp.low_root, params={"minimum_height": 0.5})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(
        func=mdp.tracking_terrain_levels,
        params={"linear_thresholds": (0.3, 0.6), "yaw_threshold": 0.0},
    )


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the G1 Parkour environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # Dense terrain contacts overflow the default 64 MiB stack at 2048 G1s.
        self.sim.physx.gpu_collision_stack_size = 2**28

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.camera.update_period = self.decimation * self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.foot_scanner.update_period = self.decimation * self.sim.dt
        self.scene.leg_volume_points.update_period = self.decimation * self.sim.dt


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Inference only needs the actor inputs and can run without the dataset.
        self.observations.amp_policy = None
        self.observations.amp_reference = None
        self.scene.num_envs = 40
        self.scene.terrain.terrain_generator = parkour_grid(play=True)
        self.scene.terrain.max_init_terrain_level = 3
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        self.episode_length_s = 10.0
