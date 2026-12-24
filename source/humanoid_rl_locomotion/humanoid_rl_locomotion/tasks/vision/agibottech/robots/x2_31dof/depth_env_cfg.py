"""X2 Ultra depth task. Rough terrain locomotion with 31 motor drives."""

from pathlib import Path

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm, SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, TiledCameraCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from humanoid_rl_locomotion.assets.robots.agibottech_vision import (
    AGIBOT_X2_31DOF_VISION_CFG,
)
from ...mdp.commands import X2VelocityCommandCfg
from ...mdp.curriculums import terrain_levels_after_episode
from ...mdp.events import reset_depth_domain_randomization, reset_from_reference
from ...mdp.motion import KEY_BODY_NAMES
from ...mdp.observations.amp import DiscriminatorHistory, discriminator_demo
from ...mdp.observations.depth import DepthDRCfg, depth_image_5d
from ...mdp.observations.proprioception import key_body_pos_b, root_local_rot_tan_norm
from ...mdp.rewards.foothold import FootholdCfg
from ...mdp.rewards.terms import FootholdPlacementReward, waist_sway_hinge_l2
from ...mdp.terminations import root_height_below_minimum_adaptive
from ...scene.foothold_scanner import foothold_scanner
from ...scene.terrains import X2_ROUGH_TERRAINS_CFG


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        collision_group=-1,
        terrain_generator=X2_ROUGH_TERRAINS_CFG,
        max_init_terrain_level=5,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot: ArticulationCfg = AGIBOT_X2_31DOF_VISION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=1.0,
    )
    # The URDF mount points forward and down, but its +X points left. Roll 180 degrees
    # about the optical axis for ROS image right (+X) and down (+Y), using local WXYZ.
    rgbd_head_front = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/head_pitch_link/rgbd_head_front/depth_cam",
        update_period=0.02,
        height=40,
        width=64,
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        offset=TiledCameraCfg.OffsetCfg(rot=(0.0, 0.0, 0.0, 1.0), convention="ros"),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=48.0,
            focus_distance=400.0,
            clipping_range=(0.2, 6.0),
            lock_camera=True,
        ),
    )
    left_foothold_scanner: RayCasterCfg | None = None
    right_foothold_scanner: RayCasterCfg | None = None
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        mesh_prim_paths=["/World/ground"],
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
    )
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_robot = EventTerm(func=reset_from_reference, mode="reset", params={"height_offset": 0.1})

    reset_depth_dr = EventTerm(
        func=reset_depth_domain_randomization,
        mode="reset",
        params={"sensor_cfg": SceneEntityCfg("rgbd_head_front"), "dr_cfg": DepthDRCfg()},
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class CommandsCfg:
    base_velocity = X2VelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),
        rel_standing_envs=0.05,
        heading_command=False,
        rel_heading_envs=0.0,
        ranges=X2VelocityCommandCfg.Ranges(lin_vel_x=(0.0, 1.2), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0)),
    )


@configclass
class ActionsCfg:
    # Keep the pitch channel in the action vector. Its PD target stays at the nominal camera pitch.
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale={"(?!head_pitch_joint$).*": 0.25, "head_pitch_joint": 0.0},
        use_default_offset=True,
    )


def _history(func, noise_limit=None, **params):
    """Keep five oldest-to-newest frames together for each field."""
    noise = None if noise_limit is None else UniformNoiseCfg(n_min=-noise_limit, n_max=noise_limit)
    return ObsTerm(func=func, params=params, noise=noise, history_length=5, flatten_history_dim=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = _history(mdp.base_ang_vel, 0.2)
        root_local_rot_tan_norm = _history(root_local_rot_tan_norm, 0.05)
        velocity_commands = _history(mdp.generated_commands, command_name="base_velocity")
        joint_pos = _history(mdp.joint_pos, 0.01)
        joint_vel = _history(mdp.joint_vel, 1.5)
        actions = _history(mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = _history(mdp.base_lin_vel)
        base_ang_vel = _history(mdp.base_ang_vel)
        root_local_rot_tan_norm = _history(root_local_rot_tan_norm)
        velocity_commands = _history(mdp.generated_commands, command_name="base_velocity")
        joint_pos = _history(mdp.joint_pos)
        joint_vel = _history(mdp.joint_vel)
        actions = _history(mdp.last_action)
        key_body_pos_b = _history(
            key_body_pos_b, asset_cfg=SceneEntityCfg("robot", body_names=list(KEY_BODY_NAMES), preserve_order=True)
        )
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            history_length=1,
            flatten_history_dim=True,
        )

        def __post_init__(self):
            self.enable_corruption = False

    @configclass
    class DepthCfg(ObsGroup):
        depth = ObsTerm(func=depth_image_5d, params={"sensor_cfg": SceneEntityCfg("rgbd_head_front")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class DiscriminatorCfg(ObsGroup):
        frame = ObsTerm(func=DiscriminatorHistory)

        def __post_init__(self):
            self.enable_corruption = False

    @configclass
    class DemoCfg(ObsGroup):
        window = ObsTerm(func=discriminator_demo)

        def __post_init__(self):
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    depth: DepthCfg = DepthCfg()
    disc: DiscriminatorCfg = DiscriminatorCfg()
    disc_demo: DemoCfg = DemoCfg()


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # -- penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.25e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.05,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*_joint",
                ],
            ),
        },
    )
    joint_deviation_waist = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.1,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*_joint"),
        },
    )
    waist_sway_hinge = RewTerm(
        func=waist_sway_hinge_l2,
        weight=-2.0,
        params={
            "threshold": 0.04,
            "asset_cfg": SceneEntityCfg("robot", joint_names=["waist_roll_joint", "waist_yaw_joint"]),
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=1.2,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    undesired_arm_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_elbow_link", ".*_wrist_.*"]),
            "threshold": 1.0,
        },
    )

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    foothold = RewTerm(
        func=FootholdPlacementReward,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "left_ray_cfg": SceneEntityCfg("left_foothold_scanner"),
            "right_ray_cfg": SceneEntityCfg("right_foothold_scanner"),
            "foothold_cfg": FootholdCfg(),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["torso_link", "pelvis"]),
            "threshold": 1.0,
        },
    )
    base_height = DoneTerm(
        func=root_height_below_minimum_adaptive,
        params={"minimum_height": 0.2, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=terrain_levels_after_episode)


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    motion_dir: str = str(Path(__file__).resolve().parent / "motion_reference")
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=512, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    events: EventCfg = EventCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.num_rerenders_on_reset = 1
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        foothold = self.rewards.foothold.params["foothold_cfg"]
        self.scene.left_foothold_scanner = foothold_scanner("left", foothold)
        self.scene.right_foothold_scanner = foothold_scanner("right", foothold)


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.max_init_terrain_level = 0
        generator = self.scene.terrain.terrain_generator
        generator.num_rows = generator.num_cols = 5
        generator.curriculum = False
        ranges = self.commands.base_velocity.ranges
        ranges.lin_vel_x = (0.5, 1.0)
        ranges.lin_vel_y = (0.0, 0.0)
        ranges.ang_vel_z = (-0.8, 0.8)
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.reset_depth_dr.params["dr_cfg"].enabled = False
        self.rewards.foothold.params["foothold_cfg"].debug_vis = True
        self.scene.left_foothold_scanner.debug_vis = True
        self.scene.right_foothold_scanner.debug_vis = True
