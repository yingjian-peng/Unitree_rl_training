"""X2 Ultra vision control on the shared local URDF.

Pose and implicit drive parameters adapted from play-it-by-eye 89ed4e8,
legged_lab/assets/agibot.py (Apache-2.0).
"""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

X2_URDF = Path(__file__).resolve().parents[5] / "robot_model/agibottech_x2/x2_ultra_simple_collision.urdf"


@configclass
class VisionX2ArticulationCfg(ArticulationCfg):
    joint_sdk_names: list[str] = None


def _drive(joints: list[str], armature: float, effort: float, velocity: float) -> ImplicitActuatorCfg:
    """Use 10 Hz natural frequency and damping ratio 2 for each motor class."""
    omega = 2 * math.pi * 10
    return ImplicitActuatorCfg(
        joint_names_expr=joints,
        effort_limit_sim=effort,
        velocity_limit_sim=velocity,
        stiffness=armature * omega**2,
        damping=4 * armature * omega,
        armature=armature,
    )


AGIBOT_X2_31DOF_VISION_CFG = VisionX2ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(X2_URDF),
        fix_base=False,
        activate_contact_sensors=True,
        replace_cylinders_with_capsules=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # The local URDF soles sit about 0.64 m below the pelvis in the default pose.
        pos=(0.0, 0.0, 0.65),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": -0.6,
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": _drive([".*_hip_(pitch|roll|yaw)_joint", ".*_knee_joint"], 0.025101925, 120.0, 11.936),
        "ankle_pitch": _drive([".*_ankle_pitch_joint"], 0.003609725, 36.0, 13.088),
        "ankle_roll": _drive([".*_ankle_roll_joint"], 0.003609725, 24.0, 15.077),
        "waist_yaw": _drive(["waist_yaw_joint"], 0.010177520, 120.0, 11.936),
        "waist": _drive(["waist_(pitch|roll)_joint"], 0.003609725, 48.0, 13.088),
        "head_yaw": _drive(["head_yaw_joint"], 0.00425, 2.6, 6.019),
        "head_pitch": _drive(["head_pitch_joint"], 0.00425, 0.6, 6.28),
        "shoulders": _drive([".*_shoulder_(pitch|roll)_joint"], 0.003609725, 36.0, 13.088),
        "arms": _drive([".*_(shoulder_yaw|elbow|wrist_yaw)_joint"], 0.003609725, 24.0, 15.077),
        "wrists": _drive([".*_wrist_(pitch|roll)_joint"], 0.00425, 4.8, 4.188),
    },
    # fmt: off
    joint_sdk_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "waist_pitch_joint",
        "waist_roll_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
        "head_yaw_joint",
        "head_pitch_joint",
    ],
    # fmt: on
)
