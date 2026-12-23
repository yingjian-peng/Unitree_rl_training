# Copyright (c) 2026 AgiBot Inc.
# SPDX-License-Identifier: Apache-2.0
# Adapted from AgibotTech/mc-rl for local MuJoCo simulation.

"""X2 MuJoCo scene and default velocity policy."""

from pathlib import Path

from policy_defs import POLICY_DT

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[2] / "robot_model/agibottech_x2"
ONNX_PATH = str(HERE.parent / "robots/x2_29dof/config/policy/velocity/v0/exported/policy.onnx")
SCENE_XML = str(MODEL_DIR / "scene.xml")

MUJOCO_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
    "head_yaw_joint", "head_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
]

GRAVITY_PITCH_LIMIT = 0.72  # sim-specific: sin(0.8rad~46deg), aligns training bad_orientation limit_angle=0.8 (deploy uses 1.0)
SIM_DT = 0.001
DECIMATION = int(POLICY_DT / SIM_DT)
