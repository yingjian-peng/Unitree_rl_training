"""Deployment interface for the two fixed-batch Parkour inference graphs."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

ENCODER = "0-depth_encoder.onnx"
ACTOR = "actor.onnx"


def export_models(policy, directory):
    """Export deterministic actions without the critic, discriminator or sampling noise."""
    import onnx

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    actor = nn.Sequential(policy.actor_obs_normalizer, policy.actor)
    graphs = ((ENCODER, policy.actor_encoder, (1, 8, 18, 32), 128, 18), (ACTOR, actor, (1, 896), 29, 11))
    with TemporaryDirectory(dir=directory) as temp:
        for name, module, shape, width, opset in graphs:
            model = deepcopy(module).cpu().eval()
            example = torch.zeros(shape)
            with torch.no_grad():
                if model(example).shape != (1, width):
                    raise ValueError(f"Invalid Parkour output width for {name}")
            path = Path(temp) / name
            torch.onnx.export(
                model,
                example,
                str(path),
                input_names=["input"],
                output_names=["output"],
                opset_version=opset,
                dynamo=False,
            )
            onnx.checker.check_model(str(path))
        for name, *_ in graphs:
            (Path(temp) / name).replace(directory / name)


def export_config(env, log_dir):
    """Record the same actuator map as locomotion, plus Parkour's camera and fusion order."""
    from humanoid_rl_locomotion.utils.export_deploy_cfg import export_deploy_cfg

    camera = env.cfg.scene.camera
    command = env.cfg.commands.base_velocity
    vision = {
        "encoder": ENCODER,
        "actor": ACTOR,
        "input_name": "input",
        "output_name": "output",
        "dtype": "float32",
        "encoder_input": [1, camera.frames, 18, 32],
        "actor_input": [1, 896],
        "actor_output": [1, 29],
        "concat_order": ["policy", "depth_features"],
        "concat_sizes": [768, 128],
        "history_order": "field_major_oldest_first",
        "history_reset": "repeat_first_sample",
        "base_frame": "pelvis",
        "joint_names": list(env.scene["robot"].joint_names),
        "sdk_joint_names": list(env.cfg.scene.robot.joint_sdk_names),
        "command_order": ["lin_vel_x", "lin_vel_y", "ang_vel_z"],
        "target_tracking": {
            "distance_gain": command.distance_gain,
            "heading_gain": command.heading_gain,
            "stop_radius": command.stop_radius,
            "turn_terrain": command.turn_terrain,
            "turn_deadband": command.turn_deadband,
            "stand_probability": command.stand_probability,
            "resampling_time_range_s": list(command.resampling_time_range),
            "speed_ranges": {name: list(bounds) for name, bounds in command.speed_ranges.items()},
        },
        "depth": {
            "mount": camera.mount,
            "offset_m": list(camera.offset),
            "rotation_wxyz": list(camera.rotation),
            "axes": "x_forward_y_left_z_up",
            "measurement": "optical_axis_m",
            "size_hw": list(camera.size),
            "fov_xy_deg": list(camera.fov_deg),
            "update_period_s": camera.update_period,
            "min_distance_m": camera.min_distance,
            "crop_top_bottom_left_right": list(camera.crop),
            "blur_kernel": 3,
            "blur_padding": "reflect",
            "sigma": camera.sigma,
            "clip_and_divide_m": camera.depth_limit,
            "frames": camera.frames,
            "stride": camera.stride,
            "max_delay_frames": camera.max_delay,
            "training_delay": "uniform_integer_per_episode",
            "buffer_length": (camera.frames - 1) * camera.stride + camera.max_delay + 1,
        },
    }
    export_deploy_cfg(env, log_dir, vision=vision)
