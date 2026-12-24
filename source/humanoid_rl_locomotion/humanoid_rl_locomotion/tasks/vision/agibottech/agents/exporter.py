"""Single-step X2 visual policy with explicit GRU state for ONNX deployment."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn


class X2OnnxPolicy(nn.Module):
    """Keep the deployment graph independent of rollout memory and training-only modules."""

    def __init__(self, policy):
        super().__init__()
        self.cnn = deepcopy(policy.cnn)
        self.projection = deepcopy(policy.cnn_proj)
        self.gru = deepcopy(policy.memory.rnn)
        self.actor = deepcopy(policy.actor)

    def forward(self, obs, depth, h_in):
        visual = self.projection(self.cnn(depth))
        features = torch.cat((obs, visual), dim=-1)
        latent, h_out = self.gru(features.unsqueeze(0), h_in)
        return self.actor(latent.squeeze(0)), h_out


def export_policy(policy, directory):
    """Export batch-one float32 inference without changing the live policy or its device."""
    import onnx

    path = Path(directory) / "policy.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    model = X2OnnxPolicy(policy).cpu().eval()
    inputs = (
        torch.zeros(1, 525),
        torch.zeros(1, 1, 40, 64),
        torch.zeros(model.gru.num_layers, 1, model.gru.hidden_size),
    )
    with TemporaryDirectory(dir=path.parent) as temp, torch.inference_mode():
        candidate = Path(temp) / path.name
        torch.onnx.export(
            model,
            inputs,
            str(candidate),
            opset_version=18,
            input_names=["obs", "depth", "h_in"],
            output_names=["actions", "h_out"],
            dynamo=False,
        )
        onnx.checker.check_model(str(candidate))
        candidate.replace(path)
    return path


def export_config(policy, env, log_dir):
    """Extend the native joint, PD and history configuration with the X2 camera and GRU contract."""
    from humanoid_rl_locomotion.utils.export_deploy_cfg import export_deploy_cfg

    camera = env.cfg.scene.rgbd_head_front
    gru = policy.memory.rnn
    state_shape = [gru.num_layers, 1, gru.hidden_size]
    vision = {
        "model": "policy.onnx",
        "dtype": "float32",
        "inputs": {"obs": [1, 525], "depth": [1, 1, camera.height, camera.width], "h_in": state_shape},
        "outputs": {"actions": [1, env.action_manager.total_action_dim], "h_out": state_shape.copy()},
        "history_order": "field_major_oldest_first",
        "history_reset": "repeat_first_sample",
        "hidden_reset": "zeros",
        "joint_names": list(env.scene["robot"].joint_names),
        "sdk_joint_names": list(env.cfg.scene.robot.joint_sdk_names),
        "command_order": ["lin_vel_x", "lin_vel_y", "ang_vel_z"],
        "depth": {
            "prim_path": camera.prim_path,
            "rotation_wxyz": list(camera.offset.rot),
            "convention": camera.offset.convention,
            "measurement": "optical_axis_m",
            "update_period_s": camera.update_period,
            "clipping_range_m": list(camera.spawn.clipping_range),
            "focal_length": camera.spawn.focal_length,
            "horizontal_aperture": camera.spawn.horizontal_aperture,
            "nonfinite_value_m": 0.0,
            "clip_and_divide_m": camera.spawn.clipping_range[1],
            "offset": -0.5,
        },
    }
    export_deploy_cfg(env, log_dir, vision=vision, runtime_offset_terms=("joint_pos",))
