"""Prepare isolated G1 Sim2Sim files without starting Kit or opening any DDS channel."""
from pathlib import Path
import argparse
import hashlib
import shutil

import onnx
import torch
from torch import nn
import yaml

root = Path(__file__).resolve().parent
local = root / "local"
run = root.parents[2] / "logs/rsl_rl/unitree_g1_29dof_mimic_gangnanm_style/2026-12-21_21-15-58"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=run / "model_29999.pt",
                    help="G1 Gangnam Style checkpoint with a sibling params directory")
checkpoint = parser.parse_args().checkpoint.expanduser().resolve(strict=True)
run = checkpoint.parent
cfg = root.parent / "robots/g1_29dof/config"
name = "G1_gangnam_style_V01.bvh_60hz.csv"
motion = cfg / "policy/mimic/gangnam_style/params" / name
source = root.parents[2] / "source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/mimic/robots/g1_29dof/gangnanm_style" / name
assert motion.read_bytes() == source.read_bytes()
assert (run / "params/deploy.yaml").read_bytes() == (motion.parent / "deploy.yaml").read_bytes()
dest = local / "controller/config"
policy = dest / "policy/gangnam_29999"
for p in [policy / "params", policy / "exported", local / "sim"]:
    p.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, policy / "params" / name)
shutil.copy2(run / "params/deploy.yaml", policy / "params/deploy.yaml")

# RSL-RL checkpoints include optimizer/critic state. Only the deterministic actor runs here.
agent = yaml.safe_load((run / "params/agent.yaml").read_text())
assert not agent["empirical_normalization"] and agent["policy"]["activation"] == "elu"
weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
dims = [154, *agent["policy"]["actor_hidden_dims"], 29]
layers = []
for i, j in zip(dims, dims[1:]):
    layers.extend([nn.Linear(i, j), nn.ELU()])
actor = nn.Sequential(*layers[:-1]).eval()
actor.load_state_dict({k[6:]: v for k, v in weights["model_state_dict"].items() if k.startswith("actor.")})
out = policy / "exported/policy.onnx"
torch.onnx.export(actor, torch.zeros(1, 154), str(out), opset_version=17,
                  input_names=["obs"], output_names=["actions"])
onnx.checker.check_model(str(out))
torch.manual_seed(42)
x = torch.randn(32,154)
x[0].zero_()
with torch.no_grad():
    torch.cat([x, actor(x)], dim=1).numpy().tofile(local / "test_vectors.bin")
print(checkpoint, hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "->", out)

# Use the stock walking controller as a bridge. Keep the original deployment untouched.
config = yaml.safe_load((cfg / "config.yaml").read_text())
fsm = config["FSM"]
fsm["_"].pop("Mimic_Dance_102")
fsm.pop("Mimic_Dance_102")
fsm["Velocity"]["transitions"].pop("Mimic_Dance_102")
fsm["Velocity"]["policy_dir"] = str(cfg / "policy/velocity/v0")
dance = fsm["Mimic_Gangnam_Style"]
dance["policy_dir"] = "config/policy/gangnam_29999"
dance["motion_file"] = dance["policy_dir"] + "/params/" + name
# The current C++ FSM compares time_end to elapsed time, not reference time.
dance["time_end"] = round(dance["time_end"] - dance["time_start"], 6)
(dest / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
scene = local / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
assert scene.is_file()
sim = yaml.safe_load((local / "unitree_mujoco/simulate/config.yaml").read_text())
sim.update(robot="g1", robot_scene=str(scene), domain_id=42, interface="lo", idl_type=1,
           use_joystick=0, enable_elastic_band=1, print_scene_information=0)
(local / "sim/config.yaml").write_text(yaml.safe_dump(sim, sort_keys=False))

# Reference resets for the standalone MuJoCo regression test (no DDS).
import numpy as np
with np.load(source.with_suffix(".npz")) as ref:
    assert float(ref["fps"].item()) == 50
    for frame in (5, 260):
        state = np.r_[ref["body_pos_w"][frame, 0], ref["body_quat_w"][frame, 0],
                      ref["body_lin_vel_w"][frame, 0], ref["body_ang_vel_w"][frame, 0],
                      ref["joint_pos"][frame], ref["joint_vel"][frame]]
        assert state.shape == (71,) and np.isfinite(state).all()
        np.savetxt(local / f"reset_{frame}.txt", state)
