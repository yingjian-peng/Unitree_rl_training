"""G1 29-DoF velocity policy in MuJoCo, with no SDK or DDS connection."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

HERE = Path(__file__).resolve().parent
SCENE = HERE / "local/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
POLICY = HERE.parent / "robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=POLICY)
    parser.add_argument("--config", type=Path, help="Defaults to params/deploy.yaml next to exported/")
    parser.add_argument("--xml", type=Path, default=SCENE)
    parser.add_argument("--cmd_vx", type=float, default=0.3)
    parser.add_argument("--cmd_vy", type=float, default=0.0)
    parser.add_argument("--cmd_vyaw", type=float, default=0.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds for headless rollout")
    args = parser.parse_args()
    if not args.xml.is_file():
        parser.error("Missing G1 scene. Run ./deploy/unitree/sim2sim/build.sh --scene-only first.")
    config = args.config or args.onnx.resolve().parents[1] / "params/deploy.yaml"
    cfg = yaml.safe_load(config.read_text())
    command = np.array([args.cmd_vx, args.cmd_vy, args.cmd_vyaw])
    ranges = cfg["commands"]["base_velocity"]["ranges"]
    for key, value in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), command):
        lo, hi = ranges[key]
        if not lo <= value <= hi:
            parser.error(f"{key} must be in [{lo}, {hi}]")

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    if (model.nq, model.nv, model.nu) != (36, 35, 29) or not np.array_equal(
        model.actuator_trnid[:, 0], np.arange(1, 30)
    ):
        parser.error("Expected the G1 29-DoF scene with SDK-ordered motors")
    dt = cfg["step_dt"]
    substeps = round(dt / model.opt.timestep)
    if substeps < 1 or not np.isclose(substeps * model.opt.timestep, dt):
        parser.error("Policy period must be a multiple of the simulation timestep")
    if not np.isfinite(args.duration) or args.duration < dt:
        parser.error(f"Duration must be at least {dt} seconds")
    order = np.asarray(cfg["joint_ids_map"])
    if not np.array_equal(np.sort(order), np.arange(29)):
        parser.error("Invalid G1 joint_ids_map")
    default = np.array(cfg["default_joint_pos"])
    kp, kd = np.array(cfg["stiffness"]), np.array(cfg["damping"])
    action_cfg = cfg["actions"]["JointPositionAction"]
    if action_cfg["joint_ids"] is not None or action_cfg["clip"] is not None:
        parser.error("Expected all 29 G1 joints with unclipped joint position targets")
    terms = cfg["observations"]
    history = {k: np.zeros((v["history_length"], len(v["scale"])), dtype=np.float32) for k, v in terms.items()}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    policy = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    obs_input, = policy.get_inputs()
    output, = policy.get_outputs()
    if obs_input.shape[-1] != sum(h.size for h in history.values()) or output.shape[-1] != 29:
        parser.error("G1 policy dimensions do not match deploy.yaml")

    data = mujoco.MjData(model)
    data.qpos[7 + order] = default
    mujoco.mj_forward(model, data)
    action = np.zeros(29)
    target = np.zeros(29)
    if args.headless:
        context = nullcontext()
    else:
        from mujoco import viewer
        context = viewer.launch_passive(model, data)
    with context as window:
        start = time.monotonic()
        step = 0
        limit = round(args.duration / dt) if args.headless else None
        while (limit is None or step < limit) and (window is None or window.is_running()):
            gravity = -data.xmat[model.jnt_bodyid[0]].reshape(3, 3)[2]
            values = {
                "base_ang_vel": data.qvel[3:6],
                "projected_gravity": gravity,
                "velocity_commands": command,
                "joint_pos_rel": data.qpos[7 + order] - default,
                "joint_vel_rel": data.qvel[6 + order],
                "last_action": action,
            }
            for name, buf in history.items():
                value = values[name] * terms[name]["scale"]
                if terms[name]["clip"] is not None:
                    value = np.clip(value, *terms[name]["clip"])
                if step == 0:
                    buf[:] = value
                else:
                    buf[:-1] = buf[1:]
                    buf[-1] = value
            obs = np.concatenate([buf.ravel() for buf in history.values()])[None, :]
            action = policy.run(None, {obs_input.name: obs})[0][0]
            if not np.isfinite(action).all():
                raise RuntimeError("Non-finite G1 policy action")
            target[order] = action * action_cfg["scale"] + action_cfg["offset"]
            for _ in range(substeps):
                data.ctrl[:] = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
                mujoco.mj_step(model, data)
            step += 1
            if not np.isfinite(data.qpos).all() or data.qpos[2] < 0.35 or data.xmat[model.jnt_bodyid[0], 8] < 0.54:
                raise RuntimeError(f"G1 unstable after {data.time:.3f} s")
            if window is not None:
                window.sync()
                time.sleep(max(0.0, start + data.time - time.monotonic()))
    print(f"[G1] {step} policy steps, x={data.qpos[0]:.3f} m, y={data.qpos[1]:.3f} m, z={data.qpos[2]:.3f} m")


if __name__ == "__main__":
    main()
