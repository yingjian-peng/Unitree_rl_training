"""Register Gym entry points without importing any robot's simulation code."""

import json
from pathlib import Path
import warnings

import gymnasium as gym


def _register_tasks():
    root = Path(__file__).resolve().parent
    for path in sorted(root.rglob("task.json")):
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
            task_id = spec["id"]
            robot = ".".join(path.parent.relative_to(root).parts)
            group, _ = robot.split(".robots.", 1)
            env = f"{__name__}.{robot}.{spec['env_module']}"
            runner = f"{__name__}.{group}.agents.rsl_rl_ppo_cfg:{spec['runner']}"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f"Skipping invalid task definition {path}: {exc}", stacklevel=2)
            continue

        gym.register(
            id=task_id,
            entry_point=spec.get("entry_point", "isaaclab.envs:ManagerBasedRLEnv"),
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{env}:RobotEnvCfg",
                "play_env_cfg_entry_point": f"{env}:RobotPlayEnvCfg",
                "rsl_rl_cfg_entry_point": runner,
            },
        )
        yield task_id, spec.get("enable_cameras", False)


_TASK_CAMERAS = dict(_register_tasks())
TASK_IDS = tuple(_TASK_CAMERAS)
CAMERA_TASK_IDS = frozenset(task for task, enabled in _TASK_CAMERAS.items() if enabled)
