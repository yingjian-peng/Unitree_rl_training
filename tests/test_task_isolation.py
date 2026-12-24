"""Check both manufacturers without starting Isaac Sim."""

import ast
from pathlib import Path
import subprocess
import sys
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "source/humanoid_rl_locomotion"
PACKAGE = SOURCE / "humanoid_rl_locomotion"


class TaskIsolationTest(unittest.TestCase):
    def test_registration_is_lazy(self):
        # Run in a clean interpreter so prior imports cannot mask eager loading.
        subprocess.run(
            [sys.executable, "-c", """
import sys
import gymnasium as gym
from humanoid_rl_locomotion.tasks import CAMERA_TASK_IDS, TASK_IDS

assert CAMERA_TASK_IDS == {"Agibot-X2-31dof-Depth-Vision"}

assert set(TASK_IDS) == {
    "Agibot-X2-29dof-Velocity",
    "Agibot-X2-31dof-Depth-Vision",
    "Unitree-G1-29dof-Velocity",
    "Unitree-G1-29dof-Parkour-Vision",
    "Unitree-G1-29dof-Mimic-Dance-102",
    "Unitree-G1-29dof-Mimic-Gangnanm-Style",
}, TASK_IDS
assert "Unitree-G1-29dof-Parkour" not in gym.registry
spec = gym.spec("Unitree-G1-29dof-Parkour-Vision")
env_module = "humanoid_rl_locomotion.tasks.vision.unitree.robots.g1_29dof.parkour_env_cfg"
assert spec.kwargs["env_cfg_entry_point"] == f"{env_module}:RobotEnvCfg"
assert spec.kwargs["play_env_cfg_entry_point"] == f"{env_module}:RobotPlayEnvCfg"
assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":ParkourVisionPPORunnerCfg")
for key in ("env_cfg_entry_point", "play_env_cfg_entry_point", "rsl_rl_cfg_entry_point"):
    assert spec.kwargs[key].startswith("humanoid_rl_locomotion.tasks.vision.unitree."), spec.kwargs
spec = gym.spec("Agibot-X2-31dof-Depth-Vision")
x2 = "humanoid_rl_locomotion.tasks.vision.agibottech"
assert spec.entry_point == f"{x2}.amp_env:X2AmpEnv"
assert all(gym.spec(task).entry_point == "isaaclab.envs:ManagerBasedRLEnv" for task in TASK_IDS if task != spec.id)
env_module = f"{x2}.robots.x2_31dof.depth_env_cfg"
assert spec.kwargs["env_cfg_entry_point"] == f"{env_module}:RobotEnvCfg"
assert spec.kwargs["play_env_cfg_entry_point"] == f"{env_module}:RobotPlayEnvCfg"
assert spec.kwargs["rsl_rl_cfg_entry_point"] == f"{x2}.agents.rsl_rl_ppo_cfg:X2DepthPPORunnerCfg"
loaded = [name for name in sys.modules if name.startswith(
    ("humanoid_rl_locomotion.tasks.locomotion", "humanoid_rl_locomotion.tasks.mimic",
     "humanoid_rl_locomotion.tasks.vision", "humanoid_rl_locomotion.assets.robots")
)]
assert not loaded, loaded
"""],
            cwd=SOURCE,
            check=True,
        )

    def test_vision_owns_its_robot_and_environment_configs(self):
        excluded = (
            "humanoid_rl_locomotion.tasks.locomotion",
            "humanoid_rl_locomotion.assets.robots.unitree",
            "humanoid_rl_locomotion.assets.robots.agibottech",
        )
        files = list((PACKAGE / "tasks/vision").rglob("*.py"))
        files.extend((PACKAGE / "assets/robots").glob("*_vision.py"))
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [f"{node.module}.{alias.name}" for alias in node.names]
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    # Covers dynamic module paths containing the numeric 29dof package.
                    modules = [node.value]
                else:
                    continue
                for module in modules:
                    for prefix in excluded:
                        self.assertFalse(module == prefix or module.startswith(prefix + "."), f"{path}:{node.lineno}")

    def test_no_cross_vendor_imports(self):
        for vendor, other in (("unitree", "agibottech"), ("agibottech", "unitree")):
            roots = [PACKAGE / "tasks" / family / vendor for family in ("locomotion", "vision")]
            if vendor == "unitree":
                roots.append(PACKAGE / "tasks/mimic")
            files = [p for root in roots for p in root.rglob("*.py")]
            files.extend((PACKAGE / "assets/robots").glob(f"{vendor}*.py"))
            for path in files:
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        for alias in node.names:
                            module = ".".join((getattr(node, "module", None) or "", alias.name))
                            parts = module.split(".")
                            self.assertFalse(
                                other in parts or f"{other}_actuators" in parts
                                or (vendor == "agibottech" and "mimic" in parts),
                                f"{path}:{node.lineno} imports {module}",
                            )


if __name__ == "__main__":
    unittest.main()
