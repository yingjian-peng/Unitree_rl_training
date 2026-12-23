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
from humanoid_rl_locomotion.tasks import TASK_IDS

assert set(TASK_IDS) == {
    "Agibot-X2-29dof-Velocity",
    "Unitree-G1-29dof-Velocity",
    "Unitree-G1-29dof-Mimic-Dance-102",
    "Unitree-G1-29dof-Mimic-Gangnanm-Style",
}, TASK_IDS
loaded = [name for name in sys.modules if name.startswith(
    ("humanoid_rl_locomotion.tasks.locomotion", "humanoid_rl_locomotion.tasks.mimic",
     "humanoid_rl_locomotion.assets.robots")
)]
assert not loaded, loaded
"""],
            cwd=SOURCE,
            check=True,
        )

    def test_no_cross_vendor_imports(self):
        for vendor, other in (("unitree", "agibottech"), ("agibottech", "unitree")):
            roots = [PACKAGE / "tasks/locomotion" / vendor]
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
