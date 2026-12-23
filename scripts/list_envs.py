"""List locally registered tasks without starting Isaac Sim."""

from pathlib import Path
import sys

import gymnasium as gym
from prettytable import PrettyTable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/humanoid_rl_locomotion"))
from humanoid_rl_locomotion.tasks import TASK_IDS  # noqa: E402


def main():
    """Print all environments registered in `humanoid_rl_locomotion` extension."""
    # print all the available environments
    table = PrettyTable(["S. No.", "Task Name", "Entry Point", "Config"])
    table.title = "Available Environments in Humanoid RL Locomotion"
    # set alignment of table columns
    table.align["Task Name"] = "l"
    table.align["Entry Point"] = "l"
    table.align["Config"] = "l"

    for index, task_id in enumerate(TASK_IDS, start=1):
        spec = gym.spec(task_id)
        table.add_row([index, spec.id, spec.entry_point, spec.kwargs["env_cfg_entry_point"]])

    print(table)


if __name__ == "__main__":
    main()
