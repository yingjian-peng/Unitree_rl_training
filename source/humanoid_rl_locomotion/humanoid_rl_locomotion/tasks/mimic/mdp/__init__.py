"""This sub-module contains the functions that are specific to the locomotion environments."""

# 环境配置通过 mdp 命名空间访问 Isaac Lab 的通用任务项。
from isaaclab.envs.mdp import *  # noqa: F401, F403

from humanoid_rl_locomotion.tasks.mimic.mdp import *  # noqa: F401, F403

# 导出动作模仿任务的专用指令、随机化、观测、奖励和终止函数。
from .commands import *                         # noqa: F401, F403
from .events import *                           # noqa: F401, F403
from .observations import *                     # noqa: F401, F403
from .rewards import *                          # noqa: F401, F403
from .terminations import *                     # noqa: F401, F403
