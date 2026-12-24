# Humanoid RL Locomotion 人形机器人项目

## 1. 安装项目

按照 [Isaac Lab 安装指南](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/index.html) 安装 Isaac Sim 5.1.0 和 Isaac Lab 2.3.0，并将本项目放在 Isaac Lab 源码目录之外。

确认已安装 Git LFS。将 `env_isaaclab` 和 `/path/to/IsaacLab` 换成实际的 Conda 环境名和 Isaac Lab 源码路径。已有本地工程时，在工程根目录从 `conda activate` 开始执行。

```bash
git clone git@github.com:yingjian-peng/humanoid_rl_locomotion.git
cd humanoid_rl_locomotion
conda activate env_isaaclab
export ISAACLAB_PATH=/path/to/IsaacLab
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
./humanoid_rl_locomotion.sh -i
conda deactivate
conda activate env_isaaclab
./humanoid_rl_locomotion.sh -l
```

## 2. 任务列表

宇树 G1 和智元 X2 的任务使用同一套安装流程。需要参考动作的任务请先按第 4 节准备数据。两家共用训练和回放脚本，各自维护机器人资产、环境、MDP 和 PPO 配置。每个任务通过环境配置同目录的 `task.json` 注册，运行时按任务 ID 加载对应实现。

| 任务 ID | 目标 | 环境配置 |
| --- | --- | --- |
| `Unitree-G1-29dof-Velocity` | 跟踪前后、横向和转向速度 | [速度跟踪](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/locomotion/unitree/robots/g1/29dof/velocity_env_cfg.py) |
| `Unitree-G1-29dof-Parkour-Vision` | 复杂地形目标跟踪，8 帧本体历史、深度 CNN 和四专家 MoE | [Parkour](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/vision/unitree/robots/g1_29dof/parkour_env_cfg.py) |
| `Agibot-X2-29dof-Velocity` | 智元 X2 前后、横向和转向速度跟踪 | [X2 速度跟踪](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/locomotion/agibottech/robots/x2/29dof/velocity_env_cfg.py) |
| `Agibot-X2-31dof-Depth-Vision` | 智元 X2 复杂地形行走，深度 CNN、GRU 和 AMP | [X2 视觉任务](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/vision/agibottech/robots/x2_31dof/depth_env_cfg.py) |
| `Unitree-G1-29dof-Mimic-Dance-102` | 跟踪 Dance 102 全身动作 | [Dance 102](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/mimic/robots/g1_29dof/dance_102/tracking_env_cfg.py) |
| `Unitree-G1-29dof-Mimic-Gangnanm-Style` | 跟踪《江南 Style》全身动作 | [江南 Style](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/mimic/robots/g1_29dof/gangnanm_style/tracking_env_cfg.py) |

Parkour 训练使用的 [Hiking in the Wild 官方动作数据](https://project-instinct.github.io/hiking-in-the-wild/) 随 [G1 任务目录](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/vision/unitree/robots/g1_29dof/parkour_motion_reference/) 一起保存。G1 Parkour 回放无需动作库。

G1 Parkour 训练配置默认启用 AMP，在该任务下可通过 `agent.amp.enabled=false` 关闭风格奖励和判别器。

两项动作模仿任务需要与各自 CSV 同目录、同名的 50 Hz `.npz` 参考动作文件。[CSV 转换脚本](scripts/mimic/csv_to_npz.py)

## 3. 工程结构

```text
.
├── humanoid_rl_locomotion.sh            安装、列出任务、训练和回放
├── robot_model/agibottech_x2/           智元 X2 模型及参数
├── robot_model/unitree_G1/
│   └── 29dof/                           G1 29 自由度 USD 模型
├── source/humanoid_rl_locomotion/
│   ├── setup.py                         Python 包安装配置
│   └── humanoid_rl_locomotion/
│       ├── assets/robots/               模型路径、关节和执行器配置
│       │   ├── agibottech_vision.py     X2 视觉任务的 31 关节隐式 PD 配置，复用本地 URDF
│       │   └── unitree_vision.py        视觉任务专用 G1 配置，与速度和模仿任务共用 USD 文件
│       ├── tasks/
│       │   ├── locomotion/              速度跟踪
│       │   │   ├── unitree/             G1 环境、MDP 和 PPO 配置
│       │   │   └── agibottech/          X2 环境、MDP（含 IMU 偏置）和 PPO 配置
│       │   ├── vision/                  视觉运动任务
│       │   │   ├── agibottech/          X2 复杂地形视觉任务
│       │   │   │   ├── robots/x2_31dof/ 任务注册、环境配置和参考动作
│       │   │   │   ├── scene/           地形生成和足部射线扫描
│       │   │   │   ├── amp_env.py       参考动作采样时序和终止前观测
│       │   │   │   ├── mdp/             指令、重置事件、参考动作采样、终止和课程
│       │   │   │   │   ├── observations/ 本体、深度和 AMP 观测
│       │   │   │   │   └── rewards/     奖励项、落脚点选择、触地判定和可视化
│       │   │   │   └── agents/          训练配置、Runner 和导出
│       │   │   │       ├── networks/    CNN、GRU、Actor、Critic 和判别器
│       │   │   │       └── algorithms/  PPO、AMP 联合更新和对称增强
│       │   │   └── unitree/             独立维护 G1 Parkour 环境、地形、MDP 和 PPO 配置
│       │   └── mimic/                   全身动作模仿
│       │       ├── robots/g1_29dof/
│       │       │   ├── dance_102/       Dance 102 环境配置和参考动作
│       │       │   └── gangnanm_style/  江南 Style 环境配置和参考动作
│       │       ├── mdp/                 动作采样、观测、奖励和终止条件
│       │       └── agents/              两个舞蹈任务共用的 PPO 配置
│       └── utils/                       配置解析和部署参数导出
├── scripts/
│   ├── list_envs.py                     列出已注册任务
│   ├── rsl_rl/
│   │   ├── train.py                     训练
│   │   ├── play.py                      回放和导出策略
│   │   └── cli_args.py                  通用命令行参数
│   └── mimic/
│       ├── csv_to_npz.py                转换参考动作
│       └── replay_npz.py                回放参考动作
├── deploy/
│   ├── unitree/                         宇树 G1
│   │   ├── include/                     C++ 控制器头文件
│   │   ├── robots/g1_29dof/             G1 控制器、配置和预训练策略
│   │   ├── sim2sim/                     速度跟踪与舞蹈仿真
│   │   └── thirdparty/                  C++ ONNX Runtime
│   └── agibottech/                      智元 X2
│       ├── robots/x2_29dof/             X2 预训练速度策略
│       └── sim2sim/                     速度跟踪与键盘控制
└── logs/rsl_rl/                         训练日志、检查点和导出的策略
```

## 4. 训练与回放

在已配置 Isaac Lab 的环境中，从工程根目录执行以下命令。

### 4.1 速度跟踪

**宇树 G1**

```bash
./humanoid_rl_locomotion.sh -t --task Unitree-G1-29dof-Velocity --num_envs 1024
```

如果提示缺少 `arrow_x.usd`，在训练命令末尾加上 `env.commands.base_velocity.debug_vis=False`，关闭速度箭头显示。

**智元 X2**

```bash
./humanoid_rl_locomotion.sh -t --task Agibot-X2-29dof-Velocity --num_envs 1024
```

### 4.2 Dance 102

**转换参考动作**

```bash
python scripts/mimic/csv_to_npz.py --headless --input_fps 60 --output_fps 50 \
  -f source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/mimic/robots/g1_29dof/dance_102/G1_Take_102.bvh_60hz.csv
```

**正式训练**

```bash
./humanoid_rl_locomotion.sh -t --task Unitree-G1-29dof-Mimic-Dance-102 --num_envs 1024
```

### 4.3 江南 Style

**转换参考动作**

```bash
python scripts/mimic/csv_to_npz.py --headless --input_fps 60 --output_fps 50 \
  -f source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/mimic/robots/g1_29dof/gangnanm_style/G1_gangnam_style_V01.bvh_60hz.csv
```

**正式训练**

```bash
./humanoid_rl_locomotion.sh -t --task Unitree-G1-29dof-Mimic-Gangnanm-Style --num_envs 1024
```

### 4.4 G1 Parkour 视觉策略

默认使用四专家 MoE 和 AMP。导出需要 `onnx`。

```bash
# 训练示例
./humanoid_rl_locomotion.sh -t --task Unitree-G1-29dof-Parkour-Vision --num_envs 64

# 回放并导出
CKPT=/path/to/model_XXXX.pt
./humanoid_rl_locomotion.sh -p --task Unitree-G1-29dof-Parkour-Vision --num_envs 10 --checkpoint "$CKPT"
```

回放时，深度编码器 `0-depth_encoder.onnx` 和策略 `actor.onnx` 保存到检查点目录下的 `exported/`，部署参数保存到 `params/deploy.yaml`。当前 G1 Sim2Sim 尚未接入深度输入和双模型推理。

### 4.5 X2 复杂地形视觉策略

训练和回放前，请按[动作准备说明](source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/vision/agibottech/robots/x2_31dof/motion_reference/README.md)生成 `motions.npz`。导出需要 `onnx`。

```bash
# 训练（默认 512 个并行环境，50000 轮）
./humanoid_rl_locomotion.sh -t --task Agibot-X2-31dof-Depth-Vision

# 回放并导出
CKPT=/path/to/model_XXXX.pt
./humanoid_rl_locomotion.sh -p --task Agibot-X2-31dof-Depth-Vision --num_envs 1 --checkpoint "$CKPT"
```

回放时，策略和部署参数分别保存到检查点目录下的 `exported/policy.onnx` 和 `params/deploy.yaml`。当前 X2 Sim2Sim 仅支持 29 维速度策略。

### 4.6 速度跟踪与动作模仿策略回放及导出

训练生成检查点后，选择对应任务的命令执行。默认加载该任务最近一次训练的最新检查点，也可在命令末尾加上 `--checkpoint /path/to/model_XXXX.pt` 指定文件。

```bash
# 宇树 G1 速度跟踪
./humanoid_rl_locomotion.sh -p --task Unitree-G1-29dof-Velocity --num_envs 1

# 智元 X2 速度跟踪
./humanoid_rl_locomotion.sh -p --task Agibot-X2-29dof-Velocity --num_envs 1

# 宇树 G1 Dance 102
./humanoid_rl_locomotion.sh -p --task Unitree-G1-29dof-Mimic-Dance-102 --num_envs 1

# 宇树 G1 江南 Style
./humanoid_rl_locomotion.sh -p --task Unitree-G1-29dof-Mimic-Gangnanm-Style --num_envs 1
```

上述速度跟踪和动作模仿任务回放时，会在检查点目录的 `exported/` 下生成 `policy.onnx` 和 `policy.pt`。

## 5. Sim2Sim 命令

在工程根目录执行以下命令，使用预训练策略在 MuJoCo 中进行速度跟踪仿真。首次运行时安装对应依赖，G1 还需下载仿真场景。

**宇树 G1**

```bash
python3 -m pip install -r deploy/unitree/sim2sim/requirements.txt
./deploy/unitree/sim2sim/build.sh --scene-only
./deploy/unitree/sim2sim/run.sh velocity --cmd_vx 0.3
```

**智元 X2**

```bash
python3 -m pip install -r deploy/agibottech/sim2sim/requirements.txt
./deploy/agibottech/sim2sim/run.sh velocity --cmd_vx 0.3
```

默认打开仿真窗口，目标前进速度为 0.3 m/s。在启动命令末尾添加 `--headless --duration 5` 可无窗口运行 5 秒。使用第 4.5 节导出的速度策略时，添加 `--onnx /path/to/run/exported/policy.onnx`。

更多操作见 [G1 舞蹈仿真](deploy/unitree/sim2sim/README.md) 和 [X2 键盘控制](deploy/agibottech/sim2sim/README.md)。

## 6. 参考项目

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)：基础训练框架
- [MuJoCo](https://github.com/google-deepmind/mujoco.git)：simtosim仿真验证平台
- [robot_lab](https://github.com/fan-ziqi/robot_lab)：参考项目
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)：运动跟踪的通用人形机器人控制框架
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab): Unitree 官方开源训练框架
- [AgibotTech/mc-rl](https://github.com/AgibotTech/mc-rl/tree/544b9ebb923a120ec54bf6c8e63d23a9d11625b5) 智元 X2 速度跟踪配置和仿真策略[上游许可](robot_model/agibottech_x2/LICENSE)
- [YiGongLily/play-it-by-eye](https://github.com/YiGongLily/play-it-by-eye/tree/89ed4e84a1890b9fa9c7a17ae3207ceff52c650b) 的 X2 Rough CNN v0（Apache-2.0）。本地适配了相机朝向、足底几何、参考动作加载和循环 PPO + AMP。
