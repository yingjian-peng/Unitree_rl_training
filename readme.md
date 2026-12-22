# Unitree RL Lab 人型机器人 G1 项目

## 1. 安装项目

安装 Isaac Sim 5.1.0 和 Isaac Lab 2.3.0，并将本项目放在 Isaac Lab 源码目录之外。[Isaac Lab 安装指南](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/index.html)

确认系统已安装 Git LFS。在本项目根目录执行，将 `env_isaaclab` 和 `/path/to/IsaacLab` 换成实际的 Conda 环境名和 Isaac Lab 源码路径。

```bash
conda activate env_isaaclab
export ISAACLAB_PATH=/path/to/IsaacLab
./unitree_rl_lab.sh -i
conda deactivate
conda activate env_isaaclab
./unitree_rl_lab.sh -l
```

## 2. 任务列表

| 任务 ID | 目标 | 环境配置 |
| --- | --- | --- |
| `Unitree-G1-29dof-Velocity` | 跟踪前后、横向和转向速度 | [速度跟踪](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py) |
| `Unitree-G1-29dof-Mimic-Dance-102` | 跟踪 Dance 102 全身动作 | [Dance 102](source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/dance_102/tracking_env_cfg.py) |
| `Unitree-G1-29dof-Mimic-Gangnanm-Style` | 跟踪《江南 Style》全身动作 | [江南 Style](source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/gangnanm_style/tracking_env_cfg.py) |

两项动作模仿任务需要与各自 CSV 同目录、同名的 50 Hz `.npz` 参考动作文件。[CSV 转换脚本](scripts/mimic/csv_to_npz.py)

## 3. 工程结构

```text
.
├── unitree_rl_lab.sh                    安装、列出任务、训练和回放
├── unitree_model/G1/
│   ├── 23dof/                           G1 23 自由度 USD 模型
│   └── 29dof/                           G1 29 自由度 USD 模型
├── source/unitree_rl_lab/
│   ├── setup.py                         Python 包安装配置
│   └── unitree_rl_lab/
│       ├── assets/robots/               模型路径、关节和执行器配置
│       ├── tasks/
│       │   ├── locomotion/              速度跟踪
│       │   │   ├── robots/g1/29dof/      G1-29dof 任务注册及环境配置
│       │   │   ├── mdp/                 速度指令、观测、奖励和课程学习
│       │   │   └── agents/              速度跟踪 PPO 配置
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
│   ├── include/                         C++ 控制器共用代码
│   ├── robots/
│   │   ├── g1_23dof/                    G1-23dof 控制器
│   │   └── g1_29dof/                    G1-29dof 控制器、配置和预训练策略
│   ├── sim2sim/                         G1 江南 Style 键盘控制、策略导出和 MuJoCo 回归测试
│   └── thirdparty/                      ONNX Runtime
└── logs/rsl_rl/                         训练日志、检查点和导出的策略
```

## 4. 训练命令

在已配置 Isaac Lab 的环境中，从本项目根目录执行。

### 4.1 G1 速度跟踪

```bash
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity --num_envs 1024
```

### 4.2 Dance 102

**转换参考动作**

```bash
python scripts/mimic/csv_to_npz.py --headless --input_fps 60 --output_fps 50 \
  -f source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/dance_102/G1_Take_102.bvh_60hz.csv
```

**正式训练**

```bash
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Mimic-Dance-102 --num_envs 1024
```

### 4.3 江南 Style

**转换参考动作**

```bash
python scripts/mimic/csv_to_npz.py --headless --input_fps 60 --output_fps 50 \
  -f source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/gangnanm_style/G1_gangnam_style_V01.bvh_60hz.csv
```

**正式训练**

```bash
./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Mimic-Gangnanm-Style --num_envs 1024
```

## 5. Sim2Sim 命令

**G1 29DOF 江南 Style 键盘控制**请看 [MuJoCo Sim2Sim 使用说明](deploy/sim2sim/README.md)。该流程在工程内下载指定版本的 Unitree SDK2 和 unitree_mujoco，使用本机回环接口和 DDS 域 42。首次构建需要训练检查点、训练参数和 50 Hz NPZ。构建完成后，可在工程根目录执行以下命令检查模型并验证两段舞蹈。

```bash
./deploy/sim2sim/run.sh check
./deploy/sim2sim/run.sh rollout
```

下方 5.1 和 5.2 介绍手柄控制流程。两套控制器请分开运行。

### 5.1 安装依赖、编译控制器与准备策略

#### （1）**安装编译依赖和 Unitree SDK2**

在 Ubuntu 上，从本项目之外的工具目录执行。控制器按 `/usr/local` 下的 SDK2 和 DDS 头文件编译。[Unitree SDK2 安装说明](https://github.com/unitreerobotics/unitree_sdk2#installation)

```bash
sudo apt install -y build-essential cmake git libyaml-cpp-dev libboost-all-dev \
  libeigen3-dev libspdlog-dev libfmt-dev libglfw3-dev
git clone https://github.com/unitreerobotics/unitree_sdk2.git
cmake -S unitree_sdk2 -B unitree_sdk2/build -DBUILD_EXAMPLES=OFF \
  -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib
cmake --build unitree_sdk2/build --parallel
sudo cmake --install unitree_sdk2/build
sudo ldconfig
```

#### （2）**编译 G1-29dof 控制器**

回到本项目根目录执行。

```bash
cmake -S deploy/robots/g1_29dof -B deploy/robots/g1_29dof/build
cmake --build deploy/robots/g1_29dof/build --parallel
```

#### （3）**使用自训策略时**，先导出 ONNX。下例使用速度跟踪任务，请填写与任务对应的检查点。

```bash
./unitree_rl_lab.sh -p --task Unitree-G1-29dof-Velocity --num_envs 1 \
  --checkpoint '/path/to/run/model_10000.pt'
```

把对应任务的 `policy_dir` 改为训练目录的绝对路径。该目录应包含 `params/deploy.yaml` 和生成的 `exported/policy.onnx`。[控制器配置](deploy/robots/g1_29dof/config/config.yaml)

### 5.2 启动 MuJoCo 和控制器

首次使用时，按上游说明下载 `unitree_mujoco` 并准备 MuJoCo。用 4.1 安装的 SDK2 编译 C++ 仿真器，将下方路径换成本机路径。[Unitree MuJoCo 安装说明](https://github.com/unitreerobotics/unitree_mujoco#installation)

```bash
cd /path/to/unitree_mujoco/simulate
cmake -S . -B build -Dunitree_sdk2_DIR=/usr/local/lib/cmake/unitree_sdk2
cmake --build build --parallel
```

在 `unitree_mujoco/simulate/config.yaml` 中设置以下字段，保留其他配置。[MuJoCo 配置文件](https://github.com/unitreerobotics/unitree_mujoco/blob/main/simulate/config.yaml)

```yaml
robot: g1
robot_scene: scene_29dof.xml
domain_id: 0
interface: lo
idl_type: 1
use_joystick: 1
enable_elastic_band: 1
```

```bash
# 终端 1，替换为本机的 unitree_mujoco 路径
cd /path/to/unitree_mujoco/simulate/build
./unitree_mujoco
```

```bash
# 终端 2，从本项目根目录执行
./deploy/robots/g1_29dof/build/g1_ctrl --network lo
```

1. 手柄按 `LT + ↑` 站立，在 MuJoCo 窗口按 `8` 放低机器人，直到双脚落地。
2. 手柄按 `RB + X` 启动速度策略，在 MuJoCo 窗口按 `9` 关闭弹力带。
3. 进入速度模式后，按住 `LT` 两秒再按 `↓` 切换到 Dance 102，或按 `←` 切换到江南 Style。[按键配置](deploy/robots/g1_29dof/config/config.yaml)


## 6. 参考项目

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)：基础训练框架
- [MuJoCo](https://github.com/google-deepmind/mujoco.git)：simtosim仿真验证平台
- [robot_lab](https://github.com/fan-ziqi/robot_lab)：参考项目
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)：运动跟踪的通用人形机器人控制框架
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab): Unitree 官方开源训练框架


