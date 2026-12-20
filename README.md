# Unitree RL Lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)
[![Discord](https://img.shields.io/badge/-Discord-5865F2?style=flat&logo=Discord&logoColor=white)](https://discord.gg/ZwcVwxv5rq)


## 项目简介

本项目基于 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)，为宇树（Unitree）机器人提供一系列强化学习环境。

目前支持宇树 **H1** 和 **G1-29dof** 两款人形机器人。

[工程结构与训练任务](工程结构与训练任务.md) · 查看任务列表、训练命令、动作数据准备和策略导出步骤。

<div align="center">

| <div align="center"> Isaac Lab 仿真 </div> | <div align="center">  MuJoCo 仿真 </div> |  <div align="center"> 实机演示 </div> |
|--- | --- | --- |
| [<img src="https://oss-global-cdn.unitree.com/static/d879adac250648c587d3681e90658b49_480x397.gif" width="240px">](g1_sim.gif) | [<img src="https://oss-global-cdn.unitree.com/static/3c88e045ab124c3ab9c761a99cb5e71f_480x397.gif" width="240px">](g1_mujoco.gif) | [<img src="https://oss-global-cdn.unitree.com/static/6c17c6cf52ec4e26bbfab1fbf591adb2_480x270.gif" width="240px">](g1_real.gif) |

</div>

## 安装

- 按照[安装指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)安装 Isaac Lab。
- 安装 Unitree RL Lab 独立环境。

  - 将本仓库克隆或复制到 Isaac Lab 安装目录（`IsaacLab`）之外的位置。

    ```bash
    git clone https://github.com/unitreerobotics/unitree_rl_lab.git
    ```
  - 切换到已安装 Isaac Lab 的 Python 环境，以可编辑模式安装本项目。

    ```bash
    conda activate env_isaaclab
    ./unitree_rl_lab.sh -i
    # 重启终端，使环境更改生效。
    ```
- 下载[宇树人形机器人 USD 模型](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/main)。项目默认从仓库根目录下的 `unitree_model/` 加载模型。

  首次下载时，请安装 Git LFS，然后在项目根目录执行以下命令。

  ```bash
  git clone --no-checkout https://huggingface.co/datasets/unitreerobotics/unitree_model
  git -C unitree_model lfs install --local
  git -C unitree_model sparse-checkout set --cone G1 H1 H1-2 H2
  GIT_LFS_SKIP_SMUDGE=1 git -C unitree_model checkout
  git -C unitree_model lfs pull --include="G1/**,H1/**,H1-2/**,H2/**"
  ```

  如果已有 `unitree_model/` 目录，但 `*_base.usd` 文件只有一百多字节，请执行上面的 `lfs install` 和 `lfs pull` 两条命令补齐模型数据。

- 按以下步骤验证环境是否安装成功。

  - 列出可用任务。

    ```bash
    ./unitree_rl_lab.sh -l # 此命令比 Isaac Lab 中的对应命令更快
    ```
  - 启动训练任务。

    ```bash
    ./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity # 支持自动补全任务名称
    # 等效命令
    python scripts/rsl_rl/train.py --headless --task Unitree-G1-29dof-Velocity
    ```
  - 使用训练好的智能体进行推理。

    ```bash
    ./unitree_rl_lab.sh -p --task Unitree-G1-29dof-Velocity # 支持自动补全任务名称
    # 等效命令
    python scripts/rsl_rl/play.py --task Unitree-G1-29dof-Velocity
    ```

## 部署

训练完成后，先将策略从 Isaac Lab 迁移到 MuJoCo 中进行仿真测试（Sim2Sim），评估策略表现。
然后将策略部署到真实机器人上（Sim2Real）。

### 环境准备

```bash
# 安装依赖
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev
# 安装 unitree_sdk2
git clone git@github.com:unitreerobotics/unitree_sdk2.git
cd unitree_sdk2
mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=OFF # 安装到 /usr/local 目录
sudo make install
# 编译机器人控制器 robot_controller
cd unitree_rl_lab/deploy/robots/g1_29dof # 也可切换到其他机器人对应的目录
mkdir build && cd build
cmake .. && make
```

### 仿真间迁移（Sim2Sim）

按照[安装说明](https://github.com/unitreerobotics/unitree_mujoco?tab=readme-ov-file#installation)安装 `unitree_mujoco`。

在 `/simulate/config.yaml` 中设置以下参数。

- 将 `robot` 设为 `g1`。
- 将 `domain_id` 设为 `0`。
- 将 `enable_elastic_hand` 设为 `1`。
- 将 `use_joystck` 设为 `1`。

```bash
# 启动仿真
cd unitree_mujoco/simulate/build
./unitree_mujoco
# ./unitree_mujoco -i 0 -n eth0 -r g1 -s scene_29dof.xml # 另一种启动方式
```

```bash
cd unitree_rl_lab/deploy/robots/g1_29dof/build
./g1_ctrl
# 1. 按下 [L2 + Up]，让机器人站立。
# 2. 单击 MuJoCo 窗口，然后按数字键 8，让机器人双脚接触地面。
# 3. 按下 [R1 + X]，运行策略。
# 4. 单击 MuJoCo 窗口，然后按数字键 9，禁用弹力带。
```

### 实机部署（Sim2Real）

本程序可以直接控制真实机器人。**运行前，请务必确认机器人上的板载控制程序已关闭。**

```bash
./g1_ctrl --network eth0 # eth0 为网络接口名称。
```

## 致谢

感谢以下开源项目为本项目提供的支持。

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)：为训练和运行代码提供基础框架。
- [MuJoCo](https://github.com/google-deepmind/mujoco.git)：提供强大的仿真功能。
- [robot_lab](https://github.com/fan-ziqi/robot_lab)：本项目的结构和部分代码实现参考了该项目。
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)：提供用于运动跟踪的通用人形机器人控制框架。
