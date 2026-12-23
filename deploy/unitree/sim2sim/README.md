# 宇树 G1 29 自由度 Sim2Sim

## Python 速度跟踪

这套入口直接运行 MuJoCo 和 ONNX Runtime，不需要 SDK2、DDS 或舞蹈检查点。在工程根目录执行。首次使用 `--scene-only` 时会下载与 C++ 版本相同的固定版本 G1 场景到本目录的 `local/`。

```bash
python3 -m pip install -r deploy/unitree/sim2sim/requirements.txt
./deploy/unitree/sim2sim/build.sh --scene-only
./deploy/unitree/sim2sim/run.sh velocity --headless --duration 5 --cmd_vx 0.3
./deploy/unitree/sim2sim/run.sh velocity --cmd_vx 0.3
```

默认使用 `deploy/unitree/robots/g1_29dof/config/policy/velocity/v0/` 内的 480 维输入、29 维输出策略。通过 `--cmd_vx`、`--cmd_vy` 和 `--cmd_vyaw` 设置前进、横向和转向速度。窗口模式持续运行至关闭窗口，无窗口模式输出位移和高度。可设置 `PYTHON=/path/to/python` 切换解释器。

使用自己训练的速度策略时，传入 `--onnx 训练目录/exported/policy.onnx`。程序会自动读取同一训练目录的 `params/deploy.yaml`，也可以通过 `--config` 单独指定。当前支持与内置策略相同的观测项和全部 29 个关节的位置控制。

## C++ 江南 Style 与键盘控制

本目录使用官方 unitree_mujoco、MuJoCo 3.3.6、Unitree SDK2 和工程中已有的 G1 状态机。仅用于本机仿真。控制器固定使用回环接口 `lo` 和 DDS 域 42，仿真器使用相同配置。无需手柄，不要将这套配置用于实机。

## 首次构建

在工程根目录执行。构建脚本使用 Conda 环境 `Isaac_Lab`，系统依赖见文末。脚本会拉取固定提交的官方源码，下载并校验 MuJoCo、GLFW 和 fmt。网络下载和编译产物存放在 `deploy/unitree/sim2sim/local/`。

1. 准备江南 Style 训练输出，检查点同级需要 `params/agent.yaml` 和 `params/deploy.yaml`，部署参数须与工程内江南 Style 策略匹配。
2. 如果缺少参考动作 NPZ，在已配置 Isaac Lab 的环境中执行下方转换命令。仓库只提供 CSV。
3. 将检查点路径换成本机实际路径，再执行构建命令。检查点、NPZ 和训练日志都不随仓库分发。

```bash
python scripts/mimic/csv_to_npz.py --headless --input_fps 60 --output_fps 50 \
  -f source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/mimic/robots/g1_29dof/gangnanm_style/G1_gangnam_style_V01.bvh_60hz.csv
./deploy/unitree/sim2sim/build.sh --checkpoint "$PWD/logs/rsl_rl/unitree_g1_29dof_mimic_gangnanm_style/2026-12-21_21-15-58/model_29999.pt"
```

省略 `--checkpoint` 时使用上面的默认路径。更换检查点会覆盖本地 `gangnam_29999` 目录中的导出结果，目录名固定。请仅加载可信的、与当前任务结构兼容的检查点。

## 手动运行

在工程根目录打开两个终端。已完成本机构建的情况下无需激活 Conda，也无需重新导出策略。

**终端一**先运行离线检查，再打开 MuJoCo 窗口。

```bash
./deploy/unitree/sim2sim/run.sh check && ./deploy/unitree/sim2sim/run.sh sim
```

等到窗口显示 G1 且终端出现 `Mujoco data is prepared`。保持仿真运行，使用正常的 1 倍速度。暂停物理仿真时控制器的时钟仍会继续走。

**终端二**启动控制器。

```bash
./deploy/unitree/sim2sim/run.sh ctrl
```

等到 `FSM: Start Passive`。下表中的英文指令都在终端二输入并按回车。数字键需要先单击 MuJoCo 窗口。

| 顺序 | 操作位置 | 操作 |
| --- | --- | --- |
| 1 | 终端二 | 输入 `stand`，等至少 3 秒，确认机器人伸腿站直 |
| 2 | MuJoCo 窗口 | 逐次按主键盘 `8` 放长吊带，直到双脚刚好接地。过低时按 `7` 收短 |
| 3 | 终端二 | 输入 `walk`，确认切换到 `Velocity`。没有手柄输入时目标速度为零 |
| 4 | MuJoCo 窗口 | 按一次 `9` 关闭吊带，等机器人独立站稳。再次按会重新启用 |
| 5 | 终端二 | 输入 `dance`，确认进入 `Mimic_Gangnam_Style`。动作结束后自动返回 `Velocity` |

舞蹈中可以输入 `walk` 提前返回。输入 `passive` 会停止主动支撑，机器人可能倒下。结束时在终端二按 Ctrl+C，再关闭 MuJoCo。若已倒下，最简单的恢复方式是停止两个程序并按顺序重新启动。

如果一直等待连接，请确认终端一已成功加载模型，且两个终端都使用本目录的启动脚本。控制器发现其他低层指令发布者或机型不匹配时会退出。请勿同时运行多个控制器。

## 策略和动作范围

- 舞蹈默认使用 `logs/rsl_rl/unitree_g1_29dof_mimic_gangnanm_style/2026-12-21_21-15-58/model_29999.pt` 的确定性 Actor。导出文件位于 `local/controller/config/policy/gangnam_29999/exported/policy.onnx`。观测维数 154，动作维数 29。
- 站立过渡使用工程自带的 `velocity/v0` 策略。其观测维数为 480，动作维数为 29。原始部署策略未被替换。
- 参考动作使用 60 Hz CSV，策略每 0.02 秒更新。沿用上游指定的 5.2 至 25.5 秒片段。当前 State_Mimic.cpp 以进入状态后的经过时间判断退出，因此生成配置将 `time_end` 设为 20.3 秒。完整动作可通过下方离线测试验证，实时控制器保留 20.3 秒片段。
- `run.sh check` 只加载场景并检查策略。它不创建 DDS 连接，也不验证机器人全程平衡。完整测试需要运行上面的两个终端。

## 离线动力学回归测试

在工程根目录执行以下命令。测试不会连接 DDS 或操作桌面仿真。

```bash
./deploy/unitree/sim2sim/run.sh check
./deploy/unitree/sim2sim/run.sh rollout
```

`rollout` 使用同一份 MuJoCo 场景、C++ 观测、关节映射和 ONNX 策略，按仿真时间每 20 毫秒更新一次目标，在各物理步执行 PD 控制。初始基座和关节状态取自训练 NPZ，运动指令按部署 CSV 采样。两组测试都不使用吊带、随机推力或站立策略。

| NPZ 起点（50 Hz） | 时长 | 步数 | 日志（相对本目录） |
| --- | --- | --- | --- |
| 第 5 帧，0.10 秒 | 32.26 秒 | 1613 | `local/rollout_5.csv` |
| 第 260 帧，5.20 秒 | 20.30 秒 | 1015 | `local/rollout_260.csv` |

每次运行会覆盖上述日志。每行包含步号、仿真时间、基座高度、倾角、步前平均绝对关节角误差和最大绝对目标角。出现非有限目标、倾角超过 1 弧度、基座高度低于 0.35 米或仿真时钟异常时，测试返回非零退出码。要验证 DDS 实时调度和站立切换，需要另外执行上方的手动测试。

## 重建

本机使用 Ubuntu 20.04 x86_64、CMake、G++、Eigen3、Boost program_options、yaml-cpp、spdlog、OpenGL 开发库和 Isaac_Lab 环境中的 PyTorch、PyYAML、ONNX。保留训练目录的检查点、params 文件和动作 CSV 同目录下的 50 Hz NPZ 文件，prepare.py 会从中导出两组初始状态。工程路径变化后重新生成配置，绝对路径会随之更新。

```bash
cd deploy/unitree/sim2sim
./build.sh
```

构建脚本会在 `local/` 内准备指定版本的依赖并编译。只需重新导出策略时运行 `conda run -n Isaac_Lab python prepare.py`，再运行 `./run.sh check`。构建产物、第三方仓库和自训练模型不纳入 Git。
