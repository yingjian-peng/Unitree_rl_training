# 智元 X2 速度跟踪 Sim2Sim

这里运行本地 MuJoCo 和 ONNX Runtime。仿真不连接 DDS、ROS 或实机，不需要 Isaac Sim、训练日志或外部 `mc-rl` 目录。

## 启动

从工程根目录执行。默认使用 `python3`，也可设置 `PYTHON=/path/to/python`。

```bash
python3 -m pip install -r deploy/agibottech/sim2sim/requirements.txt
./deploy/agibottech/sim2sim/run.sh check
./deploy/agibottech/sim2sim/run.sh velocity --headless --duration 5 --cmd_vx 0.3
./deploy/agibottech/sim2sim/run.sh velocity --cmd_vx 0.3
```

`check` 运行 0.4 秒零速度测试。`rollout` 等价于 `velocity --headless --duration 5`。无窗口测试会输出位移和骨盆高度，检测到倾倒或非有限动作时返回非零退出码。带窗口的 `velocity` 直接进入策略控制。

## 键盘控制

运行 `./deploy/agibottech/sim2sim/run.sh sim` 后，在启动脚本的终端按回车，依次进入准备姿态、站立和策略控制。键盘控制需要交互式终端。等待策略启动后再发送速度指令。

| 按键 | 功能 |
| --- | --- |
| W / S | 增减前进速度 |
| A / D | 调整横向速度 |
| Q / E | 调整转向角速度 |
| 空格 | 在策略控制中把速度清零 |
| I / K / J / L / U | 向前、向后、向左、向右或随机施加短时推力 |
| Backspace | 切回阻尼模式 |
| Esc | 退出 |

## 使用自己训练的策略

用训练工程的回放脚本导出 X2 速度策略后，指定实际的 ONNX 路径。可选参数 `--cmd_vx`、`--cmd_vy`、`--cmd_vyaw` 分别设置前进、横向和转向速度，单位为 m/s、m/s、rad/s。

```bash
./deploy/agibottech/sim2sim/run.sh velocity --headless --duration 5 \
  --onnx "logs/rsl_rl/agibot_x2_29dof_velocity/训练目录/exported/policy.onnx"
```

默认策略位于 `deploy/agibottech/robots/x2_29dof/config/policy/velocity/v0/exported/policy.onnx`。仿真使用 `robot_model/agibottech_x2/` 中的场景、网格和关节增益。物理步长为 1 ms，每 20 ms 推理一次。策略按观测项堆叠 5 帧，输入 500 维，输出 29 个关节动作。两个头部关节只参与观测。更改训练的观测顺序、默认姿态或动作缩放后，需要同步检查 `policy_defs.py`。

仿真程序、MJCF 和默认策略来自 [AgibotTech/mc-rl](https://github.com/AgibotTech/mc-rl/tree/544b9ebb923a120ec54bf6c8e63d23a9d11625b5)，已适配工程目录与无窗口测试。[上游许可](../../../robot_model/agibottech_x2/LICENSE)
