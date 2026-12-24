# X2 参考动作

来源为 YiGongLily/play-it-by-eye 的 89ed4e84a1890b9fa9c7a17ae3207ceff52c650b 版本。原工程标注 Apache-2.0。随数据提供的 JOINT_ORDER.md 将源动作标为 GMR 的 retargeted_datasets/agibot_x2/feet_gait。原始动作的独立分发授权尚未确认，生成的 motions.npz 仅保存在本地，默认不进入 Git 或安装包。

从有权使用的上述版本取得动作目录后，在本目录运行以下命令。转换仅接受 manifest.json 列出的 11 个原始文件及其匹配的 SHA-256。

```bash
python convert.py /path/to/source/legged_lab/legged_lab/data/MotionData/x2_31dof/amp/walk_and_run
```

训练和回放都从此目录读取 motions.npz。源数据为 50 Hz、WXYZ、31 关节和 6 个世界坐标关键点。转换保留帧顺序并统一为 float32，速度在加载时按片段分别计算。清单中的权重来自 X2 Rough v0。
