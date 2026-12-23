from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg

from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import humanoid_rl_locomotion.tasks.mimic.mdp as mdp
from humanoid_rl_locomotion.assets.robots.unitree import UNITREE_G1_29DOF_MIMIC_ACTION_SCALE
from humanoid_rl_locomotion.assets.robots.unitree import UNITREE_G1_29DOF_MIMIC_CFG as ROBOT_CFG



# ===================================================================================================
# 平地场景、G1 本体和接触传感器
# ===================================================================================================
@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    # ---------------------------------------------------------------------------------------------------
    # 平地与机器人
    # ---------------------------------------------------------------------------------------------------
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",                                              # 所有并行环境共享的地面路径
        terrain_type="plane",                                                   # 水平平面
        collision_group=-1,                                                     # 地面参与所有环境的碰撞
        physics_material=sim_utils.RigidBodyMaterialCfg(                        # 地面物理材质配置
            friction_combine_mode="multiply",                                   # 接触双方的摩擦系数相乘
            restitution_combine_mode="multiply",                                # 接触双方的恢复系数相乘
            static_friction=1.0,                                                # 地面静摩擦系数
            dynamic_friction=1.0,                                               # 地面动摩擦系数
        ),
        visual_material=sim_utils.MdlFileCfg(                                   # 地面视觉材质配置
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",    # 地面视觉材质文件路径
            project_uvw=True,                                                   # 是否投影 UV 坐标
        ),
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")    # 每个并行环境在自己的 Robot 路径加载 G1 本体

    # ---------------------------------------------------------------------------------------------------
    # 回放照明
    # ---------------------------------------------------------------------------------------------------
    light = AssetBaseCfg(                                                          # 场景光源配置
        prim_path="/World/light",                                                  # 场景中光源的路径
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),    # 远处光源配置
    )
    
    sky_light = AssetBaseCfg(                                                      # 场景天空光源配置
        prim_path="/World/skyLight",                                               # 场景中天空光源的路径
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),  # 天空光源配置
    )

    # ---------------------------------------------------------------------------------------------------
    # 回放接触传感器
    # ---------------------------------------------------------------------------------------------------
    contact_forces = ContactSensorCfg(                                             # 机器人全身接触传感器配置
        prim_path="{ENV_REGEX_NS}/Robot/.*",                                       # 机器人全身接触传感器的路径正则表达式
        history_length=3,                                                          # 接触力历史长度
        track_air_time=True,                                                       # 是否跟踪机器人悬空时间
        force_threshold=10.0,                                                      # 接触力阈值
        debug_vis=True                                                             # 是否显示调试可视化
    )



# ===================================================================================================
# 参考动作指令与重置扰动
# 参考动作每个策略步推进一帧，重置时优先从失败较多的片段起步。
# ===================================================================================================
@configclass
class CommandsCfg:
    motion = mdp.MotionCommandCfg(
        asset_name="robot",                                                         # 参考动作所对应的机器人资产名称
        motion_file=f"{os.path.dirname(__file__)}/G1_gangnam_style_V01.bvh_60hz.npz",   # 参考动作文件路径
        anchor_body_name="torso_link",                                              # 以躯干为跟踪锚点
        resampling_time_range=(1.0e9, 1.0e9),                                       # 定时重采样间隔远长于训练回合
        debug_vis=True,                                                             # 显示参考动作和机器人跟踪状态
        pose_range={                                                                # 根刚体位姿的重置扰动范围
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range={                                                            # 根刚体速度的重置扰动范围
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        },
        joint_position_range=(-0.1, 0.1),                                           # 参考关节角的重置扰动（rad）
        body_names=[                                                                # 需要跟踪的刚体名称列表
            "pelvis",                                                               # 骨盆刚体
            "left_hip_roll_link",                                                   # 左髋关节滚转关节
            "left_knee_link",                                                       # 左膝关节
            "left_ankle_roll_link",                                                 # 左踝关节滚转关节
            "right_hip_roll_link",                                                  # 右髋关节滚转关节
            "right_knee_link",                                                      # 右膝关节
            "right_ankle_roll_link",                                                # 右踝关节滚转关节
            "torso_link",                                                           # 躯干刚体
            "left_shoulder_roll_link",                                              # 左肩关节滚转关节
            "left_elbow_link",                                                      # 左肘关节
            "left_wrist_yaw_link",                                                  # 左腕关节偏航关节
            "right_shoulder_roll_link",                                             # 右肩关节滚转关节
            "right_elbow_link",                                                     # 右肘关节
            "right_wrist_yaw_link",                                                 # 右腕关节偏航关节
        ],
    )



# ===================================================================================================
# 策略动作配置
# 策略输出按关节缩放后叠加到默认关节角，作为位置控制的目标角度。
# ===================================================================================================
@configclass
class ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",                                                         # 机器人资源名称
        joint_names=[".*"],                                                         # 所有关节
        scale=UNITREE_G1_29DOF_MIMIC_ACTION_SCALE,                                  # 关节缩放比例因子
        use_default_offset=True                                                     # 策略输出叠加默认关节角
    )



# ===================================================================================================
# Actor 与 Critic 的观测配置
# ===================================================================================================
@configclass
class ObservationsCfg:
    # ---------------------------------------------------------------------------------------------------
    # Actor 网络输入
    # ---------------------------------------------------------------------------------------------------
    @configclass
    class PolicyCfg(ObsGroup):
        motion_command = ObsTerm(                                                   # 26维 当前参考帧的运动指令(关节位置+关节速度)
            func=mdp.generated_commands,                                            # 使用生成的参考运动指令作为观测项
            params={"command_name": "motion"}                                       # 指定使用的参考运动指令名称为 "motion"
        )
        
        motion_anchor_ori_b = ObsTerm(                                              # 参考躯干相对当前躯干的姿态，取旋转矩阵的前两列作为 6 维观测
            func=mdp.motion_anchor_ori_b,                                           # 6维 参考躯干相对当前躯干的姿态
            params={"command_name": "motion"},                                      # 指定使用的参考运动指令名称为 "motion"
            noise=Unoise(n_min=-0.05, n_max=0.05)                                   # 添加 ±0.05 的均匀噪声
        )
        
        base_ang_vel = ObsTerm(                                                     # 机身坐标系下的角速度
            func=mdp.base_ang_vel,                                                  # 机身坐标系下的角速度观测项
            noise=Unoise(n_min=-0.2, n_max=0.2)                                     # 添加 ±0.2 rad/s 的均匀噪声
        )
        
        joint_pos_rel = ObsTerm(                                                    # 关节相对位置观测项
            func=mdp.joint_pos_rel, 
            noise=Unoise(n_min=-0.01, n_max=0.01)
        )

        joint_vel_rel = ObsTerm(                                                    # 关节相对速度观测项
            func=mdp.joint_vel_rel, 
            noise=Unoise(n_min=-0.5, n_max=0.5)
        )
        
        last_action = ObsTerm(                                                      # 上一个策略步发送的动作观测项
            func=mdp.last_action
        )

        def __post_init__(self):
            self.enable_corruption = True                                           # 启用各观测项配置的噪声
            self.concatenate_terms = True                                           # 合并为 Actor 的输入向量

    # ---------------------------------------------------------------------------------------------------
    # Critic 网络输入
    # ---------------------------------------------------------------------------------------------------
    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(                                                          # 生成的运动指令观测项
            func=mdp.generated_commands, 
            params={"command_name": "motion"}
        )
        
        motion_anchor_pos_b = ObsTerm(                                              # 运动锚点在机身坐标系下的位置观测项
            func=mdp.motion_anchor_pos_b, 
            params={"command_name": "motion"}
        )
        
        motion_anchor_ori_b = ObsTerm(                                              # 运动锚点在机身坐标系下的姿态观测项
            func=mdp.motion_anchor_ori_b, 
            params={"command_name": "motion"}
        )
        
        body_pos = ObsTerm(                                                         # 机器人躯干在机身坐标系下的位置观测项
            func=mdp.robot_body_pos_b, 
            params={"command_name": "motion"}
        )
        
        body_ori = ObsTerm(                                                         # 机器人躯干在机身坐标系下的姿态观测项
            func=mdp.robot_body_ori_b, 
            params={"command_name": "motion"}
        )
        
        base_lin_vel = ObsTerm(                                                    # 机器人基座在机身坐标系下的线速度观测项
            func=mdp.base_lin_vel
        )
        
        base_ang_vel = ObsTerm(                                                      # 机器人基座在机身坐标系下的角速度观测项
            func=mdp.base_ang_vel
        )
        
        joint_pos = ObsTerm(                                                        # 机器人关节相对位置观测项
            func=mdp.joint_pos_rel
        )
        
        joint_vel = ObsTerm(                                                        # 机器人关节相对速度观测项
            func=mdp.joint_vel_rel
        )
        
        actions = ObsTerm(                                                          # 上一个策略步发送的动作观测项
            func=mdp.last_action
        )

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()



# ===================================================================================================
# 训练随机化事件
# ===================================================================================================
@configclass
class EventCfg:
    # ---------------------------------------------------------------------------------------------------
    # 初始化时随机化接触材质、关节默认角和躯干质心。
    # ---------------------------------------------------------------------------------------------------
    # 初始化时随机化机器人刚体的接触材质
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",                                                 # 仿真启动时
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),      # 指定刚体
            "static_friction_range": (0.3, 1.6),                        # 静摩擦系数采样范围
            "dynamic_friction_range": (0.3, 1.2),                       # 动摩擦系数采样范围
            "restitution_range": (0.0, 0.5),                            # 恢复系数采样范围
            "num_buckets": 64,                                          # 供碰撞形状抽取的材质组数
        },
    )

    # 模拟关节零位标定偏差，同时更新位置动作的默认偏置
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,                           # 随机化关节零位标定偏差
        mode="startup",                                                 # 仿真启动时
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),   # 指定刚体
            "pos_distribution_params": (-0.01, 0.01),                   # 偏移值（rad）
            "operation": "add",                                         # 叠加操作
        },
    )

    # 随机化刚体质心位置
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,                              
        mode="startup",                                                 # 仿真启动时
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),                  # 指定扰动的刚体为躯干
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},    # 各轴偏移范围（单位：m）
        },
    )

    # ---------------------------------------------------------------------------------------------------
    # 每隔 1 至 3 秒给根刚体叠加速度扰动，训练受到推扰后的跟踪能力
    # ---------------------------------------------------------------------------------------------------
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,                              # 给根刚体施加速度扰动
        mode="interval",                                                # 按指定时间间隔重复施加速度扰动
        interval_range_s=(1.0, 3.0),                                    # 施加速度扰动的时间间隔范围（秒）
        params={"velocity_range": {                                     # 根刚体速度扰动范围
            "x": (-0.5, 0.5),                                           # 线速度扰动（m/s）
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),                                      # 角速度扰动（rad/s）
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        }},
    )



# ===================================================================================================
# 动作跟踪奖励与动作约束
# ===================================================================================================
@configclass
class RewardsCfg:
    # ---------------------------------------------------------------------------------------------------
    # 约束关节运动和控制输出，降低抖动、力矩和越限幅度
    # ---------------------------------------------------------------------------------------------------
    # 关节加速度平方和
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)

    # 关节力矩平方和
    joint_torque = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)
    
    # 相邻策略步的动作差平方和
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)         
    
    # 对所有关节超出软位置限位的部分扣分
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )

    # ---------------------------------------------------------------------------------------------------
    # 用参考帧的平方误差计算指数跟踪奖励
    # ---------------------------------------------------------------------------------------------------
    # 躯干锚点在世界坐标系下的位置误差
    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},              # 位置误差尺度（m）
    )

    # 躯干锚点在世界坐标系下的姿态误差
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},              # 姿态角误差尺度（rad）
    )
    
    # 按躯干的水平位置对齐参考动作，再比较各跟踪连杆的位置与姿态
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},              # 连杆位置误差尺度（m）
    )

    # 按躯干的偏航对齐参考动作，再比较各跟踪连杆的位置与姿态
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},              # 连杆姿态角误差尺度（rad）
    )
    
    # 比较各跟踪连杆在世界坐标系下的线速度
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},              # 线速度误差尺度（m/s）
    )

    # 比较各跟踪连杆在世界坐标系下的角速度
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},             # 角速度误差尺度（rad/s）
    )

    # ---------------------------------------------------------------------------------------------------
    # 检查是否有不期望的接触力，超过阈值则扣分
    # ---------------------------------------------------------------------------------------------------
    # 检查除双踝和双腕以外的连杆，对接触力超过 1 N 的连杆扣分
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,                                # 检查除双踝和双腕以外的连杆是否有不期望的接触力，超过阈值则扣分
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )



# ===================================================================================================
# 回合截断和跟踪失败判定
# ===================================================================================================
@configclass
class TerminationsCfg:
    # 超时结束
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    
    # 位置偏离过多结束
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,                                         # 躯干锚点竖直位置偏离参考帧超过阈值
        params={"command_name": "motion", "threshold": 0.25},                   # 位置偏离阈值（m）
    )
    
    # 姿态偏离过多结束
    anchor_ori = DoneTerm(  
        func=mdp.bad_anchor_ori,                                                # 躯干锚点投影重力偏离参考帧超过阈值
        params={"asset_cfg": SceneEntityCfg("robot"),                           # 参考刚体
                "command_name": "motion",                                       # 使用的参考动作指令名称
                "threshold": 0.8                                                # 投影重力偏离阈值（无量纲）
        },
    )
    
    # 手腕或脚踝高度偏离过多结束
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,                                    # 任一手腕或脚踝的高度偏离对齐后的参考位置超过阈值
        params={
            "command_name": "motion",                                           # 使用的参考动作指令名称
            "threshold": 0.25,                                                  # 高度偏离阈值（m）
            "body_names": [
                "left_ankle_roll_link",
                "right_ankle_roll_link",
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
            ],
        },
    )



# ===================================================================================================
# 江南 Style 训练环境总配置
# ===================================================================================================
@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    # 训练环境配置
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)        # 4096并行环境，环境间距 2.5 m
    
    # 网络输入输出配置
    observations: ObservationsCfg = ObservationsCfg()                           # 观测配置
    actions: ActionsCfg = ActionsCfg()                                          # 动作配置
    commands: CommandsCfg = CommandsCfg()                                       # 参考动作指令配置
    
    # MDP配置
    rewards: RewardsCfg = RewardsCfg()                                          # 回合奖励配置
    terminations: TerminationsCfg = TerminationsCfg()                           # 回合终止配置
    events: EventCfg = EventCfg()                                               # 随机化事件配置
    curriculum = None                                                           # 参考动作片段的自适应采样由 MotionCommand 管理

    def __post_init__(self):
        # 回合时限、控制周期与仿真步长
        self.decimation = 4                                                     # 每 4 个物理步更新一次动作，策略频率为 50 Hz
        self.episode_length_s = 30.0                                            # 训练回合时限（s）
        self.sim.dt = 0.005                                                     # 物理步长 5 ms，物理频率为 200 Hz
        
        # 渲染频率、默认接触材质和 PhysX 容量
        self.sim.render_interval = self.decimation                              # 每个策略步安排一次渲染
        self.sim.physics_material = self.scene.terrain.physics_material         # 沿用平地的物理材质
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15                   # GPU 刚体接触块容量



# ===================================================================================================
# 回放配置，使用单环境和较长的回合时限
# ===================================================================================================
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1                                                 # 单环境回放
        self.episode_length_s = 1e9                                             # 极长的回合时限，几乎不终止
