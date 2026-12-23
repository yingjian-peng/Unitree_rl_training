from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv



# ===================================================================================================
# 关节零位随机化，模拟标定偏差并同步位置动作的偏置
# ManagerBasedEnv: 该函数适用于基于管理器的强化学习环境实例，用于对每个环境中的关节默认位置进行随机化
# env_ids: 指定需要随机化的环境索引，若为 None 则对所有环境进行随机化
# asset_cfg: 场景中刚体或关节的配置，用于指定需要随机化的对象
# pos_distribution_params: 用于关节默认位置随机化的分布参数，通常为均值和方差或上下界
# operation: 指定随机化操作类型，可选 "add"（叠加偏移）、"scale"（按比例缩放）或 "abs"（直接替换）
# distribution: 指定采样分布类型，可选 "uniform"（均匀分布）、"log_uniform"（对数均匀分布）或 "gaussian"（高斯分布）
# ===================================================================================================
def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    asset: Articulation = env.scene[asset_cfg.name]                         # 获取场景中指定名称的刚体或关节资产实例
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0]) # 保留第一个环境的标称关节角，供部署参数导出

    if env_ids is None:                                                     # 若未指定环境索引，则默认选中所有并行环境
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    if asset_cfg.joint_ids == slice(None):                                  # 选中全部关节时沿用切片
        joint_ids = slice(None)
    else:                                                                   # 否则根据配置的关节 ID 列表在资产所在设备上构造关节索引张量
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:                                 # 若提供了关节默认位置的分布参数，则进行随机化处理
        pos = asset.data.default_joint_pos.to(asset.device).clone()         # 克隆当前关节默认位置，用于在不修改原始数据的情况下进行随机化操作
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]                                            # 根据环境索引和关节索引选取对应的随机化结果

        if env_ids != slice(None) and joint_ids != slice(None):             # 若环境索引和关节索引均为张量，则将环境索引扩展为二维，以便与关节索引广播匹配，确保正确赋值
            env_ids = env_ids[:, None]
        
        asset.data.default_joint_pos[env_ids, joint_ids] = pos              # 将随机化后的关节默认位置写回资产数据
        env.action_manager.get_term("JointPositionAction")._offset[env_ids, joint_ids] = pos    # 同步更新位置动作内部缓存的默认偏置



# ===================================================================================================
# 刚体质心随机化，在初始化阶段向指定刚体的质心位置叠加偏移
# env: 管理环境实例，提供对场景中资产的访问和操作
# env_ids: 指定要随机化的环境索引，若为 None 则随机化所有环境
# com_range: 刚体质心偏移范围字典，包含 "x"、"y"、"z" 三个方向的最小值和最大值
# asset_cfg: 场景中刚体资产的配置，包含刚体 ID 列表或切片
# 返回值: 无，函数直接修改资产的质心数据。
# ===================================================================================================
def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # 每个环境采样一组 X、Y、Z 位移（m），同一环境内选中的刚体共用这组偏移
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # 在当前质心数据的前三个位置分量上叠加偏移，保留姿态分量
    coms = asset.root_physx_view.get_coms().clone()
    coms[:, body_ids, :3] += rand_samples
    asset.root_physx_view.set_coms(coms, env_ids)




