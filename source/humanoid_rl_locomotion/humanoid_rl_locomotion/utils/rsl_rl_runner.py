"""Shared runner selection for training and playback."""


def create_runner(env, agent_cfg, log_dir=None, *, checkpoint=None):
    """Resolve only the runner selected by the task, after Isaac Sim has started."""
    name = getattr(agent_cfg, "class_name", "OnPolicyRunner")
    if name == "ParkourVisionRunner":
        from humanoid_rl_locomotion.tasks.vision.unitree.agents.runner import ParkourVisionRunner as runner_cls

        if checkpoint is not None:
            from humanoid_rl_locomotion.tasks.vision.unitree.agents.checkpoint import restore_policy_config

            restore_policy_config(agent_cfg.policy, checkpoint)
    elif name == "X2DepthRunner":
        from humanoid_rl_locomotion.tasks.vision.agibottech.agents.runner import X2DepthRunner as runner_cls
    elif name == "OnPolicyRunner":
        from rsl_rl.runners import OnPolicyRunner as runner_cls
    elif name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner as runner_cls
    else:
        raise ValueError(f"Unsupported runner class: {name}")
    return runner_cls(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
