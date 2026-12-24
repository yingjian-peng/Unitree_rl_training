"""X2 visual PPO runner with local AMP checkpoint support."""

from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from .algorithms.ppo_amp import X2PPOAmp
from .networks.actor_critic import X2DepthActorCritic


class X2DepthRunner(OnPolicyRunner):
    def export_config(self, env, log_dir):
        from .exporter import export_config

        export_config(self.alg.policy, env, log_dir)

    def export_policy(self, env, log_dir):
        from .exporter import export_policy

        # Keep the original training command ranges when playing from a run directory.
        if not (Path(log_dir) / "params" / "deploy.yaml").exists():
            self.export_config(env, log_dir)
        return export_policy(self.alg.policy, Path(log_dir) / "exported")

    def _construct_algorithm(self, obs):
        policy_cfg = self.policy_cfg.copy()
        alg_cfg = self.alg_cfg.copy()
        if policy_cfg.pop("class_name") != "X2DepthActorCritic" or alg_cfg.pop("class_name") != "X2PPOAmp":
            raise ValueError("Unsupported X2 policy or algorithm.")
        if any(obs[key].shape[1:] != (4, 65) for key in ("disc", "disc_demo")):
            raise ValueError("X2 AMP requires four frames of 65 features for both motion groups.")
        policy = X2DepthActorCritic(obs, self.cfg["obs_groups"], self.env.num_actions, **policy_cfg).to(self.device)
        alg = X2PPOAmp(
            policy,
            joint_names=self.env.unwrapped.scene["robot"].joint_names,
            step_dt=self.env.unwrapped.step_dt,
            device=self.device,
            multi_gpu_cfg=self.multi_gpu_cfg,
            **alg_cfg,
        )
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        return alg

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.env.num_envs % self.alg.num_mini_batches:
            raise ValueError("X2 recurrent PPO requires num_envs divisible by num_mini_batches.")
        return super().learn(num_learning_iterations, init_at_random_ep_len)

    def train_mode(self):
        super().train_mode()
        self.alg.discriminator.train()

    def eval_mode(self):
        super().eval_mode()
        self.alg.discriminator.eval()

    def save(self, path, infos=None):
        # The base runner only initializes logger_type when learn() opens a writer.
        if self.writer is None:
            self.logger_type = None
        amp = {"discriminator": self.alg.discriminator.state_dict(), "optimizer": self.alg.disc_optimizer.state_dict()}
        super().save(path, {"infos": infos, "x2_amp": amp})

    def load(self, path, load_optimizer=True, map_location=None):
        if not load_optimizer:
            # Also accept a local policy state_dict without runner metadata.
            checkpoint = torch.load(path, map_location=map_location or "cpu", weights_only=True)
            self.alg.policy.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
            self.alg.policy.reset()
            infos = checkpoint.get("infos")
            return infos["infos"] if isinstance(infos, dict) and "x2_amp" in infos else infos

        infos = super().load(path, load_optimizer=True, map_location=map_location or "cpu")
        if not isinstance(infos, dict) or "x2_amp" not in infos:
            raise ValueError("Full X2 resume requires discriminator and optimizer states.")
        self.alg.discriminator.load_state_dict(infos["x2_amp"]["discriminator"])
        self.alg.disc_optimizer.load_state_dict(infos["x2_amp"]["optimizer"])
        self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        self.alg.policy.reset()
        return infos["infos"]
