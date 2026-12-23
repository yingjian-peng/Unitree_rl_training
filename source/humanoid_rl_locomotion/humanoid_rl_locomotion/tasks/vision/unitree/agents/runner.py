"""Construct the visual policy locally without modifying RSL-RL's class namespace."""

from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from .actor_critic import ParkourActorCritic
from .amp_ppo import AmpPPO


class ParkourVisionRunner(OnPolicyRunner):
    def export_config(self, env, log_dir):
        from .exporter import export_config

        export_config(env, log_dir)

    def export_policy(self, env, log_dir):
        from pathlib import Path
        from .exporter import export_models

        export_models(self.alg.policy, Path(log_dir) / "exported")
        self.export_config(env, log_dir)

    def _construct_algorithm(self, obs):
        policy_cfg = self.policy_cfg.copy()
        alg_cfg = self.alg_cfg.copy()
        if policy_cfg.pop("class_name") != "ParkourActorCritic" or alg_cfg.pop("class_name") != "PPO":
            raise ValueError("ParkourVisionRunner requires ParkourActorCritic and PPO")
        if alg_cfg.get("rnd_cfg") or alg_cfg.get("symmetry_cfg"):
            raise ValueError("Vision PPO does not support RND or symmetry augmentation")
        policy = ParkourActorCritic(obs, self.cfg["obs_groups"], self.env.num_actions, **policy_cfg).to(self.device)
        amp = self.cfg["amp"]
        keys = {"amp_policy", "amp_reference"}.intersection(obs.keys())
        if keys and (len(keys) != 2 or any(obs[key].shape != (self.env.num_envs, 670) for key in keys)):
            raise ValueError("Parkour AMP needs two [N, 670] motion groups")
        # Playback does not load the motion library or construct a discriminator.
        algorithm = PPO
        if amp["enabled"] and keys:
            algorithm = AmpPPO
            alg_cfg["amp"] = amp
        alg = algorithm(policy, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **alg_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        return alg

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.cfg["amp"]["enabled"] and not isinstance(self.alg, AmpPPO):
            raise RuntimeError("AMP training requires the training environment with both motion groups")
        return super().learn(num_learning_iterations, init_at_random_ep_len)

    def save(self, path, infos=None):
        if isinstance(self.alg, AmpPPO):
            infos = {
                "infos": infos,
                "parkour_amp": {
                    "discriminator": self.alg.discriminator.state_dict(),
                    "optimizer": self.alg.discriminator_optimizer.state_dict(),
                },
            }
        super().save(path, infos)

    def load(self, path, load_optimizer=True, map_location=None):
        # Adam step counters stay on CPU. PyTorch moves moments to the parameter device.
        infos = super().load(path, load_optimizer, map_location or "cpu")
        if load_optimizer:
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        if isinstance(infos, dict) and "parkour_amp" in infos:
            state = infos["parkour_amp"]
            if isinstance(self.alg, AmpPPO):
                self.alg.discriminator.load_state_dict(state["discriminator"])
                if load_optimizer:
                    self.alg.discriminator_optimizer.load_state_dict(state["optimizer"])
            return infos["infos"]
        if isinstance(self.alg, AmpPPO) and load_optimizer:
            raise ValueError("Missing AMP state for resume. Use load_optimizer=False for policy-only initialization.")
        return infos
