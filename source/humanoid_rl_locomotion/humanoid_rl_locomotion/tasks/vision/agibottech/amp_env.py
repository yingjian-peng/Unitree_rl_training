"""X2 reference sampling and terminal AMP observations on the native Isaac Lab step loop."""

from isaaclab.envs import ManagerBasedRLEnv

from .mdp.motion import X2Motion


class X2AmpEnv(ManagerBasedRLEnv):
    def load_managers(self):
        self.motion = X2Motion(self.cfg.motion_dir, self.scene["robot"], self.num_envs, self.device, self.step_dt)
        self._stepping = False
        super().load_managers()

    def _reset_idx(self, env_ids):
        if self._stepping and len(env_ids):
            # Capture all rows after physics. The observation term appends at most once per step,
            # so the post-reset read replaces only the rows that started a new episode.
            self.extras["terminal_obs"] = {"disc": self.observation_manager.compute_group("disc")}
        else:
            self.extras.pop("terminal_obs", None)
        super()._reset_idx(env_ids)

    def step(self, action):
        self.extras.pop("terminal_obs", None)
        # Only observations consume this sample. Reset events replace it for done rows.
        self.motion.sample()
        self._stepping = True
        try:
            return super().step(action)
        finally:
            self._stepping = False
