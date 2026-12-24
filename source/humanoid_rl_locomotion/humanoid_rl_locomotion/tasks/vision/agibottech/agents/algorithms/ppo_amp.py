"""Recurrent PPO and least-squares AMP for the X2 depth task on RSL-RL 3.x."""

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from rsl_rl.algorithms import PPO

from ..networks.discriminator import X2Discriminator
from .symmetry import X2Symmetry


class X2PPOAmp(PPO):
    def __init__(self, policy, *, amp_cfg, mirror_loss_coeff, joint_names, step_dt, **kwargs):
        super().__init__(policy, **kwargs)
        # RSL-RL 5 clips actor and critic separately. Include the visual encoder,
        # GRU and action standard deviation in the actor norm on the combined 3.x policy.
        self.critic_params = list(policy.critic.parameters())
        critic_ids = {id(param) for param in self.critic_params}
        self.actor_params = [param for param in policy.parameters() if id(param) not in critic_ids]
        self.amp = amp_cfg
        self.step_dt = step_dt
        self.mirror = X2Symmetry(joint_names, self.device)
        self.mirror_loss_coeff = mirror_loss_coeff
        self.discriminator = X2Discriminator(amp_cfg["hidden_dims"]).to(self.device)
        self.disc_optimizer = torch.optim.Adam(
            [
                {"params": self.discriminator.trunk.parameters(), "weight_decay": amp_cfg["disc_trunk_weight_decay"]},
                {"params": self.discriminator.head.parameters(), "weight_decay": amp_cfg["disc_linear_weight_decay"]},
            ],
            lr=amp_cfg["disc_learning_rate"],
        )
        self.reward_sums = torch.zeros(3, device=self.device)

    def broadcast_parameters(self):
        super().broadcast_parameters()
        for tensor in self.discriminator.state_dict().values():
            torch.distributed.broadcast(tensor, src=0)

    @torch.no_grad()
    def process_env_step(self, obs, rewards, dones, extras):
        frames = obs["disc"]
        if "terminal_obs" in extras:
            terminal = extras["terminal_obs"]["disc"].to(self.device)
            frames = torch.where(dones.bool().view(-1, 1, 1), terminal, frames)
        style = self.discriminator.style_reward(frames, self.step_dt, self.amp["style_reward_scale"])
        weight = self.amp["task_style_lerp"]
        mixed = weight * rewards + (1 - weight) * style
        self.reward_sums += torch.stack((rewards.mean(), style.mean(), mixed.mean()))
        # Reuse the two AMP slots in the one-rollout storage. PPO needs pre-step
        # policy inputs, while the discriminator needs post-step (pre-reset) windows.
        index = self.storage.step
        super().process_env_step(obs, mixed, dones, extras)
        self.storage.observations["disc"][index].copy_(frames)
        self.storage.observations["disc_demo"][index].copy_(obs["disc_demo"])

    @torch.no_grad()
    def _adjust_lr(self, old_mu, old_std, mu, std):
        kl = kl_divergence(Normal(old_mu, old_std), Normal(mu, std)).sum(-1).mean()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(kl)
            kl /= self.gpu_world_size
        if self.schedule == "adaptive" and self.desired_kl is not None:
            if kl > 2 * self.desired_kl:
                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif 0 < kl < self.desired_kl / 2:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
        return kl

    def _policy_step(self, batch):
        obs, actions, values, advantages, returns, old_logp, old_mu, old_std, hidden, masks = batch
        n = actions.size(1)
        if self.normalize_advantage_per_mini_batch:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        obs, actions, masks, hidden = self.mirror.augment(obs, actions, masks, hidden)
        values, advantages, returns, old_logp = (
            torch.cat((x, x), dim=1) for x in (values, advantages, returns, old_logp)
        )
        self.policy.act(obs, masks=masks, hidden_state=hidden[0])
        predicted = self.policy.evaluate(obs, masks=masks, hidden_state=hidden[1])
        means = self.policy.action_mean
        # The GRU has already unpadded to [time, 2 * environments, ...].
        kl = self._adjust_lr(old_mu, old_std, means[:, :n], self.policy.action_std[:, :n])
        entropy = self.policy.entropy[:, :n].mean()
        target = self.mirror.joints(means[:, :n].detach())
        mirror_loss = nn.functional.mse_loss(means[:, n:], target)
        logp = self.policy.get_actions_log_prob(actions)
        ratio = (logp - old_logp.squeeze(-1)).exp()
        clipped = ratio.clamp(1 - self.clip_param, 1 + self.clip_param)
        advantage = advantages.squeeze(-1)
        surrogate = -torch.minimum(ratio * advantage, clipped * advantage).mean()
        error = (predicted - returns).square()
        if self.use_clipped_value_loss:
            limited = values + (predicted - values).clamp(-self.clip_param, self.clip_param)
            error = torch.maximum(error, (limited - returns).square())
        value_loss = error.mean()
        loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy
        loss += self.mirror_loss_coeff * mirror_loss
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm, error_if_nonfinite=True)
        nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        return torch.stack((value_loss, surrogate, entropy, mirror_loss, kl)).detach()

    def _disc_step(self, agent, demo):
        disc = self.discriminator
        loss, penalty, fake, real = disc.loss(agent, demo, self.amp["grad_penalty_scale"])
        self.disc_optimizer.zero_grad()
        (loss + penalty).backward()
        if self.is_multi_gpu:
            for param in disc.parameters():
                torch.distributed.all_reduce(param.grad)
                param.grad /= self.gpu_world_size
            samples = [torch.empty_like(agent) for _ in range(self.gpu_world_size)]
            torch.distributed.all_gather(samples, agent)
            agent = torch.cat(samples)
        nn.utils.clip_grad_norm_(disc.parameters(), self.amp["disc_max_grad_norm"], error_if_nonfinite=True)
        self.disc_optimizer.step()
        disc.normalizer.update(agent.reshape(-1, 65))
        return torch.stack((loss.detach(), penalty.detach(), fake, real))

    def _update_discriminator(self):
        disc = self.discriminator
        agent = self.storage.observations["disc"].flatten(0, 1)
        demo = self.storage.observations["disc_demo"].flatten(0, 1)
        totals = torch.zeros(4, device=self.device)
        updates = 0
        for epoch in range(self.num_learning_epochs):
            agent_ids = torch.randperm(len(agent), device=self.device).chunk(self.num_mini_batches)
            demo_ids = torch.randperm(len(demo), device=self.device).chunk(self.num_mini_batches)
            for i, (a, d) in enumerate(zip(agent_ids, demo_ids)):
                index = epoch * self.num_mini_batches + i
                if index % self.amp["disc_update_interval"] == 0:
                    totals += self._disc_step(agent[a], demo[d])
                    updates += 1
                else:
                    with torch.no_grad():
                        totals[2] += disc(disc.normalize(agent[a])).mean()
                        totals[3] += disc(disc.normalize(demo[d])).mean()
        totals[:2] /= updates
        totals[2:] /= self.num_learning_epochs * self.num_mini_batches
        metrics = dict(
            zip(("amp/disc_loss", "amp/disc_grad_penalty", "amp/disc_score", "amp/disc_demo_score"), totals.tolist())
        )
        metrics["amp/disc_updates"] = updates
        return metrics

    def update(self):
        if self.storage.num_envs % self.num_mini_batches:
            raise ValueError("X2 recurrent PPO requires num_envs divisible by num_mini_batches.")
        if self.storage.step != self.storage.num_transitions_per_env:
            raise RuntimeError("X2 AMP requires a complete rollout.")
        totals = torch.zeros(5, device=self.device)
        for batch in self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            totals += self._policy_step(batch)
        totals /= self.num_mini_batches * self.num_learning_epochs
        metrics = dict(zip(("value_function", "surrogate", "entropy", "symmetry", "kl"), totals.tolist()))
        metrics.update(self._update_discriminator())
        rewards = self.reward_sums / self.storage.step
        metrics.update(zip(("amp/task_reward", "amp/style_reward", "amp/mixed_reward"), rewards.tolist()))
        self.reward_sums.zero_()
        self.storage.clear()
        return metrics
