"""PPO with the two reverse-KL penalties of Ataraxos' self-play.

Sokota, Vinitsky, Hu, Fan, Kolter and Farina, "Scalable Decision Making
for Games of Imperfect Information" (arXiv 2511.07312; Ataraxos, Stratego),
Eq. 6, the move network's policy loss:

    L = -min(r A, clip(r) A) + 0.1 KL(pi_theta || pi_data) + alpha_t KL(pi_theta || magnet)
"""

from __future__ import annotations

import math
import os

import torch
import torch.distributed as dist
from rsl_rl.algorithms import PPO
from torch import nn

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_2PI_E = 0.5 + _HALF_LOG_2PI


def gaussian_kl(mean: torch.Tensor, std: torch.Tensor, other_mean: torch.Tensor, other_std: torch.Tensor) -> torch.Tensor:
    """``[n]`` KL(N(mean, std) || N(other_mean, other_std)) of diagonal
    Gaussians, summed over the last dimension."""

    return torch.sum(
        torch.log(other_std / std) + (std.square() + (mean - other_mean).square()) / (2.0 * other_std.square()) - 0.5,
        dim=-1,
    )


def magnet_kl(mean: torch.Tensor, std: torch.Tensor, magnet_std: float) -> torch.Tensor:
    """``[n]`` KL(N(mean, std) || N(mean, magnet_std)): the magnet sits on
    the policy's own mean, so only the noise is pulled (toward
    ``magnet_std``); the mean gets no gradient."""

    return gaussian_kl(mean.detach(), std, mean.detach(), torch.full_like(std, magnet_std))


def magnet_coefficient(iteration: int, base: float, power: float) -> float:
    """Ataraxos' annealed magnet weight ``base / iteration ** power``."""

    return base / max(1, iteration) ** power


def _ppo_loss_core(
    mean: torch.Tensor,
    std_param: torch.Tensor,
    value_batch: torch.Tensor,
    actions_batch: torch.Tensor,
    target_values_batch: torch.Tensor,
    advantages_batch: torch.Tensor,
    returns_batch: torch.Tensor,
    old_actions_log_prob_batch: torch.Tensor,
    old_mu_batch: torch.Tensor,
    old_sigma_batch: torch.Tensor,
    clip_param: float,
    value_loss_coef: float,
    entropy_coef: float,
    past_kl_coef: float,
    magnet_coef: float | torch.Tensor,
    magnet_std: float,
    use_clipped_value_loss: bool,
    normalize_adv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form diagonal-Gaussian PPO + reverse-KL loss (no Normal object, no unused sample)."""

    if normalize_adv:
        advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

    std = std_param.unsqueeze(0)  # [1, A] broadcasts against [B, A]
    log_std = torch.log(std)
    inv_std = 1.0 / std
    log_prob = (-0.5 * ((actions_batch - mean) * inv_std).square() - log_std - _HALF_LOG_2PI).sum(dim=-1)
    entropy_mean = (_HALF_LOG_2PI_E + log_std).sum(dim=-1).mean()

    # Adaptive KL: KL(old || new)
    kl_mean = torch.sum(
        log_std - torch.log(old_sigma_batch)
        + (old_sigma_batch.square() + (old_mu_batch - mean).square()) * (0.5 * inv_std.square())
        - 0.5,
        dim=-1,
    ).mean()

    ratio = torch.exp(log_prob - old_actions_log_prob_batch.squeeze(-1))
    adv = advantages_batch.squeeze(-1)
    surrogate_loss = torch.maximum(
        -adv * ratio,
        -adv * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param),
    ).mean()

    if use_clipped_value_loss:
        value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-clip_param, clip_param)
        value_loss = torch.maximum(
            (value_batch - returns_batch).square(),
            (value_clipped - returns_batch).square(),
        ).mean()
    else:
        value_loss = (returns_batch - value_batch).square().mean()

    inv_old_var = 0.5 / old_sigma_batch.square()
    past_kl = torch.sum(
        torch.log(old_sigma_batch) - log_std
        + (std.square() + (mean - old_mu_batch).square()) * inv_old_var
        - 0.5,
        dim=-1,
    ).mean()

    # KL(N(mean, std) || N(mean, magnet_std)) depends only on std.
    inv_mag_var = 0.5 / (magnet_std * magnet_std)
    noise_kl = torch.sum(math.log(magnet_std) - log_std + std.square() * inv_mag_var - 0.5, dim=-1).mean()

    loss = (
        surrogate_loss
        + value_loss_coef * value_loss
        - entropy_coef * entropy_mean
        + past_kl_coef * past_kl
        + magnet_coef * noise_kl
    )
    return loss, value_loss, surrogate_loss, entropy_mean, past_kl, noise_kl, kl_mean


def _update_adaptive_lr_gpu(lr_t: torch.Tensor, kl_mean: torch.Tensor, desired_kl: float) -> None:
    """Sync-free GPU update of scalar adaptive learning-rate tensor."""

    hi = kl_mean > (desired_kl * 2.0)
    lo = (kl_mean < (desired_kl * 0.5)) & (kl_mean > 0.0)
    new_lr = torch.where(
        hi,
        (lr_t / 1.5).clamp(min=1.0e-5),
        torch.where(lo, (lr_t * 1.5).clamp(max=1.0e-2), lr_t),
    )
    lr_t.copy_(new_lr)


class RegularizedPPO(PPO):
    """RSL-RL PPO plus ``past_kl_coef`` KL(pi || pi_data) and
    ``magnet_coef`` KL(pi || N(mean, magnet_std)) (``magnet_kl``).  Turn a
    constructed PPO into one with ``RegularizedPPO.adopt``."""

    past_kl_coef: float
    magnet_coef: float
    magnet_std: float
    use_bf16: bool

    @classmethod
    def adopt(
        cls,
        algorithm: PPO,
        *,
        past_kl_coef: float,
        magnet_std: float,
        use_compile: bool = True,
        use_bf16: bool = False,
        world_size: int = 1,
        dist_backend: str = "",
    ) -> "RegularizedPPO":
        """Make the runner's PPO this class, keeping its policy, storage and
        optimizer (RSL-RL builds the algorithm from a class name)."""

        if algorithm.policy.is_recurrent or algorithm.rnd or algorithm.symmetry or algorithm.is_multi_gpu:
            raise ValueError("RegularizedPPO supports feed-forward, single-GPU PPO without RND or symmetry")
        algorithm.__class__ = cls
        algorithm.past_kl_coef = float(past_kl_coef)
        algorithm.magnet_coef = 0.0
        algorithm.magnet_std = float(magnet_std)
        algorithm.use_bf16 = bool(use_bf16)
        algorithm.world_size = int(world_size)
        algorithm._ddp_use_nccl = (dist_backend == "nccl")

        device = next(algorithm.policy.parameters()).device
        is_cuda = device.type == "cuda"
        algorithm._magnet_coef_t = torch.zeros((), dtype=torch.float32, device=device)
        algorithm._lr_t = torch.tensor(float(algorithm.learning_rate), dtype=torch.float32, device=device)
        algorithm._fused_tensor_lr = False

        if algorithm.world_size > 1:
            algorithm._ddp_params = [p for p in algorithm.policy.parameters() if p.requires_grad]
            n_elem = sum(p.numel() for p in algorithm._ddp_params)
            algorithm._ddp_grad_gpu = torch.empty(n_elem, dtype=torch.float32, device=device)
            algorithm._ddp_grad_cpu = (
                None
                if algorithm._ddp_use_nccl
                else torch.empty(n_elem, dtype=torch.float32, pin_memory=is_cuda)
            )
        else:
            algorithm._ddp_params = []
            algorithm._ddp_grad_gpu = None
            algorithm._ddp_grad_cpu = None

        if is_cuda and isinstance(algorithm.optimizer, torch.optim.Adam):
            try:
                algorithm.optimizer = torch.optim.Adam(
                    algorithm.policy.parameters(), lr=float(algorithm.learning_rate), fused=True
                )
                algorithm._fused_tensor_lr = True
            except Exception:
                algorithm._fused_tensor_lr = False

        compile_on = bool(use_compile) and is_cuda and os.environ.get("ROBOT_SOCCER_COMPILE", "1") != "0"
        algorithm._fast_scalar_gaussian = (
            not algorithm.policy.state_dependent_std
            and algorithm.policy.noise_std_type == "scalar"
            and not getattr(algorithm.policy, "actor_obs_normalization", False)
            and not getattr(algorithm.policy, "critic_obs_normalization", False)
            and list(algorithm.policy.obs_groups.get("policy", ())) == ["policy"]
            and list(algorithm.policy.obs_groups.get("critic", ())) == ["policy"]
        )

        actor = algorithm.policy.actor
        critic = algorithm.policy.critic
        std_param = algorithm.policy.std
        use_amp = bool(use_bf16) and is_cuda
        clip_param = float(algorithm.clip_param)
        v_coef = float(algorithm.value_loss_coef)
        e_coef = float(algorithm.entropy_coef)
        p_coef = float(algorithm.past_kl_coef)
        m_std = float(algorithm.magnet_std)
        clip_v = bool(algorithm.use_clipped_value_loss)
        norm_adv = bool(algorithm.normalize_advantage_per_mini_batch)

        def _fwd_loss_eager(
            obs_b: torch.Tensor,
            act_b: torch.Tensor,
            tval_b: torch.Tensor,
            adv_b: torch.Tensor,
            ret_b: torch.Tensor,
            olp_b: torch.Tensor,
            omu_b: torch.Tensor,
            osig_b: torch.Tensor,
            magnet_coef_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean = actor(obs_b).float()
                    val_b = critic(obs_b).float()
            else:
                mean = actor(obs_b)
                val_b = critic(obs_b)
            return _ppo_loss_core(
                mean,
                std_param,
                val_b,
                act_b,
                tval_b,
                adv_b,
                ret_b,
                olp_b,
                omu_b,
                osig_b,
                clip_param,
                v_coef,
                e_coef,
                p_coef,
                magnet_coef_t,
                m_std,
                clip_v,
                norm_adv,
            )

        def _fast_act_eager(obs_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean = actor(obs_tensor).float()
                    values = critic(obs_tensor).float()
            else:
                mean = actor(obs_tensor)
                values = critic(obs_tensor)
            std = std_param.unsqueeze(0)
            noise = torch.randn_like(mean)
            actions = mean + noise * std
            log_prob = (-0.5 * noise.square() - torch.log(std) - _HALF_LOG_2PI).sum(dim=-1)
            return actions, mean, values, log_prob

        def _critic_only_eager(obs_tensor: torch.Tensor) -> torch.Tensor:
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return critic(obs_tensor).float()
            return critic(obs_tensor)

        if compile_on and algorithm._fast_scalar_gaussian:
            algorithm._fwd_loss_fn = torch.compile(_fwd_loss_eager, mode="default")
            algorithm._fast_act_fn = torch.compile(_fast_act_eager, mode="default")
            algorithm._critic_fn = torch.compile(_critic_only_eager, mode="default")
        else:
            algorithm._fwd_loss_fn = _fwd_loss_eager
            algorithm._fast_act_fn = _fast_act_eager
            algorithm._critic_fn = _critic_only_eager
        return algorithm  # type: ignore[return-value]

    def fast_act(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        """Fused rollout inference without TensorDict or Normal object allocation."""

        actions, mean, values, log_prob = self._fast_act_fn(obs_tensor)
        self._fast_step_obs = obs_tensor
        self._fast_step_actions = actions
        self._fast_step_values = values
        self._fast_step_log_prob = log_prob
        self._fast_step_mean = mean
        return actions

    def fast_store(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        """Write one rollout transition directly into RolloutStorage buffers."""

        st = self.storage
        step = st.step
        st.observations["policy"][step].copy_(self._fast_step_obs)
        st.actions[step].copy_(self._fast_step_actions)
        st.rewards[step].copy_(rewards.view(-1, 1))
        st.dones[step].copy_(dones.view(-1, 1))
        st.values[step].copy_(self._fast_step_values)
        st.actions_log_prob[step].copy_(self._fast_step_log_prob.view(-1, 1))
        st.mu[step].copy_(self._fast_step_mean)
        st.sigma[step].copy_(self.policy.std)
        st.step = step + 1

    def _ddp_all_reduce_inplace(self, tensor: torch.Tensor, *, average: bool = False) -> torch.Tensor:
        """All-reduce ``tensor`` across DDP ranks (NCCL on GPU or Gloo via CPU)."""

        if self.world_size <= 1:
            return tensor
        if self._ddp_use_nccl:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        else:
            cpu_buf = tensor.detach().cpu()
            dist.all_reduce(cpu_buf, op=dist.ReduceOp.SUM)
            tensor.copy_(cpu_buf)
        if average:
            tensor.mul_(1.0 / self.world_size)
        return tensor

    def _ddp_sync_grads(self) -> None:
        """Pack, all-reduce, average, and unpack policy gradients in 1 flat buffer."""

        if self.world_size <= 1:
            return
        buf = self._ddp_grad_gpu
        assert buf is not None
        offset = 0
        for p in self._ddp_params:
            n = p.numel()
            if p.grad is not None:
                buf[offset : offset + n].copy_(p.grad.view(-1))
            else:
                buf[offset : offset + n].zero_()
            offset += n
        if self._ddp_use_nccl:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        else:
            cpu_buf = self._ddp_grad_cpu
            assert cpu_buf is not None
            cpu_buf.copy_(buf)
            dist.all_reduce(cpu_buf, op=dist.ReduceOp.SUM)
            buf.copy_(cpu_buf, non_blocking=False)
        buf.mul_(1.0 / self.world_size)
        offset = 0
        for p in self._ddp_params:
            n = p.numel()
            if p.grad is not None:
                p.grad.view(-1).copy_(buf[offset : offset + n])
            offset += n

    def fast_compute_returns(self, obs_tensor: torch.Tensor) -> None:
        last_values = self._critic_fn(obs_tensor).detach()
        if self.world_size <= 1:
            self.storage.compute_returns(
                last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
            )
            return
        self.storage.compute_returns(last_values, self.gamma, self.lam, normalize_advantage=False)
        if not self.normalize_advantage_per_mini_batch:
            adv = self.storage.advantages
            stats = torch.tensor(
                [float(adv.double().sum()), float((adv.double() * adv.double()).sum()), float(adv.numel())],
                dtype=torch.float64,
                device=adv.device,
            )
            self._ddp_all_reduce_inplace(stats, average=False)
            total_sum, total_sq, total_n = stats.tolist()
            mean = total_sum / max(1.0, total_n)
            var = max(0.0, (total_sq - total_sum * total_sum / max(1.0, total_n)) / max(1.0, total_n - 1.0))
            adv.sub_(mean).div_(math.sqrt(var) + 1e-8)

    def _update_fast(self) -> dict[str, float]:
        device = next(self.policy.parameters()).device
        totals = torch.zeros(5, device=device, dtype=torch.float64)
        st = self.storage
        obs_all = st.observations["policy"].flatten(0, 1)
        actions_all = st.actions.flatten(0, 1)
        values_all = st.values.flatten(0, 1)
        returns_all = st.returns.flatten(0, 1)
        advantages_all = st.advantages.flatten(0, 1)
        old_log_prob_all = st.actions_log_prob.flatten(0, 1)
        old_mu_all = st.mu.flatten(0, 1)
        old_sigma_all = st.sigma.flatten(0, 1)

        batch_size = obs_all.shape[0]
        mini_batch_size = batch_size // self.num_mini_batches
        adaptive = self.desired_kl is not None and self.schedule == "adaptive"

        # Update 0-D GPU tensor so torch.compile never recompiles on changing magnet_coef.
        self._magnet_coef_t.fill_(float(self.magnet_coef))
        use_tensor_lr = adaptive and getattr(self, "_fused_tensor_lr", False) and device.type == "cuda"
        if use_tensor_lr:
            self._lr_t.fill_(float(self.learning_rate))
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self._lr_t

        try:
            for _ in range(self.num_learning_epochs):
                indices = torch.randperm(batch_size, device=device)
                for i in range(self.num_mini_batches):
                    idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
                    loss, v_loss, s_loss, ent, p_kl, n_kl, kl_mean = self._fwd_loss_fn(
                        obs_all[idx],
                        actions_all[idx],
                        values_all[idx],
                        advantages_all[idx],
                        returns_all[idx],
                        old_log_prob_all[idx],
                        old_mu_all[idx],
                        old_sigma_all[idx],
                        self._magnet_coef_t,
                    )

                    if adaptive:
                        kl_ref = kl_mean.detach()
                        if self.world_size > 1:
                            kl_ref = kl_ref.clone()
                            self._ddp_all_reduce_inplace(kl_ref, average=True)
                        if use_tensor_lr:
                            with torch.no_grad():
                                _update_adaptive_lr_gpu(self._lr_t, kl_ref, float(self.desired_kl))
                        else:
                            kl_val = float(kl_ref)
                            if kl_val > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif self.desired_kl / 2.0 > kl_val > 0.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                            for param_group in self.optimizer.param_groups:
                                param_group["lr"] = self.learning_rate

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.world_size > 1:
                        self._ddp_sync_grads()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.optimizer.step()

                    with torch.no_grad():
                        totals[0] += v_loss.detach()
                        totals[1] += s_loss.detach()
                        totals[2] += ent.detach()
                        totals[3] += p_kl.detach()
                        totals[4] += n_kl.detach()
        finally:
            if use_tensor_lr:
                # Sync once per iteration so checkpoints & callers see a plain Python float.
                self.learning_rate = float(self._lr_t.item())
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

        st.clear()
        if self.world_size > 1:
            self._ddp_all_reduce_inplace(totals, average=True)
        updates = self.num_learning_epochs * self.num_mini_batches
        vals = (totals / updates).tolist()
        return {
            "value_function": vals[0],
            "surrogate": vals[1],
            "entropy": vals[2],
            "past_kl": vals[3],
            "magnet_kl": vals[4],
        }

    def update(self) -> dict[str, float]:
        if getattr(self, "_fast_scalar_gaussian", False):
            return self._update_fast()
        totals = {"value_function": 0.0, "surrogate": 0.0, "entropy": 0.0, "past_kl": 0.0, "magnet_kl": 0.0}
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            _hidden_states_batch,
            _masks_batch,
        ) in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)
            actor_obs = self.policy.actor_obs_normalizer(self.policy.get_actor_obs(obs_batch))
            self.policy._update_distribution(actor_obs)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl_mean = torch.mean(gaussian_kl(old_mu_batch, old_sigma_batch, mu_batch, sigma_batch))
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif self.desired_kl / 2.0 > kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            advantages = torch.squeeze(advantages_batch)
            surrogate_loss = torch.max(
                -advantages * ratio, -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            ).mean()
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss = torch.max(
                    (value_batch - returns_batch).pow(2), (value_clipped - returns_batch).pow(2)
                ).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()
            past_kl = gaussian_kl(mu_batch, sigma_batch, old_mu_batch, old_sigma_batch).mean()
            noise_kl = magnet_kl(mu_batch, sigma_batch, self.magnet_std).mean()
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + self.past_kl_coef * past_kl
                + self.magnet_coef * noise_kl
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            totals["value_function"] += value_loss.item()
            totals["surrogate"] += surrogate_loss.item()
            totals["entropy"] += entropy_batch.mean().item()
            totals["past_kl"] += past_kl.item()
            totals["magnet_kl"] += noise_kl.item()

        self.storage.clear()
        updates = self.num_learning_epochs * self.num_mini_batches
        return {name: value / updates for name, value in totals.items()}
