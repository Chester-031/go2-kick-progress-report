"""PPO with the two reverse-KL penalties of Ataraxos' self-play.

Sokota, Vinitsky, Hu, Fan, Kolter and Farina, "Scalable Decision Making
for Games of Imperfect Information" (arXiv 2511.07312; Ataraxos, Stratego),
Eq. 6, the move network's policy loss:

    L = -min(r A, clip(r) A) + 0.1 KL(pi_theta || pi_data) + alpha_t KL(pi_theta || magnet)

with ``pi_data`` the policy that collected the data and ``magnet`` the
uniform policy, ``alpha_t = 0.05 / t ** 0.3`` at iteration ``t``, and no
entropy bonus (the magnet term plays its part).  The Puffer football
trainer had the same two terms (commit 4e61c4a).

The Go2 policy is a diagonal Gaussian over 12 joint targets, which has no
uniform distribution to be pulled toward.  The magnet here is the policy's
own mean with wide noise, N(mean, ``magnet_std``) (RSL-RL's initial noise
std 1), so the term only pulls the action noise wider: an annealed entropy
bonus, which is what KL to uniform is for a discrete policy (log n minus
the entropy).  An earlier version used N(0, ``magnet_std``), which also
pulled every mean action toward 0, the standing pose (zero position
offset, or zero joint velocity): wherever the reward signal was weak the
2v2 robots learned to stand still (arm-A pilots: after a failed opening,
every robot moved 0.3-0.5 m in 20 s).  Both KLs are closed-form for
Gaussians, and the batch already holds ``pi_data``'s mean and std (RSL-RL
stores them for its adaptive learning rate), so no extra network runs.

``RegularizedPPO.update`` is RSL-RL 3.1's ``PPO.update`` for what this
project uses (feed-forward policy, one GPU, no RND, no symmetry) plus the
two terms.  Set ``magnet_coef`` each iteration (``magnet_coefficient``).
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from torch import nn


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


class RegularizedPPO(PPO):
    """RSL-RL PPO plus ``past_kl_coef`` KL(pi || pi_data) and
    ``magnet_coef`` KL(pi || N(mean, magnet_std)) (``magnet_kl``).  Turn a
    constructed PPO into one with ``RegularizedPPO.adopt``."""

    past_kl_coef: float
    magnet_coef: float
    magnet_std: float

    @classmethod
    def adopt(cls, algorithm: PPO, *, past_kl_coef: float, magnet_std: float) -> "RegularizedPPO":
        """Make the runner's PPO this class, keeping its policy, storage and
        optimizer (RSL-RL builds the algorithm from a class name)."""

        if algorithm.policy.is_recurrent or algorithm.rnd or algorithm.symmetry or algorithm.is_multi_gpu:
            raise ValueError("RegularizedPPO supports feed-forward, single-GPU PPO without RND or symmetry")
        algorithm.__class__ = cls
        algorithm.past_kl_coef = float(past_kl_coef)
        algorithm.magnet_coef = 0.0
        algorithm.magnet_std = float(magnet_std)
        return algorithm  # type: ignore[return-value]

    def update(self) -> dict[str, float]:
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
            self.policy.act(obs_batch)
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
