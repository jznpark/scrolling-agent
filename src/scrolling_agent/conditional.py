"""Networks for the parameter-conditional policy (test D): FiLM conditioning and PopArt value normalisation.

The observation ends with `theta_dim` theta features (`theta.ConditionalEnv`).

- FiLM (Perez et al. 2018): every hidden layer of the policy and value MLPs is modulated by theta,
  h = act((1 + gamma(theta)) * (W x + b) + beta(theta)). gamma and beta start at zero, so an untrained FiLM
  network equals the plain MLP.
- PopArt (van Hasselt et al. 2016): the value head predicts a normalised value; its output is
  sigma * (w h + b) + mu with running statistics of the return targets. When the statistics change, w and b are
  rescaled so the output is preserved. The value loss is taken in normalised units (SB3's loss / sigma^2),
  so its size does not depend on the reward scale of a given theta.
- `PopArtMaskablePPO` updates the statistics from each rollout before the usual MaskablePPO update.
"""

from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn


class FiLMMLP(nn.Module):
    def __init__(self, in_dim: int, theta_dim: int, widths: list[int], activation_fn: type[nn.Module],
                 film: bool, cond_hidden: int = 64):
        super().__init__()
        self.theta_dim = theta_dim
        self.layers = nn.ModuleList()
        self.films = nn.ModuleList()
        self.act = activation_fn()
        last = in_dim
        for width in widths:
            self.layers.append(nn.Linear(last, width))
            if film:
                self.films.append(nn.Sequential(nn.Linear(theta_dim, cond_hidden), activation_fn(),
                                                nn.Linear(cond_hidden, 2 * width)))
            last = width
        self.out_dim = last

    def zero_film_outputs(self) -> None:
        for gen in self.films:
            nn.init.zeros_(gen[-1].weight)
            nn.init.zeros_(gen[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        theta = x[..., -self.theta_dim:]
        h = x
        for k, layer in enumerate(self.layers):
            h = layer(h)
            if self.films:
                gamma, beta = self.films[k](theta).chunk(2, dim=-1)
                h = (1.0 + gamma) * h + beta
            h = self.act(h)
        return h


class FiLMExtractor(nn.Module):
    """Drop-in for SB3's MlpExtractor with separate (non-shared) policy and value networks."""

    def __init__(self, feature_dim: int, theta_dim: int, net_arch, activation_fn: type[nn.Module], film: bool):
        super().__init__()
        pi, vf = (net_arch.get("pi", []), net_arch.get("vf", [])) if isinstance(net_arch, dict) else (net_arch, net_arch)
        self.policy_net = FiLMMLP(feature_dim, theta_dim, list(pi), activation_fn, film)
        self.value_net = FiLMMLP(feature_dim, theta_dim, list(vf), activation_fn, film)
        self.latent_dim_pi = self.policy_net.out_dim
        self.latent_dim_vf = self.value_net.out_dim

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class PopArtHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("nu", torch.ones(1))      # running second moment
        self.register_buffer("count", torch.zeros(1))  # updates so far (the first one takes the batch statistics)

    @property
    def sigma(self) -> torch.Tensor:
        return torch.sqrt(torch.clamp(self.nu - self.mu ** 2, min=1e-8)).clamp(1e-4, 1e6)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.sigma * self.linear(h) + self.mu

    @torch.no_grad()
    def update(self, targets: torch.Tensor, beta: float) -> None:
        """Move mu / nu toward the targets' statistics and keep every output unchanged (preserve outputs)."""
        targets = targets.flatten().to(self.mu.dtype)
        b = 1.0 if self.count.item() == 0 else beta
        old_mu, old_sigma = self.mu.clone(), self.sigma.clone()
        self.mu.mul_(1 - b).add_(b * targets.mean())
        self.nu.mul_(1 - b).add_(b * (targets ** 2).mean())
        self.count.add_(1)
        new_sigma = self.sigma
        self.linear.weight.mul_(old_sigma / new_sigma)
        self.linear.bias.copy_((old_sigma * self.linear.bias + old_mu - self.mu) / new_sigma)


class FiLMPolicy(MaskableActorCriticPolicy):
    """MaskablePPO policy whose MLPs see theta through FiLM and whose value head is PopArt (each optional)."""

    def __init__(self, *args, theta_dim: int = 1, film: bool = True, popart: bool = True, **kwargs):
        self.theta_dim, self.film, self.popart = theta_dim, film, popart
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = FiLMExtractor(self.features_dim, self.theta_dim, self.net_arch, self.activation_fn,
                                           self.film)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        if self.popart:
            self.value_net = PopArtHead(self.mlp_extractor.latent_dim_vf)
            if self.ortho_init:
                self.value_net.apply(lambda m: self.init_weights(m, gain=1))
        # orthogonal init above also hit the FiLM generators: start them at gamma = beta = 0 again
        self.mlp_extractor.policy_net.zero_film_outputs()
        self.mlp_extractor.value_net.zero_film_outputs()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> dict:
        return {**super()._get_constructor_parameters(),
                "theta_dim": self.theta_dim, "film": self.film, "popart": self.popart}


class PopArtMaskablePPO(MaskablePPO):
    """MaskablePPO that updates a PopArt value head from each rollout and scales the value loss by 1 / sigma^2."""

    popart_beta: float = 0.1

    def train(self) -> None:
        head = self.policy.value_net
        if isinstance(head, PopArtHead):
            if not hasattr(self, "vf_coef_base"):
                self.vf_coef_base = self.vf_coef  # saved with the model, so a resumed run keeps it
            head.update(torch.as_tensor(np.asarray(self.rollout_buffer.returns)), self.popart_beta)
            sigma = float(head.sigma)
            self.vf_coef = self.vf_coef_base / sigma ** 2
            self.logger.record("popart/mu", float(head.mu))
            self.logger.record("popart/sigma", sigma)
        super().train()
