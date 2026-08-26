"""Recurrent State-Space Model (RSSM) with ConvGRU for Dreamer world model."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from planetary_imaging.harmonization.config import RSSMConfig


class RSSMState(NamedTuple):
    """State of the RSSM."""

    deter: torch.Tensor
    stoch: torch.Tensor
    logits: torch.Tensor


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell with LayerNorm."""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        self.conv_r = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding)
        self.conv_z = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding)
        self.conv_n = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding)
        self.norm_r = nn.GroupNorm(1, hidden_dim)
        self.norm_z = nn.GroupNorm(1, hidden_dim)
        self.norm_n = nn.GroupNorm(1, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Forward pass of the ConvGRU cell."""
        xh = torch.cat([x, h], dim=1)
        reset = torch.sigmoid(self.norm_r(self.conv_r(xh)))
        update = torch.sigmoid(self.norm_z(self.conv_z(xh)))
        xrh = torch.cat([x, reset * h], dim=1)
        candidate = torch.tanh(self.norm_n(self.conv_n(xrh)))
        h_new = (1 - update) * h + update * candidate
        return h_new


class RSSM(nn.Module):
    """Recurrent State-Space Model with discrete stochastic variables."""

    def __init__(self, config: RSSMConfig, spatial_size: tuple[int, int] = (4, 4)) -> None:
        super().__init__()
        self.config = config
        self.spatial_size = spatial_size
        stoch_flat = config.stoch_dim * config.stoch_discrete
        self.gru = ConvGRUCell(stoch_flat, config.deter_dim, kernel_size=3)
        self.prior_net = nn.Sequential(
            nn.Conv2d(config.deter_dim, config.hidden_dim, 1),
            nn.GroupNorm(1, config.hidden_dim),
            nn.SiLU(),
            nn.Conv2d(config.hidden_dim, stoch_flat, 1),
        )
        self.posterior_net = nn.Sequential(
            nn.Conv2d(config.deter_dim + config.hidden_dim, config.hidden_dim, 1),
            nn.GroupNorm(1, config.hidden_dim),
            nn.SiLU(),
            nn.Conv2d(config.hidden_dim, stoch_flat, 1),
        )
        self.obs_proj = nn.Conv2d(stoch_flat, config.hidden_dim, 1)

    def initial_state(self, batch_size: int, device: torch.device | None = None) -> RSSMState:
        """Create the initial zero state."""
        h, w = self.spatial_size
        cfg = self.config
        stoch_flat = cfg.stoch_dim * cfg.stoch_discrete
        deter = torch.zeros(batch_size, cfg.deter_dim, h, w, device=device)
        stoch = torch.zeros(batch_size, stoch_flat, h, w, device=device)
        logits = torch.zeros(batch_size, cfg.stoch_dim, cfg.stoch_discrete, h, w, device=device)
        return RSSMState(deter=deter, stoch=stoch, logits=logits)

    def imagine_step(self, prev_state: RSSMState) -> RSSMState:
        """Predict next state without observations."""
        deter = self.gru(prev_state.stoch, prev_state.deter)
        prior_logits = self._compute_prior(deter)
        stoch = self._sample_stochastic(prior_logits)
        return RSSMState(deter=deter, stoch=stoch, logits=prior_logits)

    def observe_step(self, prev_state: RSSMState, obs_embed: torch.Tensor) -> tuple[RSSMState, torch.Tensor]:
        """Update state with an observation."""
        deter = self.gru(prev_state.stoch, prev_state.deter)
        prior_logits = self._compute_prior(deter)
        posterior_logits = self._compute_posterior(deter, obs_embed)
        stoch = self._sample_stochastic(posterior_logits)
        posterior_state = RSSMState(deter=deter, stoch=stoch, logits=posterior_logits)
        return posterior_state, prior_logits

    def observe_sequence(self, obs_embeds: torch.Tensor, initial_state: RSSMState, obs_mask: torch.Tensor | None = None) -> tuple[list[RSSMState], list[torch.Tensor]]:
        """Process a sequence of observations through the RSSM."""
        batch_size, seq_len = obs_embeds.shape[:2]
        if obs_mask is None:
            obs_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=obs_embeds.device)
        states: list[RSSMState] = []
        prior_logits_list: list[torch.Tensor] = []
        prev_state = initial_state
        for t in range(seq_len):
            obs_t = obs_embeds[:, t]
            mask_t = obs_mask[:, t]
            if mask_t.all():
                state, prior_logits = self.observe_step(prev_state, obs_t)
            elif not mask_t.any():
                state = self.imagine_step(prev_state)
                prior_logits = state.logits
            else:
                obs_state, obs_prior = self.observe_step(prev_state, obs_t)
                img_state = self.imagine_step(prev_state)
                mask_4d = mask_t[:, None, None, None]
                deter = torch.where(mask_4d, obs_state.deter, img_state.deter)
                stoch = torch.where(mask_4d, obs_state.stoch, img_state.stoch)
                mask_5d = mask_t[:, None, None, None, None]
                logits = torch.where(mask_5d, obs_state.logits, img_state.logits)
                prior_logits = torch.where(mask_5d, obs_prior, img_state.logits)
                state = RSSMState(deter=deter, stoch=stoch, logits=logits)
            states.append(state)
            prior_logits_list.append(prior_logits)
            prev_state = state
        return states, prior_logits_list

    def _compute_prior(self, deter: torch.Tensor) -> torch.Tensor:
        flat = self.prior_net(deter)
        b, _, h, w = flat.shape
        return flat.view(b, self.config.stoch_dim, self.config.stoch_discrete, h, w)

    def _compute_posterior(self, deter: torch.Tensor, obs_embed: torch.Tensor) -> torch.Tensor:
        obs_proj = self.obs_proj(obs_embed)
        combined = torch.cat([deter, obs_proj], dim=1)
        flat = self.posterior_net(combined)
        b, _, h, w = flat.shape
        return flat.view(b, self.config.stoch_dim, self.config.stoch_discrete, h, w)

    def _sample_stochastic(self, logits: torch.Tensor) -> torch.Tensor:
        b, sd, sc, h, w = logits.shape
        probs = F.softmax(logits, dim=2)
        gumbel_noise = -torch.empty_like(logits).exponential_().log()
        indices = torch.argmax(logits + gumbel_noise, dim=2)
        one_hot = F.one_hot(indices, sc).float()
        one_hot = one_hot.permute(0, 1, 4, 2, 3)
        sample = one_hot + probs - probs.detach()
        return sample.view(b, sd * sc, h, w)
