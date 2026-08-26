"""Full Dreamer world model combining encoder, RSSM, and decoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from planetary_imaging.harmonization.config import ModelConfig
from planetary_imaging.harmonization.decoder import IRDecoder
from planetary_imaging.harmonization.encoder import SatelliteEncoder
from planetary_imaging.harmonization.rssm import RSSM, RSSMState


class DreamerWorldModel(nn.Module):
    """Dreamer-style world model for geostationary IR satellite harmonization."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = SatelliteEncoder(config.encoder)
        self.rssm = RSSM(config.rssm)
        self.decoder = IRDecoder(config.decoder, config.rssm, num_output_channels=config.encoder.num_abi_channels)
        self.log_var = nn.Parameter(torch.zeros(1))
        stoch_flat = config.rssm.stoch_dim * config.rssm.stoch_discrete
        self.obs_proj = nn.Conv2d(config.encoder.cnn_depths[-1], stoch_flat, kernel_size=1)

    def forward(self, ir_data: torch.Tensor, channel_mask: torch.Tensor, satellite_id: torch.Tensor, obs_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor | list[RSSMState] | list[torch.Tensor]]:
        """Training forward pass: encode, observe, decode."""
        b, t, c, h, w = ir_data.shape
        obs_embeds_list = []
        for step in range(t):
            enc = self.encoder(ir_data[:, step], channel_mask[:, step], satellite_id[:, step])
            obs_embed = self.obs_proj(enc)
            obs_embeds_list.append(obs_embed)
        obs_embeds = torch.stack(obs_embeds_list, dim=1)
        initial_state = self.rssm.initial_state(b, device=ir_data.device)
        states, prior_logits = self.rssm.observe_sequence(obs_embeds, initial_state, obs_mask)
        reconstructions = []
        for step in range(t):
            recon = self.decoder(states[step].deter, states[step].stoch)
            reconstructions.append(recon)
        reconstruction = torch.stack(reconstructions, dim=1)
        return {"reconstruction": reconstruction, "states": states, "prior_logits": prior_logits, "log_var": self.log_var}

    def predict(self, ir_data: torch.Tensor, channel_mask: torch.Tensor, satellite_id: torch.Tensor, prev_state: RSSMState | None = None) -> dict[str, torch.Tensor | RSSMState]:
        """Single-step inference with state carry."""
        b = ir_data.shape[0]
        if prev_state is None:
            prev_state = self.rssm.initial_state(b, device=ir_data.device)
        enc = self.encoder(ir_data, channel_mask, satellite_id)
        obs_embed = self.obs_proj(enc)
        state, _ = self.rssm.observe_step(prev_state, obs_embed)
        prediction = self.decoder(state.deter, state.stoch)
        return {"prediction": prediction, "state": state}
