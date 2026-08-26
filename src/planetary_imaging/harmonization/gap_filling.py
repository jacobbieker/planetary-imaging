"""Temporal gap filling using RSSM imagination."""

from __future__ import annotations

import torch

from planetary_imaging.harmonization.decoder import IRDecoder
from planetary_imaging.harmonization.rssm import RSSM, RSSMState


def propagate_state(rssm: RSSM, decoder: IRDecoder, initial_state: RSSMState, num_steps: int) -> list[torch.Tensor]:
    """Propagate RSSM state forward using imagination (prior only)."""
    predictions: list[torch.Tensor] = []
    state = initial_state
    for _ in range(num_steps):
        state = rssm.imagine_step(state)
        pred = decoder(state.deter, state.stoch)
        predictions.append(pred)
    return predictions


def fill_temporal_gaps(rssm: RSSM, decoder: IRDecoder, obs_embeds: list[torch.Tensor | None], initial_state: RSSMState) -> list[torch.Tensor]:
    """Fill temporal gaps by observing when data is available and imagining otherwise."""
    predictions: list[torch.Tensor] = []
    state = initial_state
    for obs in obs_embeds:
        if obs is not None:
            state, _ = rssm.observe_step(state, obs)
        else:
            state = rssm.imagine_step(state)
        pred = decoder(state.deter, state.stoch)
        predictions.append(pred)
    return predictions
