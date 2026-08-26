"""Loss functions for the Dreamer world model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def categorical_kl_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Compute KL divergence between two categorical distributions."""
    p = F.softmax(logits_p, dim=-1)
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1)


def dreamer_kl_loss(posterior_logits: torch.Tensor, prior_logits: torch.Tensor, free_nats: float = 1.0, posterior_weight: float = 0.8, prior_weight: float = 0.2) -> torch.Tensor:
    """Compute Dreamer-style KL loss with free nats and split gradients."""
    post = posterior_logits.permute(0, 1, 3, 4, 2)
    prior = prior_logits.permute(0, 1, 3, 4, 2)
    kl_prior = categorical_kl_divergence(post.detach(), prior)
    kl_prior = kl_prior.sum(dim=1).mean()
    kl_post = categorical_kl_divergence(post, prior.detach())
    kl_post = kl_post.sum(dim=1).mean()
    kl_prior = torch.clamp(kl_prior, min=free_nats)
    kl_post = torch.clamp(kl_post, min=free_nats)
    return posterior_weight * kl_prior + prior_weight * kl_post


def reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor, log_var: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute masked Gaussian negative log-likelihood reconstruction loss."""
    var = torch.exp(log_var)
    nll = 0.5 * (log_var + (prediction - target) ** 2 / var)
    if mask is not None:
        mask = mask.float()
        num_valid = mask.sum().clamp(min=1.0)
        return (nll * mask).sum() / num_valid
    return nll.mean()


def total_loss(reconstruction: torch.Tensor, target: torch.Tensor, log_var: torch.Tensor, posterior_logits: torch.Tensor, prior_logits: torch.Tensor, mask: torch.Tensor | None = None, free_nats: float = 1.0) -> dict[str, torch.Tensor]:
    """Compute total training loss combining reconstruction and KL terms."""
    recon = reconstruction_loss(prediction=reconstruction, target=target, log_var=log_var, mask=mask)
    kl = dreamer_kl_loss(posterior_logits=posterior_logits, prior_logits=prior_logits, free_nats=free_nats)
    return {"total": recon + kl, "reconstruction": recon, "kl": kl}
