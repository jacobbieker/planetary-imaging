"""Tests for the Dreamer world model and harmonization pipeline."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from planetary_imaging.harmonization.blending import blend_predictions, compute_distance_weights
from planetary_imaging.harmonization.config import (
    DecoderConfig,
    EncoderConfig,
    ModelConfig,
    RSSMConfig,
    TrainingConfig,
)
from planetary_imaging.harmonization.decoder import IRDecoder
from planetary_imaging.harmonization.encoder import SatelliteEncoder
from planetary_imaging.harmonization.gap_filling import fill_temporal_gaps
from planetary_imaging.harmonization.losses import (
    categorical_kl_divergence,
    dreamer_kl_loss,
    reconstruction_loss,
)
from planetary_imaging.harmonization.model import DreamerWorldModel
from planetary_imaging.harmonization.rssm import RSSM, RSSMState


# --- Small test configs ---

SMALL_RSSM = RSSMConfig(
    deter_dim=16,
    stoch_dim=4,
    stoch_discrete=4,
    hidden_dim=16,
)

SMALL_ENCODER = EncoderConfig(
    num_abi_channels=10,
    num_satellites=4,
    cnn_depths=(8, 16, 32, 64),
    satellite_embed_dim=8,
)

SMALL_DECODER = DecoderConfig(cnn_depths=(64, 32, 16, 8))

SMALL_TRAINING = TrainingConfig()

SMALL_MODEL_CONFIG = ModelConfig(
    rssm=SMALL_RSSM,
    encoder=SMALL_ENCODER,
    decoder=SMALL_DECODER,
    training=SMALL_TRAINING,
)


# --- 1. Config defaults valid ---


def test_config_defaults_valid():
    cfg = ModelConfig()
    assert cfg.rssm.deter_dim == 512
    assert cfg.encoder.num_abi_channels == 10
    assert cfg.decoder.cnn_depths == (384, 192, 96, 48)
    assert cfg.training.lr == 1e-4


# --- 2. RSSM initial_state shapes ---


def test_rssm_initial_state_shapes():
    rssm = RSSM(SMALL_RSSM)
    state = rssm.initial_state(batch_size=2)

    assert state.deter.shape == (2, 16, 4, 4)
    assert state.stoch.shape == (2, 16, 4, 4)  # 4 * 4 = 16
    assert state.logits.shape == (2, 4, 4, 4, 4)  # (B, stoch_dim, stoch_discrete, H, W)


# --- 3. imagine_step preserves shapes ---


def test_imagine_step_preserves_shapes():
    rssm = RSSM(SMALL_RSSM)
    state = rssm.initial_state(batch_size=2)
    next_state = rssm.imagine_step(state)

    assert next_state.deter.shape == state.deter.shape
    assert next_state.stoch.shape == state.stoch.shape
    assert next_state.logits.shape == state.logits.shape


# --- 4. observe_step returns prior+posterior ---


def test_observe_step_returns_prior_and_posterior():
    rssm = RSSM(SMALL_RSSM)
    state = rssm.initial_state(batch_size=2)

    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete
    obs_embed = torch.randn(2, stoch_flat, 4, 4)

    post_state, prior_logits = rssm.observe_step(state, obs_embed)

    assert isinstance(post_state, RSSMState)
    assert prior_logits.shape == (2, 4, 4, 4, 4)
    assert post_state.logits.shape == (2, 4, 4, 4, 4)
    # Prior and posterior should differ
    assert not torch.allclose(prior_logits, post_state.logits)


# --- 5. observe_sequence processes T steps ---


def test_observe_sequence_processes_t_steps():
    rssm = RSSM(SMALL_RSSM)
    state = rssm.initial_state(batch_size=2)

    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete
    obs_embeds = torch.randn(2, 5, stoch_flat, 4, 4)

    states, prior_logits = rssm.observe_sequence(obs_embeds, state)

    assert len(states) == 5
    assert len(prior_logits) == 5
    for s in states:
        assert s.deter.shape == (2, 16, 4, 4)


# --- 6. observe_sequence with mask handles gaps ---


def test_observe_sequence_with_mask_handles_gaps():
    rssm = RSSM(SMALL_RSSM)
    state = rssm.initial_state(batch_size=2)

    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete
    obs_embeds = torch.randn(2, 5, stoch_flat, 4, 4)

    # Mask: first 3 observed, last 2 not
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, False, False]])

    states, prior_logits = rssm.observe_sequence(obs_embeds, state, obs_mask=mask)

    assert len(states) == 5
    assert len(prior_logits) == 5


# --- 7. Gradient flow through RSSM ---


def test_gradient_flow_through_rssm():
    rssm = RSSM(SMALL_RSSM)
    state = rssm.initial_state(batch_size=2)

    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete
    obs_embeds = torch.randn(2, 3, stoch_flat, 4, 4, requires_grad=True)

    states, _ = rssm.observe_sequence(obs_embeds, state)

    loss = states[-1].deter.sum() + states[-1].stoch.sum()
    loss.backward()

    assert obs_embeds.grad is not None
    assert obs_embeds.grad.abs().sum() > 0


# --- 8. Encoder output shape ---


def test_encoder_output_shape():
    encoder = SatelliteEncoder(SMALL_ENCODER)
    ir_data = torch.randn(2, 10, 64, 64)
    mask = torch.ones(2, 10, 64, 64)
    sat_id = torch.tensor([0, 1])

    out = encoder(ir_data, mask, sat_id)

    assert out.shape == (2, 64, 4, 4)


# --- 9. Encoder satellite embedding differs per ID ---


def test_encoder_satellite_embedding_differs():
    encoder = SatelliteEncoder(SMALL_ENCODER)
    ir_data = torch.randn(1, 10, 64, 64)
    mask = torch.ones(1, 10, 64, 64)

    out0 = encoder(ir_data, mask, torch.tensor([0]))
    out1 = encoder(ir_data, mask, torch.tensor([1]))

    assert not torch.allclose(out0, out1)


# --- 10. Encoder handles all-zero mask ---


def test_encoder_handles_all_zero_mask():
    encoder = SatelliteEncoder(SMALL_ENCODER)
    ir_data = torch.randn(2, 10, 64, 64)
    mask = torch.zeros(2, 10, 64, 64)
    sat_id = torch.tensor([0, 1])

    out = encoder(ir_data, mask, sat_id)

    assert out.shape == (2, 64, 4, 4)
    assert torch.isfinite(out).all()


# --- 11. Decoder output shape ---


def test_decoder_output_shape():
    decoder = IRDecoder(SMALL_DECODER, SMALL_RSSM, num_output_channels=10)

    deter = torch.randn(2, 16, 4, 4)
    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete
    stoch = torch.randn(2, stoch_flat, 4, 4)

    out = decoder(deter, stoch)

    assert out.shape == (2, 10, 64, 64)


# --- 12. Decoder gradient flow ---


def test_decoder_gradient_flow():
    decoder = IRDecoder(SMALL_DECODER, SMALL_RSSM, num_output_channels=10)

    deter = torch.randn(2, 16, 4, 4, requires_grad=True)
    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete
    stoch = torch.randn(2, stoch_flat, 4, 4, requires_grad=True)

    out = decoder(deter, stoch)
    out.sum().backward()

    assert deter.grad is not None
    assert stoch.grad is not None
    assert deter.grad.abs().sum() > 0


# --- 13. KL=0 for identical distributions ---


def test_kl_zero_for_identical():
    logits = torch.randn(2, 4, 4, 4, 4)
    kl = categorical_kl_divergence(
        logits.permute(0, 1, 3, 4, 2),
        logits.permute(0, 1, 3, 4, 2),
    )
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-5)


# --- 14. KL nonnegative ---


def test_kl_nonnegative():
    logits_p = torch.randn(2, 4, 4, 4, 4)
    logits_q = torch.randn(2, 4, 4, 4, 4)
    kl = categorical_kl_divergence(
        logits_p.permute(0, 1, 3, 4, 2),
        logits_q.permute(0, 1, 3, 4, 2),
    )
    assert (kl >= -1e-6).all()


# --- 15. Free nats threshold works ---


def test_free_nats_threshold():
    logits = torch.randn(2, 4, 4, 4, 4)
    loss = dreamer_kl_loss(logits, logits, free_nats=1.0)
    assert loss.item() >= 1.0 - 1e-5


# --- 16. Masked reconstruction ignores masked channels ---


def test_masked_reconstruction_ignores_masked():
    pred = torch.randn(2, 10, 8, 8)
    target = torch.randn(2, 10, 8, 8)
    log_var = torch.zeros(1)

    mask = torch.zeros(2, 10, 8, 8)
    mask[:, :5] = 1.0

    loss_masked = reconstruction_loss(pred, target, log_var, mask=mask)

    pred2 = pred.clone()
    pred2[:, 5:] = pred2[:, 5:] + 1000.0
    loss_masked2 = reconstruction_loss(pred2, target, log_var, mask=mask)

    assert torch.allclose(loss_masked, loss_masked2, atol=1e-5)


# --- 17. Full model forward returns expected keys ---


def test_full_model_forward_keys():
    model = DreamerWorldModel(SMALL_MODEL_CONFIG)

    ir_data = torch.randn(2, 3, 10, 64, 64)
    mask = torch.ones(2, 3, 10, 64, 64)
    sat_id = torch.zeros(2, 3, dtype=torch.long)

    out = model(ir_data, mask, sat_id)

    assert "reconstruction" in out
    assert "states" in out
    assert "prior_logits" in out
    assert "log_var" in out


# --- 18. Model predict returns prediction+state ---


def test_model_predict_returns_prediction_and_state():
    model = DreamerWorldModel(SMALL_MODEL_CONFIG)

    ir_data = torch.randn(2, 10, 64, 64)
    mask = torch.ones(2, 10, 64, 64)
    sat_id = torch.zeros(2, dtype=torch.long)

    out = model.predict(ir_data, mask, sat_id)

    assert "prediction" in out
    assert "state" in out
    assert isinstance(out["state"], RSSMState)


# --- 19. State continuity across predict calls ---


def test_state_continuity_across_predict_calls():
    model = DreamerWorldModel(SMALL_MODEL_CONFIG)

    ir_data = torch.randn(2, 10, 64, 64)
    mask = torch.ones(2, 10, 64, 64)
    sat_id = torch.zeros(2, dtype=torch.long)

    out1 = model.predict(ir_data, mask, sat_id)
    out2 = model.predict(ir_data, mask, sat_id, prev_state=out1["state"])

    out_fresh = model.predict(ir_data, mask, sat_id)

    assert not torch.allclose(out2["prediction"], out_fresh["prediction"])


# --- 20. Distance weights sum to 1 ---


def test_distance_weights_sum_to_one():
    distances = torch.tensor([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
    weights = compute_distance_weights(distances)

    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


# --- 21. Gap filling returns correct count ---


def test_gap_filling_returns_correct_count():
    rssm = RSSM(SMALL_RSSM)
    decoder = IRDecoder(SMALL_DECODER, SMALL_RSSM, num_output_channels=10)

    state = rssm.initial_state(batch_size=2)
    stoch_flat = SMALL_RSSM.stoch_dim * SMALL_RSSM.stoch_discrete

    obs_embeds = [
        torch.randn(2, stoch_flat, 4, 4),
        None,
        torch.randn(2, stoch_flat, 4, 4),
        None,
        None,
    ]

    predictions = fill_temporal_gaps(rssm, decoder, obs_embeds, state)

    assert len(predictions) == 5
    for pred in predictions:
        assert pred.shape == (2, 10, 64, 64)
