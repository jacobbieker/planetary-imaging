"""Configuration dataclasses for the Dreamer world model and harmonization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RSSMConfig:
    """Configuration for the Recurrent State-Space Model."""

    deter_dim: int = 512
    stoch_dim: int = 32
    stoch_discrete: int = 32
    hidden_dim: int = 512
    activation: str = "silu"
    norm: str = "layer"


@dataclass(frozen=True)
class EncoderConfig:
    """Configuration for the satellite encoder network."""

    num_abi_channels: int = 10
    num_satellites: int = 4
    cnn_depths: tuple[int, ...] = (48, 96, 192, 384)
    kernel_size: int = 4
    stride: int = 2
    satellite_embed_dim: int = 32


@dataclass(frozen=True)
class DecoderConfig:
    """Configuration for the IR decoder network."""

    cnn_depths: tuple[int, ...] = (384, 192, 96, 48)


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for training hyperparameters."""

    batch_size: int = 16
    sequence_length: int = 12
    lr: float = 1e-4
    kl_free_nats: float = 1.0
    grad_clip: float = 100.0


@dataclass(frozen=True)
class ModelConfig:
    """Combined configuration for the full Dreamer world model."""

    rssm: RSSMConfig = field(default_factory=RSSMConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
