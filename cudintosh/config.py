"""Model and training configuration shared by the PyTorch and MLX versions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01

    def as_dict(self) -> dict:
        return asdict(self)


# "small" is Karpathy's "Let's build GPT" model (about 10.8M parameters) with GELU and no dropout,
# at half his batch size so a 16 GB Mac can run it comfortably.
PRESETS = {
    "tiny": GPTConfig(block_size=128, n_layer=4, n_head=4, n_embd=256, batch_size=32),
    "small": GPTConfig(),
}


def preset(name: str, **overrides) -> GPTConfig:
    cfg = PRESETS[name]
    overrides = {k: v for k, v in overrides.items() if v is not None}
    return replace(cfg, **overrides)
