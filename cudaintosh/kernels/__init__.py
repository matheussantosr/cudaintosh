"""Metal kernels for PyTorch on Apple Silicon. Each one needs mps tensors; see cudaintosh.ops for versions that fall
back to plain PyTorch on other devices."""

from cudaintosh.kernels.gelu import MetalGELU, gelu
from cudaintosh.kernels.softmax import causal_softmax

__all__ = ["MetalGELU", "causal_softmax", "gelu"]
