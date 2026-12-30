"""Metal kernels for PyTorch on Apple Silicon. Each one needs mps tensors; see cudintosh.ops for versions that fall
back to plain PyTorch on other devices."""

from cudintosh.kernels.gelu import MetalGELU, gelu
from cudintosh.kernels.softmax import causal_softmax

__all__ = ["MetalGELU", "causal_softmax", "gelu"]
