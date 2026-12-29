"""Metal kernels for PyTorch on Apple Silicon."""

from cudintosh.kernels.gelu import MetalGELU, gelu

__all__ = ["MetalGELU", "gelu"]
