"""Small helpers shared by the Metal kernels: compiling a shader once and picking the kernel for a dtype."""

from __future__ import annotations

import functools

import torch

# Each kernel is instantiated once per dtype in Metal, with the Metal type name as a suffix: gelu_fwd_float, ...
DTYPE_SUFFIX = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


@functools.cache
def compile_library(source: str):
    """Compile Metal source with torch.mps.compile_shader, once per source string (the first call takes ~100 ms)."""
    return torch.mps.compile_shader(source)


def supported(x: torch.Tensor) -> bool:
    """True if the Metal kernels can take this tensor: on the Apple GPU, in float32, float16 or bfloat16."""
    return x.device.type == "mps" and x.dtype in DTYPE_SUFFIX


def check(x: torch.Tensor, op: str) -> str:
    """Raise a clear error if `x` cannot go to a Metal kernel; return the dtype suffix of the kernel name."""
    if x.device.type != "mps":
        raise ValueError(f"cudaintosh {op} needs a tensor on the mps device, got {x.device}")
    if x.dtype not in DTYPE_SUFFIX:
        raise TypeError(f"cudaintosh {op} supports float32, float16 and bfloat16, got {x.dtype}")
    return DTYPE_SUFFIX[x.dtype]
