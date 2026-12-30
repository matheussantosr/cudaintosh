"""The cudaintosh ops, for calling the kernels directly from your own model code.

Each op runs the Metal kernel when the tensor is on the Apple GPU (mps) in float32, float16 or bfloat16, and falls
back to the plain PyTorch computation otherwise (CPU, CUDA, float64...), so a model written with them still runs
anywhere. All of them support autograd.

    import cudaintosh.ops as cops

    y = cops.causal_attention(q, k, v)          # q, k, v: (batch, heads, T, head_dim)
    p = cops.causal_softmax(q @ k.transpose(-2, -1), scale=q.size(-1) ** -0.5)
    h = cops.gelu(x)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cudaintosh.kernels.gelu import gelu as metal_gelu
from cudaintosh.kernels.metal import supported
from cudaintosh.kernels.softmax import causal_softmax as metal_causal_softmax
from cudaintosh.kernels.softmax import causal_softmax_reference

__all__ = ["causal_attention", "causal_softmax", "gelu"]


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU, the same as F.gelu(x) (approximate="none")."""
    if supported(x):
        return metal_gelu(x)
    return F.gelu(x)


def causal_softmax(scores: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """softmax(scores * scale) over the last dim, with a causal mask over the last two dims.

    Query i of Tq sees keys 0 .. i + (Tk - Tq), so Tk must be >= Tq. Equivalent to
    `torch.softmax((scores * scale).masked_fill(~torch.ones(Tq, Tk).tril(Tk - Tq).bool(), float("-inf")), -1)`.
    """
    tq, tk = scores.shape[-2], scores.shape[-1]
    if tk < tq:
        raise ValueError(f"causal softmax needs Tk >= Tq, got Tq={tq}, Tk={tk}")
    if supported(scores):
        return metal_causal_softmax(scores, scale)
    return causal_softmax_reference(scores, scale)


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """Causal attention: causal_softmax(q @ k^T * scale) @ v, with scale = 1 / sqrt(head_dim) by default.

    q is (..., Tq, head_dim), k and v are (..., Tk, head_dim) with Tk >= Tq. With Tq == Tk this gives the same result
    as F.scaled_dot_product_attention(q, k, v, is_causal=True). The T x T score matrix is still written to memory
    (this is not flash attention yet); what is fused is the scale, the mask and the softmax.
    """
    if scale is None:
        scale = q.size(-1) ** -0.5
    return causal_softmax(q @ k.transpose(-2, -1), scale) @ v
