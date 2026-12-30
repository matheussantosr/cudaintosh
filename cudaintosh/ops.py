"""The cudaintosh ops, for calling the kernels directly from your own model code.

Each op runs the Metal kernel when the tensor is on the Apple GPU (mps) in float32, float16 or bfloat16, and falls
back to the plain PyTorch computation otherwise (CPU, CUDA, float64...), so a model written with them still runs
anywhere. All of them support autograd.

    import cudaintosh.ops as cops

    y = cops.attention(q, k, v, causal=True)    # q, k, v: (batch, heads, T, head_dim); never stores T x T
    loss = cops.linear_cross_entropy(h, lm_head.weight, labels)   # never stores the (tokens, vocab) logits
    y = cops.rms_norm(x, weight, eps=1e-6)
    y = cops.swiglu(gate, up)                   # silu(gate) * up
    q, k = cops.apply_rope(q, k, cos, sin)      # rotary embeddings, as transformers' apply_rotary_pos_emb
    y = cops.causal_attention(q, k, v)          # v1: stores T x T, fuses scale + mask + softmax
    p = cops.causal_softmax(q @ k.transpose(-2, -1), scale=q.size(-1) ** -0.5)
    h = cops.gelu(x)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cudaintosh.kernels import cross_entropy, rmsnorm, rope, swiglu as swiglu_kernel
from cudaintosh.kernels.flash_attention import flash_attention, why_unsupported
from cudaintosh.kernels.gelu import gelu as metal_gelu
from cudaintosh.kernels.metal import supported
from cudaintosh.kernels.softmax import causal_softmax as metal_causal_softmax
from cudaintosh.kernels.softmax import causal_softmax_reference

__all__ = ["apply_rope", "attention", "causal_attention", "causal_softmax", "gelu", "linear_cross_entropy", "rms_norm",
           "swiglu"]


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


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False,
              key_padding_mask: torch.Tensor | None = None, scale: float | None = None) -> torch.Tensor:
    """softmax(q @ k^T * scale) @ v with blocked Metal kernels that never store the T x T matrix.

    q is (batch, heads, Tq, head_dim); k and v are (batch, kv_heads, Tk, head_dim), where heads is a multiple of
    kv_heads (grouped-query attention). `causal` hides future keys, aligned to the bottom-right corner (query i sees
    keys 0 .. i + Tk - Tq; with Tq == Tk that is SDPA's is_causal=True). `key_padding_mask` is a (batch, Tk) bool
    tensor, True for keys to attend to, as in a Hugging Face `attention_mask`. A query that sees no key gets 0.

    Runs the kernels on mps tensors in float32, float16 or bfloat16 with head dims 32, 64, 80, 96 or 128, and
    F.scaled_dot_product_attention otherwise (with the same masking rules), so it works anywhere.
    """
    if why_unsupported(q, k, v) is None:
        return flash_attention(q, k, v, causal=causal, key_mask=key_padding_mask, scale=scale)
    tq, tk = q.size(-2), k.size(-2)
    mask = None
    if causal:
        mask = torch.ones(tq, tk, dtype=torch.bool, device=q.device).tril(tk - tq)
    if key_padding_mask is not None:
        keys = key_padding_mask.bool().view(key_padding_mask.size(0), 1, 1, tk)
        mask = keys if mask is None else mask & keys
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=q.size(-3) != k.size(-3))
    return out.nan_to_num(0.0) if key_padding_mask is not None else out  # rows that see no key: NaN -> 0


def linear_cross_entropy(x: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, bias: torch.Tensor | None = None,
                         ignore_index: int = -100, num_items: torch.Tensor | int | None = None) -> torch.Tensor:
    """cross_entropy(x @ weight.T + bias, labels): the language-model loss without storing the full logits.

    x: (..., hidden); weight: (vocab, hidden); labels: (...) with `ignore_index` for tokens to skip (already shifted:
    labels[t] is the target of x[t]). Mean over the counted tokens, or the sum divided by `num_items`.
    """
    if supported(x) and weight.device == x.device and weight.dtype == x.dtype:
        return cross_entropy.linear_cross_entropy(x, weight, labels, bias=bias, ignore_index=ignore_index,
                                                  num_items=num_items)
    return cross_entropy.linear_cross_entropy_reference(x, weight, labels, bias=bias, ignore_index=ignore_index,
                                                        num_items=num_items)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dim, as Llama's: weight * x / sqrt(mean(x^2) + eps)."""
    if supported(x) and weight.device == x.device and weight.dtype == x.dtype:
        return rmsnorm.rms_norm(x, weight, eps)
    return rmsnorm.rms_norm_reference(x, weight, eps)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up, the activation of Llama-style MLPs."""
    if supported(gate) and gate.shape == up.shape and gate.dtype == up.dtype and up.device == gate.device:
        return swiglu_kernel.swiglu(gate, up)
    return swiglu_kernel.swiglu_reference(gate, up)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Rotary position embeddings for q (batch, heads, T, head_dim) and k (batch, kv_heads, T, head_dim).

    cos and sin are (batch or 1, T, head_dim), as transformers' rotary embedding modules return them.
    """
    if rope.why_unsupported(q, k, cos, sin) is None:
        return rope.apply_rope(q, k, cos, sin)
    return rope.apply_rope_reference(q, k, cos, sin)
