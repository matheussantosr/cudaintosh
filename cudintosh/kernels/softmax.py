"""Fused scale + causal mask + softmax for attention scores, as Metal kernels called from PyTorch.

Plain PyTorch attention does this in three passes over the (B, H, T, T) score tensor, each one reading and writing
all of it: `att * scale`, `att.masked_fill(~mask, -inf)`, `softmax(att)`. The backward pass does three more. On the
small GPT that tensor is 32 x 6 x 256 x 256 floats = 50 MB per layer, and these passes are memory-bound.

Here the forward is one pass that reads only the unmasked (lower) triangle and writes the probabilities, and the
backward is one pass too:

    P  = softmax(scale * S) over keys j <= i (+ Tk - Tq), zero elsewhere
    dS = scale * P * (dP - sum_j P * dP)

One SIMD group (32 threads) handles one row of scores. The max and the sum use the online softmax trick (both in one
read) and are combined across the SIMD group with simd_max / simd_sum, so no threadgroup memory is needed.
"""

from __future__ import annotations

import torch

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant uint SIMD = 32;

template <typename T>
kernel void causal_softmax_fwd(device T* out [[buffer(0)]],
                               constant T* in [[buffer(1)]],
                               constant uint& rows [[buffer(2)]],
                               constant uint& tq [[buffer(3)]],
                               constant uint& tk [[buffer(4)]],
                               constant float& scale [[buffer(5)]],
                               uint tid [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / SIMD;
    if (row >= rows) return;  // the whole SIMD group shares a row, so it leaves together
    uint q = row % tq;
    uint valid = min(q + 1 + (tk - tq), tk);  // keys 0 .. valid-1 are visible to this query
    constant T* x = in + ulong(row) * tk;
    device T* y = out + ulong(row) * tk;

    // Online softmax: running max m and running sum s of exp(v - m), in one read.
    float m = -INFINITY;
    float s = 0.0f;
    for (uint j = lane; j < valid; j += SIMD) {
        float v = float(x[j]) * scale;
        float m_new = max(m, v);
        s = s * exp(m - m_new) + exp(v - m_new);
        m = m_new;
    }
    float m_all = simd_max(m);
    s = (m == -INFINITY) ? 0.0f : s * exp(m - m_all);
    float inv = 1.0f / simd_sum(s);

    for (uint j = lane; j < tk; j += SIMD) {
        y[j] = j < valid ? T(exp(float(x[j]) * scale - m_all) * inv) : T(0);
    }
}

template <typename T>
kernel void causal_softmax_bwd(device T* grad_in [[buffer(0)]],
                               constant T* grad_out [[buffer(1)]],
                               constant T* probs [[buffer(2)]],
                               constant uint& rows [[buffer(3)]],
                               constant uint& tq [[buffer(4)]],
                               constant uint& tk [[buffer(5)]],
                               constant float& scale [[buffer(6)]],
                               uint tid [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / SIMD;
    if (row >= rows) return;
    uint q = row % tq;
    uint valid = min(q + 1 + (tk - tq), tk);
    ulong base = ulong(row) * tk;

    float dot = 0.0f;
    for (uint j = lane; j < valid; j += SIMD) {
        dot += float(probs[base + j]) * float(grad_out[base + j]);
    }
    dot = simd_sum(dot);

    for (uint j = lane; j < tk; j += SIMD) {
        float g = 0.0f;
        if (j < valid) {
            float p = float(probs[base + j]);
            g = scale * p * (float(grad_out[base + j]) - dot);
        }
        grad_in[base + j] = T(g);
    }
}

#define INSTANTIATE(T)                                                                                       \
    template [[host_name("causal_softmax_fwd_" #T)]] kernel void causal_softmax_fwd<T>(                      \
        device T*, constant T*, constant uint&, constant uint&, constant uint&, constant float&, uint, uint); \
    template [[host_name("causal_softmax_bwd_" #T)]] kernel void causal_softmax_bwd<T>(                      \
        device T*, constant T*, constant T*, constant uint&, constant uint&, constant uint&, constant float&,  \
        uint, uint);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

SIMD = 32
GROUP = 256  # threads per threadgroup: 8 rows
_DTYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(SOURCE)
    return _lib


def _launch_size(rows: int) -> int:
    threads = rows * SIMD
    return (threads + GROUP - 1) // GROUP * GROUP


def causal_softmax_forward(scores: torch.Tensor, scale: float) -> torch.Tensor:
    if scores.device.type != "mps" or scores.dtype not in _DTYPES:
        raise TypeError(f"needs a float32/float16/bfloat16 mps tensor, got {scores.dtype} on {scores.device}")
    scores = scores.contiguous()
    tq, tk = scores.shape[-2], scores.shape[-1]
    if tk < tq:
        raise ValueError(f"causal softmax needs Tk >= Tq, got Tq={tq}, Tk={tk}")
    rows = scores.numel() // tk
    out = torch.empty_like(scores)
    if rows:
        fn = getattr(lib(), f"causal_softmax_fwd_{_DTYPES[scores.dtype]}")
        fn(out, scores, rows, tq, tk, float(scale), threads=_launch_size(rows), group_size=GROUP)
    return out


def causal_softmax_backward(grad_out: torch.Tensor, probs: torch.Tensor, scale: float) -> torch.Tensor:
    grad_out = grad_out.contiguous()
    tq, tk = probs.shape[-2], probs.shape[-1]
    rows = probs.numel() // tk
    grad_in = torch.empty_like(probs)
    if rows:
        fn = getattr(lib(), f"causal_softmax_bwd_{_DTYPES[probs.dtype]}")
        fn(grad_in, grad_out, probs, rows, tq, tk, float(scale), threads=_launch_size(rows), group_size=GROUP)
    return grad_in


class CausalSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, scale):
        probs = causal_softmax_forward(scores, scale)
        ctx.save_for_backward(probs)
        ctx.scale = scale
        return probs

    @staticmethod
    def backward(ctx, grad_out):
        (probs,) = ctx.saved_tensors
        return causal_softmax_backward(grad_out, probs, ctx.scale), None


def causal_softmax(scores: torch.Tensor, scale: float) -> torch.Tensor:
    """softmax(scores * scale) with a causal mask over the last two dims, in one kernel (and one for backward)."""
    return CausalSoftmax.apply(scores, scale)


def causal_mask(tq: int, tk: int, device) -> torch.Tensor:
    return torch.ones(tq, tk, dtype=torch.bool, device=device).tril(diagonal=tk - tq)


def causal_softmax_reference(scores: torch.Tensor, scale: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """What plain PyTorch attention does: scale, mask, softmax (three kernels forward, three backward)."""
    if mask is None:
        mask = causal_mask(scores.shape[-2], scores.shape[-1], scores.device)
    return torch.softmax((scores * scale).masked_fill(~mask, float("-inf")), dim=-1)
