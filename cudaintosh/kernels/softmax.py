"""Fused scale + causal mask + softmax for attention scores, as Metal kernels called from PyTorch.

Plain PyTorch attention does this in three passes over the (B, H, T, T) score tensor, each one reading and writing
all of it: `att * scale`, `att.masked_fill(~mask, -inf)`, `softmax(att)`. The backward pass does three more. On the
small GPT that tensor is 32 x 6 x 256 x 256 floats = 50 MB per layer, and these passes are limited by memory
bandwidth, not by arithmetic.

Here the forward is one pass that reads only the unmasked (lower) triangle and writes the probabilities, and the
backward is one pass too:

    P  = softmax(scale * S) over the visible keys, 0 for the masked ones
    dS = scale * P * (dP - sum_j P * dP)

The mask is causal and aligned to the bottom-right corner: query i (of Tq) sees keys 0 .. i + (Tk - Tq). With Tq == Tk
that is the usual lower triangle; with Tk > Tq (new queries attending to a longer cache) the last query sees every key.
"""

from __future__ import annotations

import torch

from cudaintosh.kernels.metal import check, compile_library

# Thread layout, shared by both kernels:
#
#   - One SIMD group (32 threads that run in lockstep on Apple GPUs) handles one row of scores, i.e. one query.
#   - Lane `l` of the group reads columns l, l + 32, l + 64, ... so on each iteration the 32 lanes together read 32
#     consecutive values, which is the memory access pattern the GPU is fastest at.
#   - The lanes combine their partial results with simd_max / simd_sum, which exchange registers inside the SIMD group,
#     so no threadgroup (shared) memory and no barriers are needed.
#   - Threadgroups are GROUP = 256 threads = 8 SIMD groups = 8 rows. Because 256 is a multiple of 32, SIMD groups line
#     up with rows and `thread_position_in_grid / 32` is the row index.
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
    // The grid is rounded up to whole threadgroups. Every lane of a SIMD group has the same row, so groups past the
    // end leave together and the simd_* calls below always see a full group.
    if (row >= rows) return;
    uint q = row % tq;              // query position inside its (batch, head) matrix
    uint valid = q + 1 + (tk - tq);  // keys 0 .. valid-1 are visible to this query
    constant T* x = in + ulong(row) * tk;
    device T* y = out + ulong(row) * tk;

    // Online softmax: one read gives both the max m and the sum s of exp(v - m). When a new value raises the max, the
    // sum so far was computed against the old max, so it is rescaled by exp(m_old - m_new).
    float m = -INFINITY;
    float s = 0.0f;
    for (uint j = lane; j < valid; j += SIMD) {
        float v = float(x[j]) * scale;
        float m_new = max(m, v);
        s = s * exp(m - m_new) + exp(v - m_new);
        m = m_new;
    }

    // Combine the 32 lanes: take the row max, rescale every lane's sum to it, then add the sums. A lane that saw no
    // visible key (rows shorter than 32) still has m = -inf and must contribute 0, not exp(-inf - -inf) = NaN.
    float m_all = simd_max(m);
    s = (m == -INFINITY) ? 0.0f : s * exp(m - m_all);
    float inv = 1.0f / simd_sum(s);

    // Second pass writes the whole row: probabilities for visible keys, exact zeros for masked ones.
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
    uint valid = q + 1 + (tk - tq);
    ulong base = ulong(row) * tk;

    // dot = sum_j P_j * dP_j over the row (masked keys have P = 0, so they are skipped).
    float dot = 0.0f;
    for (uint j = lane; j < valid; j += SIMD) {
        dot += float(probs[base + j]) * float(grad_out[base + j]);
    }
    dot = simd_sum(dot);

    // dS_j = scale * P_j * (dP_j - dot); the scale comes from the chain rule through `scores * scale`.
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
GROUP = 256  # threads per threadgroup (8 rows); must be a multiple of SIMD


def _grid_size(rows: int) -> int:
    """Total threads to launch: 32 per row, rounded up to whole threadgroups."""
    threads = rows * SIMD
    return (threads + GROUP - 1) // GROUP * GROUP


def causal_softmax_forward(scores: torch.Tensor, scale: float) -> torch.Tensor:
    suffix = check(scores, "causal softmax")
    scores = scores.contiguous()
    tq, tk = scores.shape[-2], scores.shape[-1]
    if tk < tq:
        raise ValueError(f"causal softmax needs Tk >= Tq, got Tq={tq}, Tk={tk}")
    rows = scores.numel() // tk if tk else 0
    out = torch.empty_like(scores)
    if rows:
        kernel = getattr(compile_library(SOURCE), f"causal_softmax_fwd_{suffix}")
        kernel(out, scores, rows, tq, tk, float(scale), threads=_grid_size(rows), group_size=GROUP)
    return out


def causal_softmax_backward(grad_out: torch.Tensor, probs: torch.Tensor, scale: float) -> torch.Tensor:
    suffix = check(probs, "causal softmax")
    grad_out = grad_out.contiguous()
    tq, tk = probs.shape[-2], probs.shape[-1]
    rows = probs.numel() // tk if tk else 0
    grad_in = torch.empty_like(probs)
    if rows:
        kernel = getattr(compile_library(SOURCE), f"causal_softmax_bwd_{suffix}")
        kernel(grad_in, grad_out, probs, rows, tq, tk, float(scale), threads=_grid_size(rows), group_size=GROUP)
    return grad_in


class CausalSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, scale):
        probs = causal_softmax_forward(scores, scale)
        ctx.save_for_backward(probs)  # the backward needs only the output, not the input scores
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
    """Boolean mask, True where query i may see key j (the same bottom-right alignment as the kernel)."""
    return torch.ones(tq, tk, dtype=torch.bool, device=device).tril(diagonal=tk - tq)


def causal_softmax_reference(scores: torch.Tensor, scale: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """What plain PyTorch attention does: scale, mask, softmax (three kernels forward, three backward)."""
    if mask is None:
        mask = causal_mask(scores.shape[-2], scores.shape[-1], scores.device)
    return torch.softmax((scores * scale).masked_fill(~mask, float("-inf")), dim=-1)
