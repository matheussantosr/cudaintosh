"""Rotary position embeddings (RoPE) for q and k as Metal kernels, forward and backward.

transformers applies RoPE as

    q_embed = q * cos + rotate_half(q) * sin,    rotate_half(q) = cat(-q[..., h:], q[..., :h]),  h = head_dim / 2

which is six kernels per tensor (two slices, a negation, a concatenation, two multiplies and an add) and about as many
in backward, for q and for k, in every layer. Written per element, with c = cos and s = sin of the same position:

    y_j = x_j * c_j - x_{j+h} * s_j     for j < h
    y_j = x_j * c_j + x_{j-h} * s_j     for j >= h

Each thread computes one pair (j, j + h) of one row, reading x_j and x_{j+h} once and writing both outputs. The
backward is the transpose of that rotation:

    dx_j = dy_j * c_j + dy_{j+h} * s_{j+h}     for j < h
    dx_j = dy_j * c_j - dy_{j-h} * s_{j-h}     for j >= h

The kernels take any strides for batch, head and position, so q and k can be the transposed views attention layers
produce. The outputs are laid out as (batch, T, heads, head_dim) and returned as (batch, heads, T, head_dim) views, the
same layout the attention projections give, which the blocked attention kernels read without a copy. cos and sin are
(batch or 1, T, head_dim) and get no gradient.
"""

from __future__ import annotations

import torch

from cudaintosh.kernels.metal import check, compile_library

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

enum { P_H, P_T, P_D, P_XB, P_XH, P_XT, P_OB, P_OH, P_OT, P_CB, P_CT, P_SB, P_ST, P_BACKWARD };

template <typename T, typename C>
kernel void rope(device T* out [[buffer(0)]],
                 const device T* x [[buffer(1)]],
                 const device C* cosv [[buffer(2)]],
                 const device C* sinv [[buffer(3)]],
                 constant long* p [[buffer(4)]],
                 uint3 pos [[thread_position_in_grid]]) {
    const int half_d = int(p[P_D]) / 2;
    const int j = int(pos.x);                       // first element of the pair; the second is j + half_d
    const int h = int(pos.y) % int(p[P_H]), t = int(pos.y) / int(p[P_H]), b = int(pos.z);
    if (j >= half_d || t >= int(p[P_T])) return;
    const device T* xr = x + b * p[P_XB] + h * p[P_XH] + t * p[P_XT];
    device T* yr = out + b * p[P_OB] + h * p[P_OH] + t * p[P_OT];
    const device C* c = cosv + b * p[P_CB] + t * p[P_CT];
    const device C* s = sinv + b * p[P_SB] + t * p[P_ST];
    const float x1 = float(xr[j]), x2 = float(xr[j + half_d]);
    const float c1 = float(c[j]), c2 = float(c[j + half_d]);
    const float s1 = float(s[j]), s2 = float(s[j + half_d]);
    if (p[P_BACKWARD] == 0) {
        yr[j] = T(x1 * c1 - x2 * s1);
        yr[j + half_d] = T(x2 * c2 + x1 * s2);
    } else {  // x holds dy here
        yr[j] = T(x1 * c1 + x2 * s2);
        yr[j + half_d] = T(x2 * c2 - x1 * s1);
    }
}

#define INSTANTIATE(T, C)                                                                                 \
    template [[host_name("rope_" #T "_" #C)]] kernel void rope<T, C>(                                     \
        device T*, const device T*, const device C*, const device C*, constant long*, uint3);

INSTANTIATE(float, float)
INSTANTIATE(half, half)
INSTANTIATE(bfloat, bfloat)
INSTANTIATE(half, float)
INSTANTIATE(bfloat, float)
"""


def _cos_sin_view(c: torch.Tensor, batch: int, T: int, D: int) -> torch.Tensor:
    """cos or sin as (batch, T, D) with a contiguous last dim (a batch of 1 is broadcast with stride 0)."""
    if c.dim() == 2:
        c = c.unsqueeze(0)
    if c.stride(-1) != 1:
        c = c.contiguous()
    return c.expand(batch, T, D)


def _apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, backward: bool) -> torch.Tensor:
    suffix = check(x, "RoPE")
    if x.stride(-1) != 1:
        x = x.contiguous()
    B, H, T, D = x.shape
    out = torch.empty(B, T, H, D, dtype=x.dtype, device=x.device).transpose(1, 2)
    if out.numel():
        params = [H, T, D, x.stride(0), x.stride(1), x.stride(2), out.stride(0), out.stride(1), out.stride(2),
                  cos.stride(0), cos.stride(1), sin.stride(0), sin.stride(1), int(backward)]
        cs = check(cos, "RoPE")
        kernel = getattr(compile_library(SOURCE), f"rope_{suffix}_{cs}")
        half = D // 2
        kernel(out, x, cos, sin, params, threads=(half, H * T, B), group_size=(half, max(1, 256 // half), 1))
    return out


class RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        B, _, T, D = q.shape
        cos, sin = _cos_sin_view(cos, B, T, D), _cos_sin_view(sin, B, T, D)
        ctx.save_for_backward(cos, sin)
        return _apply(q, cos, sin, False), _apply(k, cos, sin, False)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        dq = _apply(dq, cos, sin, True) if dq is not None and ctx.needs_input_grad[0] else None
        dk = _apply(dk, cos, sin, True) if dk is not None and ctx.needs_input_grad[1] else None
        return dq, dk, None, None


def why_unsupported(q, k, cos, sin) -> str | None:
    """None if the kernels can take these tensors, otherwise a short reason."""
    for name, t in (("q", q), ("k", k), ("cos", cos), ("sin", sin)):
        if t.device.type != "mps":
            return f"{name} on {t.device.type}, not mps"
    if q.dtype not in (torch.float32, torch.float16, torch.bfloat16) or k.dtype != q.dtype:
        return f"q/k dtype {q.dtype}/{k.dtype}"
    if cos.dtype not in (q.dtype, torch.float32) or sin.dtype != cos.dtype:
        return f"cos/sin dtype {cos.dtype} with q in {q.dtype}"
    if q.dim() != 4 or k.dim() != 4 or q.size(-1) % 2 or k.size(-1) != q.size(-1) or q.size(2) != k.size(2):
        return "q and k must be (batch, heads, T, head_dim) with the same T and an even head_dim"
    B, _, T, D = q.shape
    if cos.shape[-2:] != (T, D) or sin.shape != cos.shape or (cos.dim() == 3 and cos.size(0) not in (1, B)):
        return f"cos/sin of shape {tuple(cos.shape)} for q of shape {tuple(q.shape)}"
    if cos.requires_grad or sin.requires_grad:
        return "cos/sin require grad"
    return None


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """(q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin) on mps tensors, with autograd.

    q: (B, H, T, D), k: (B, Hkv, T, D), cos/sin: (B or 1, T, D). Same result as transformers' apply_rotary_pos_emb.
    """
    reason = why_unsupported(q, k, cos, sin)
    if reason:
        raise ValueError(f"cudaintosh RoPE cannot run here: {reason}")
    return RoPEFunction.apply(q, k, cos, sin)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope_reference(q, k, cos, sin):
    """transformers' apply_rotary_pos_emb (unsqueeze_dim=1)."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
