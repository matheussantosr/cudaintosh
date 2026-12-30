"""SwiGLU, the gated activation of Llama-style MLPs, as one Metal kernel forward and one backward.

    y = silu(gate) * up,   silu(g) = g * sigmoid(g)

The MLP is `down_proj(silu(gate_proj(x)) * up_proj(x))`. In plain PyTorch the middle part is two kernels forward
(silu, mul) and three backward (two muls and silu_backward), and autograd keeps silu(gate) alive for the backward
pass on top of gate and up. Here:

    forward    y = silu(g) * u                                       one pass, nothing extra saved
    backward   s = sigmoid(g)
               du = dy * g * s
               dg = dy * u * s * (1 + g * (1 - s))                   one pass that writes both gradients

One thread per 4 consecutive elements, like the GELU kernel; math in float32.
"""

from __future__ import annotations

import torch

from cudaintosh.kernels.metal import check, compile_library

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant uint VEC = 4;

template <typename T>
kernel void swiglu_fwd(device T* y [[buffer(0)]],
                       const device T* g [[buffer(1)]],
                       const device T* u [[buffer(2)]],
                       constant uint& n [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    for (uint k = 0; k < VEC; ++k) {
        uint i = tid * VEC + k;
        if (i >= n) return;
        float gv = float(g[i]);
        y[i] = T(gv / (1.0f + exp(-gv)) * float(u[i]));
    }
}

template <typename T>
kernel void swiglu_bwd(device T* dg [[buffer(0)]],
                       device T* du [[buffer(1)]],
                       const device T* dy [[buffer(2)]],
                       const device T* g [[buffer(3)]],
                       const device T* u [[buffer(4)]],
                       constant uint& n [[buffer(5)]],
                       uint tid [[thread_position_in_grid]]) {
    for (uint k = 0; k < VEC; ++k) {
        uint i = tid * VEC + k;
        if (i >= n) return;
        float gv = float(g[i]), uv = float(u[i]), d = float(dy[i]);
        float s = 1.0f / (1.0f + exp(-gv));
        du[i] = T(d * gv * s);
        dg[i] = T(d * uv * s * (1.0f + gv * (1.0f - s)));
    }
}

#define INSTANTIATE(T)                                                                                      \
    template [[host_name("swiglu_fwd_" #T)]] kernel void swiglu_fwd<T>(                                     \
        device T*, const device T*, const device T*, constant uint&, uint);                                 \
    template [[host_name("swiglu_bwd_" #T)]] kernel void swiglu_bwd<T>(                                     \
        device T*, device T*, const device T*, const device T*, const device T*, constant uint&, uint);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

VEC = 4


class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        suffix = check(gate, "SwiGLU")
        gate, up = gate.contiguous(), up.contiguous()
        y = torch.empty_like(gate)
        n = gate.numel()
        if n:
            getattr(compile_library(SOURCE), f"swiglu_fwd_{suffix}")(y, gate, up, n, threads=(n + VEC - 1) // VEC)
        ctx.save_for_backward(gate, up)
        return y

    @staticmethod
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        suffix = check(gate, "SwiGLU")
        dy = dy.contiguous()
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        n = gate.numel()
        if n:
            getattr(compile_library(SOURCE), f"swiglu_bwd_{suffix}")(dg, du, dy, gate, up, n,
                                                                    threads=(n + VEC - 1) // VEC)
        return dg, du


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up on mps tensors of the same shape and dtype, with autograd."""
    if gate.shape != up.shape or gate.dtype != up.dtype:
        raise ValueError(f"gate and up must have the same shape and dtype, got {gate.shape}/{gate.dtype} and "
                         f"{up.shape}/{up.dtype}")
    return SwiGLUFunction.apply(gate, up)


def swiglu_reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up
