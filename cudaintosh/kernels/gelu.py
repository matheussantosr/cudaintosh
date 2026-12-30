"""GELU (the exact erf form, nn.GELU's default) as a Metal kernel called from PyTorch.

    gelu(x)  = 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu'(x) = 0.5 * (1 + erf(x / sqrt(2))) + x * exp(-x^2 / 2) / sqrt(2 * pi)

This is the simplest kernel in the repo and a good one to read first: one thread per 4 consecutive elements, no
cooperation between threads. It runs at the same speed as PyTorch's own GELU (both are limited by memory bandwidth),
so it is here as a template, not as a speedup.

erf comes from PyTorch's Metal headers (c10/metal/special_math.h), which torch.mps.compile_shader can include; it is
the same erf PyTorch's mps GELU uses, so results match to about 1e-6.
"""

from __future__ import annotations

import torch

from cudaintosh.kernels.metal import check, compile_library

SOURCE = r"""
#include <c10/metal/special_math.h>

constant float INV_SQRT2 = 0.70710678118654752f;
constant float INV_SQRT_2PI = 0.39894228040143268f;
constant uint VEC = 4;  // elements per thread

// All math is done in float32, whatever T is, and rounded to T only when stored.
template <typename T>
kernel void gelu_fwd(device T* out [[buffer(0)]],
                     constant T* x [[buffer(1)]],
                     constant uint& n [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    uint base = tid * VEC;
    for (uint k = 0; k < VEC; ++k) {
        uint i = base + k;
        if (i >= n) return;  // the last thread may have fewer than VEC elements
        float v = float(x[i]);
        out[i] = T(0.5f * v * (1.0f + c10::metal::erf(v * INV_SQRT2)));
    }
}

template <typename T>
kernel void gelu_bwd(device T* grad_in [[buffer(0)]],
                     constant T* grad_out [[buffer(1)]],
                     constant T* x [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    uint base = tid * VEC;
    for (uint k = 0; k < VEC; ++k) {
        uint i = base + k;
        if (i >= n) return;
        float v = float(x[i]);
        float cdf = 0.5f * (1.0f + c10::metal::erf(v * INV_SQRT2));
        float pdf = INV_SQRT_2PI * metal::exp(-0.5f * v * v);
        grad_in[i] = T(float(grad_out[i]) * (cdf + v * pdf));
    }
}

// Metal templates are not visible from Python; each (kernel, dtype) pair gets a concrete name like gelu_fwd_half.
#define INSTANTIATE(T)                                                                                          \
    template [[host_name("gelu_fwd_" #T)]] kernel void gelu_fwd<T>(device T*, constant T*, constant uint&, uint); \
    template [[host_name("gelu_bwd_" #T)]] kernel void gelu_bwd<T>(device T*, constant T*, constant T*,         \
                                                                   constant uint&, uint);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

VEC = 4  # must match VEC in the shader


def _threads(n: int) -> int:
    return (n + VEC - 1) // VEC


def gelu_forward(x: torch.Tensor) -> torch.Tensor:
    suffix = check(x, "GELU")
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    if n:
        kernel = getattr(compile_library(SOURCE), f"gelu_fwd_{suffix}")
        kernel(out, x, n, threads=_threads(n))
    return out


def gelu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    suffix = check(x, "GELU")
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    grad_in = torch.empty_like(x)
    n = x.numel()
    if n:
        kernel = getattr(compile_library(SOURCE), f"gelu_bwd_{suffix}")
        kernel(grad_in, grad_out, x, n, threads=_threads(n))
    return grad_in


class GELUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return gelu_forward(x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return gelu_backward(grad_out, x)


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU on an mps tensor, with autograd. Same result as F.gelu(x)."""
    return GELUFunction.apply(x)


class MetalGELU(torch.nn.Module):
    """Drop-in replacement for nn.GELU() (approximate="none") on mps."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu(x)
