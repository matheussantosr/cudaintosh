"""GELU (exact, erf form) as a Metal kernel called from PyTorch.

The shader is compiled at import time with torch.mps.compile_shader, which ships with PyTorch (2.6+), so no C++
extension or Xcode project is needed. erf comes from PyTorch's own Metal headers (c10/metal/special_math.h), the
same function PyTorch's mps GELU uses.

    gelu(x)  = 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu'(x) = 0.5 * (1 + erf(x / sqrt(2))) + x * exp(-x^2 / 2) / sqrt(2 * pi)

Each thread handles 4 consecutive elements (fewer at the tail).
"""

from __future__ import annotations

import torch

SOURCE = r"""
#include <c10/metal/special_math.h>

constant float INV_SQRT2 = 0.70710678118654752f;
constant float INV_SQRT_2PI = 0.39894228040143268f;
constant uint VEC = 4;

template <typename T>
kernel void gelu_fwd(device T* out [[buffer(0)]],
                     constant T* x [[buffer(1)]],
                     constant uint& n [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    uint base = tid * VEC;
    for (uint k = 0; k < VEC; ++k) {
        uint i = base + k;
        if (i >= n) return;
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

#define INSTANTIATE(T)                                                                                          \
    template [[host_name("gelu_fwd_" #T)]] kernel void gelu_fwd<T>(device T*, constant T*, constant uint&, uint); \
    template [[host_name("gelu_bwd_" #T)]] kernel void gelu_bwd<T>(device T*, constant T*, constant T*,         \
                                                                   constant uint&, uint);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

VEC = 4
_DTYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(SOURCE)
    return _lib


def _check(x: torch.Tensor) -> str:
    if x.device.type != "mps":
        raise ValueError(f"cudintosh GELU needs an mps tensor, got {x.device}")
    if x.dtype not in _DTYPES:
        raise TypeError(f"cudintosh GELU supports float32, float16 and bfloat16, got {x.dtype}")
    return _DTYPES[x.dtype]


def gelu_forward(x: torch.Tensor) -> torch.Tensor:
    suffix = _check(x)
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    if n:
        getattr(lib(), f"gelu_fwd_{suffix}")(out, x, n, threads=(n + VEC - 1) // VEC)
    return out


def gelu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    suffix = _check(x)
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    grad_in = torch.empty_like(x)
    n = x.numel()
    if n:
        getattr(lib(), f"gelu_bwd_{suffix}")(grad_in, grad_out, x, n, threads=(n + VEC - 1) // VEC)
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
    return GELUFunction.apply(x)


class MetalGELU(torch.nn.Module):
    """Drop-in replacement for nn.GELU() (approximate="none") on mps."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu(x)
