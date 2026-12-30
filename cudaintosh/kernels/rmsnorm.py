"""RMSNorm (Llama, Qwen2, Mistral, SmolLM2...) as Metal kernels, forward and backward.

    y = w * x / sqrt(mean(x^2) + eps)

transformers writes it as six PyTorch ops (to float32, pow, mean, add + rsqrt, mul, to dtype, mul by the weight), and
autograd adds about ten more in the backward pass. Each one is a separate kernel launch with its own pass over the
(tokens, hidden) tensor; a 30-layer model has 61 of these norms, so a training step launches about a thousand small
kernels for them. Here the forward is one kernel and the backward two:

    forward          y = w * x * rstd, with rstd = 1 / sqrt(mean(x^2) + eps) saved per row (one float)
    backward (dx)    dx = rstd * (dy * w - xhat * mean(dy * w * xhat)),   xhat = x * rstd
    backward (dw)    dw = sum over rows of dy * xhat

Thread layout. Forward and dx: one SIMD group (32 threads) per row; lane l reads columns l, l + 32, ... (coalesced),
and the row's sum is combined with simd_sum, so no threadgroup memory or barriers are needed. A threadgroup is 8 SIMD
groups, i.e. 8 rows. dw: one thread per column and per block of rows; thread (j, b) adds up column j over rows
b, b + B, b + 2B, ..., where B is the number of row blocks, so neighbouring threads read neighbouring columns. The
B partial sums per column are added by PyTorch at the end (B is at most 64, so that is a tiny tensor).

Rounding follows transformers: the normalised x is rounded to the input dtype before it is multiplied by the weight.
All other math is float32.
"""

from __future__ import annotations

import torch

from cudaintosh.kernels.metal import check, compile_library

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant uint SIMD = 32;

template <typename T>
kernel void rmsnorm_fwd(device T* y [[buffer(0)]],
                        device float* rstd [[buffer(1)]],
                        const device T* x [[buffer(2)]],
                        const device T* w [[buffer(3)]],
                        constant uint& rows [[buffer(4)]],
                        constant uint& D [[buffer(5)]],
                        constant float& eps [[buffer(6)]],
                        uint tid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / SIMD;
    if (row >= rows) return;  // whole SIMD groups leave together
    const device T* xr = x + ulong(row) * D;
    device T* yr = y + ulong(row) * D;
    float ss = 0.0f;
    for (uint j = lane; j < D; j += SIMD) {
        float v = float(xr[j]);
        ss += v * v;
    }
    float r = rsqrt(simd_sum(ss) / float(D) + eps);
    for (uint j = lane; j < D; j += SIMD) {
        yr[j] = T(float(w[j]) * float(T(float(xr[j]) * r)));
    }
    if (lane == 0) rstd[row] = r;
}

template <typename T>
kernel void rmsnorm_bwd_dx(device T* dx [[buffer(0)]],
                           const device T* dy [[buffer(1)]],
                           const device T* x [[buffer(2)]],
                           const device T* w [[buffer(3)]],
                           const device float* rstd [[buffer(4)]],
                           constant uint& rows [[buffer(5)]],
                           constant uint& D [[buffer(6)]],
                           uint tid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / SIMD;
    if (row >= rows) return;
    ulong base = ulong(row) * D;
    float r = rstd[row];
    float dot = 0.0f;  // sum_j dy_j * w_j * xhat_j
    for (uint j = lane; j < D; j += SIMD) {
        dot += float(dy[base + j]) * float(w[j]) * float(x[base + j]) * r;
    }
    float mean_dot = simd_sum(dot) / float(D);
    for (uint j = lane; j < D; j += SIMD) {
        float xhat = float(x[base + j]) * r;
        dx[base + j] = T(r * (float(dy[base + j]) * float(w[j]) - xhat * mean_dot));
    }
}

// Partial weight gradients: partial[b, j] = sum over rows r = b, b + B, ... of dy[r, j] * x[r, j] * rstd[r].
template <typename T>
kernel void rmsnorm_bwd_dw(device float* partial [[buffer(0)]],
                           const device T* dy [[buffer(1)]],
                           const device T* x [[buffer(2)]],
                           const device float* rstd [[buffer(3)]],
                           constant uint& rows [[buffer(4)]],
                           constant uint& D [[buffer(5)]],
                           uint2 pos [[thread_position_in_grid]],
                           uint2 grid [[threads_per_grid]]) {
    uint j = pos.x, b = pos.y, B = grid.y;
    if (j >= D) return;
    float acc = 0.0f;
    for (uint r = b; r < rows; r += B) {
        ulong i = ulong(r) * D + j;
        acc += float(dy[i]) * float(x[i]) * rstd[r];
    }
    partial[ulong(b) * D + j] = acc;
}

#define INSTANTIATE(T)                                                                                          \
    template [[host_name("rmsnorm_fwd_" #T)]] kernel void rmsnorm_fwd<T>(                                       \
        device T*, device float*, const device T*, const device T*, constant uint&, constant uint&,             \
        constant float&, uint, uint);                                                                           \
    template [[host_name("rmsnorm_bwd_dx_" #T)]] kernel void rmsnorm_bwd_dx<T>(                                 \
        device T*, const device T*, const device T*, const device T*, const device float*, constant uint&,      \
        constant uint&, uint, uint);                                                                            \
    template [[host_name("rmsnorm_bwd_dw_" #T)]] kernel void rmsnorm_bwd_dw<T>(                                 \
        device float*, const device T*, const device T*, const device float*, constant uint&, constant uint&,   \
        uint2, uint2);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

SIMD = 32
GROUP = 256  # 8 rows per threadgroup
DW_BLOCKS = 64  # row blocks for the weight gradient


def _rows_grid(rows: int) -> int:
    return (rows * SIMD + GROUP - 1) // GROUP * GROUP


def _kernel(name: str, suffix: str):
    return getattr(compile_library(SOURCE), f"{name}_{suffix}")


class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        suffix = check(x, "RMSNorm")
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        rows, d = x2.shape
        y = torch.empty_like(x2)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        if rows:
            _kernel("rmsnorm_fwd", suffix)(y, rstd, x2, weight, rows, d, float(eps), threads=_rows_grid(rows),
                                           group_size=GROUP)
        ctx.save_for_backward(x2, weight, rstd)
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        suffix = check(x2, "RMSNorm")
        rows, d = x2.shape
        dy2 = dy.reshape(rows, d).contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x2)
            if rows:
                _kernel("rmsnorm_bwd_dx", suffix)(dx, dy2, x2, weight, rstd, rows, d, threads=_rows_grid(rows),
                                                  group_size=GROUP)
            dx = dx.view(dy.shape)
        if ctx.needs_input_grad[1]:
            blocks = max(1, min(DW_BLOCKS, rows))
            partial = torch.empty(blocks, d, dtype=torch.float32, device=x2.device)
            if rows:
                _kernel("rmsnorm_bwd_dw", suffix)(partial, dy2, x2, rstd, rows, d, threads=(d, blocks),
                                                  group_size=(min(256, d), 1))
                dw = partial.sum(0).to(weight.dtype)
            else:
                dw = torch.zeros_like(weight)
        return dx, dw, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dim on mps tensors (x and weight in the same dtype), with autograd."""
    return RMSNormFunction.apply(x, weight, eps)


def rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """transformers' LlamaRMSNorm.forward."""
    dtype = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(dtype)
