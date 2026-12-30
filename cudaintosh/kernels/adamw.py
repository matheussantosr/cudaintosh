"""AdamW with one Metal kernel per parameter tensor: `cudaintosh.AdamW`, a drop-in for `torch.optim.AdamW`.

The update for every element (decoupled weight decay, as in torch.optim.AdamW):

    p  = p * (1 - lr * weight_decay)
    m  = beta1 * m + (1 - beta1) * g
    v  = beta2 * v + (1 - beta2) * g^2
    p  = p - lr / (1 - beta1^t) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps)

The work is pure memory traffic: read p, g, m, v and write p, m, v, 28 bytes per float32 parameter. PyTorch's default
(foreach) AdamW runs this as about a dozen multi-tensor kernels, each making its own pass over the parameters; the
fused one (`fused=True`) is a single pass. This kernel is a single pass too, one thread per 4 elements, with the step
size and bias corrections computed on the CPU (the step count is a Python number, so nothing waits for the GPU).

The state is stored under the same names and with the same dtypes as torch.optim.AdamW ("step", "exp_avg",
"exp_avg_sq"), so a state_dict can be moved between the two. Parameters the kernel cannot take (not on mps, or not
float32/float16/bfloat16, or sparse gradients) are updated with the same formula in plain PyTorch.
"""

from __future__ import annotations

import math

import torch

from cudaintosh.kernels.metal import DTYPE_SUFFIX, compile_library

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant uint VEC = 4;

// h: [lr * weight_decay, beta1, beta2, step_size = lr / (1 - beta1^t), 1 / sqrt(1 - beta2^t), eps]
template <typename T>
kernel void adamw_step(device T* p [[buffer(0)]],
                       device T* m [[buffer(1)]],
                       device T* v [[buffer(2)]],
                       const device T* g [[buffer(3)]],
                       constant float* h [[buffer(4)]],
                       constant uint& n [[buffer(5)]],
                       uint tid [[thread_position_in_grid]]) {
    const float decay = 1.0f - h[0], b1 = h[1], b2 = h[2], step_size = h[3], inv_bc2_sqrt = h[4], eps = h[5];
    for (uint k = 0; k < VEC; ++k) {
        uint i = tid * VEC + k;
        if (i >= n) return;
        float gi = float(g[i]);
        float mi = b1 * float(m[i]) + (1.0f - b1) * gi;
        float vi = b2 * float(v[i]) + (1.0f - b2) * gi * gi;
        float pi = float(p[i]) * decay;
        p[i] = T(pi - step_size * mi / (sqrt(vi) * inv_bc2_sqrt + eps));
        m[i] = T(mi);
        v[i] = T(vi);
    }
}

#define INSTANTIATE(T)                                                                                    \
    template [[host_name("adamw_step_" #T)]] kernel void adamw_step<T>(                                   \
        device T*, device T*, device T*, const device T*, constant float*, constant uint&, uint);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

VEC = 4


class AdamW(torch.optim.Optimizer):
    """torch.optim.AdamW (without amsgrad and maximize) whose update runs as one Metal kernel per parameter tensor.

        opt = cudaintosh.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-2):
        if lr < 0 or eps < 0 or weight_decay < 0 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError(f"invalid AdamW settings: lr={lr}, betas={betas}, eps={eps}, weight_decay={weight_decay}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("cudaintosh.AdamW does not support sparse gradients")
                state = self.state[p]
                if not state:
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                t = float(state["step"])
                step_size = lr / (1 - b1 ** t)
                inv_bc2_sqrt = 1 / math.sqrt(1 - b2 ** t)
                m, v, g = state["exp_avg"], state["exp_avg_sq"], p.grad
                if self._kernel_ok(p, g, m, v):
                    n = p.numel()
                    h = [lr * wd, b1, b2, step_size, inv_bc2_sqrt, eps]
                    kernel = getattr(compile_library(SOURCE), f"adamw_step_{DTYPE_SUFFIX[p.dtype]}")
                    kernel(p, m, v, g, h, n, threads=(n + VEC - 1) // VEC)
                else:
                    p.mul_(1 - lr * wd)
                    m.lerp_(g, 1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    p.addcdiv_(m, v.sqrt().mul_(inv_bc2_sqrt).add_(eps), value=-step_size)
        return loss

    @staticmethod
    def _kernel_ok(p, g, m, v) -> bool:
        tensors = (p, g, m, v)
        return (p.device.type == "mps" and p.dtype in DTYPE_SUFFIX and p.numel() > 0
                and all(t.dtype == p.dtype and t.device == p.device and t.is_contiguous() for t in tensors))
