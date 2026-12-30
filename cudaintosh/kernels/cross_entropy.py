"""Fused linear + cross-entropy: the language-model loss without ever storing the full logits.

A causal language model ends with `logits = hidden @ lm_head.weight.T` and `loss = cross_entropy(logits, labels)`.
The logits are (tokens, vocab): with SmolLM2's 49,152-token vocabulary and 4,096 tokens that is 805 MB in float32,
and plain PyTorch keeps several tensors of that size alive at once (the logits, their float32 copy, the log-softmax
saved for backward, and its gradient). For a small model with a big vocabulary this is often the largest single
use of memory in a training step.

Here the tokens are processed in chunks of `rows` (a few hundred to a thousand). For each chunk:

    logits = x_chunk @ W.T                       (rows, vocab), the only large temporary, reused chunk after chunk
    one Metal kernel, per row:                   loss_row = logsumexp(logits) - logits[label]
                                                 logits  <- (softmax(logits) - onehot(label)) / n   (in place)
    grad_x[chunk]  = logits @ W                  gradient of the hidden states
    grad_W        += logits.T @ x_chunk          gradient of the lm_head weight (summed over chunks)

so the gradients are computed during the forward pass (as Liger Kernel does on CUDA) and the backward pass only
multiplies them by the incoming gradient (1.0 for a plain `loss.backward()`). Nothing of size tokens x vocab
survives the forward call.

A second, Mac-specific reason to chunk: PyTorch's mps matmul slows down sharply when the inner (reduced) dimension is
very long. Measured on an M2: (1024 x 49152) @ (49152 x 576) runs at 0.24 TFLOP/s, against about 2 TFLOP/s for the
same work with an inner dimension of 8192. The gradient of the hidden states is exactly that product (the inner
dimension is the vocabulary), so `split_k_mm` cuts the vocabulary into pieces of 4096 and adds the partial products.
That alone makes the lm_head backward several times faster than PyTorch's own `linear_backward`.

The kernel. One threadgroup of 256 threads (8 SIMD groups) per row of logits. Each thread walks the row with a
stride of 256, keeping a running max and a running sum of exp (online softmax), so the row is read once to get the
logsumexp. The 256 partial results are combined in two steps: inside each SIMD group with simd_max / simd_sum, then
across the 8 SIMD groups through threadgroup memory. A second pass over the row writes the gradient over the logits.
All math is in float32 whatever the input dtype, like transformers' loss, which upcasts the logits to float32.
"""

from __future__ import annotations

import torch

from cudaintosh.kernels.metal import check, compile_library

IGNORE_INDEX = -100
SPLIT_K = 4096  # longest inner dimension handed to one mps matmul (see the module docstring; tuned on an M2)
CHUNK_ELEMENTS = 1 << 25  # logits per chunk: 32M values, 128 MB in float32

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant uint GROUP = 256;            // threads per threadgroup = 8 SIMD groups of 32
constant uint NSIMD = GROUP / 32;

// Combine a running (max, sum-of-exp) pair from another thread into this one. Either side may be empty (max = -inf).
inline void merge(thread float& m, thread float& s, float m2, float s2) {
    float m_new = max(m, m2);
    if (m_new == -INFINITY) return;   // both empty
    s = s * exp(m - m_new) + s2 * exp(m2 - m_new);
    m = m_new;
}

// logits: (rows, V), overwritten with the gradient. labels: (rows,) int64. loss: (rows,) float32.
// divisor: one float32 on the GPU (the number of tokens the loss is averaged over), so no CPU sync is needed.
template <typename T>
kernel void ce_fwd_bwd(device T* logits [[buffer(0)]],
                       device float* loss [[buffer(1)]],
                       const device long* labels [[buffer(2)]],
                       const device float* divisor [[buffer(3)]],
                       constant uint& V [[buffer(4)]],
                       constant long& ignore_index [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[NSIMD];
    threadgroup float tg_s[NSIMD];
    device T* x = logits + ulong(row) * V;
    const long label = labels[row];
    const bool ignored = label == ignore_index || label < 0 || label >= long(V);

    if (ignored) {  // no loss and no gradient for this token
        for (uint j = tid; j < V; j += GROUP) x[j] = T(0);
        if (tid == 0) loss[row] = 0.0f;
        return;
    }

    // Pass 1: online softmax statistics. Thread tid reads elements tid, tid + 256, ... so the threadgroup reads 256
    // consecutive values per iteration (coalesced).
    float m = -INFINITY, s = 0.0f;
    for (uint j = tid; j < V; j += GROUP) {
        float v = float(x[j]);
        float m_new = max(m, v);
        s = s * exp(m - m_new) + exp(v - m_new);
        m = m_new;
    }
    // Inside the SIMD group: rescale every lane's sum to the group max, then add.
    float m_sg = simd_max(m);
    float s_sg = simd_sum(m == -INFINITY ? 0.0f : s * exp(m - m_sg));
    if (lane == 0) { tg_m[sg] = m_sg; tg_s[sg] = s_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Across the 8 SIMD groups: every thread combines the 8 pairs itself (cheaper than another barrier round).
    float M = tg_m[0], S = tg_s[0];
    for (uint i = 1; i < NSIMD; ++i) merge(M, S, tg_m[i], tg_s[i]);
    const float lse = M + log(S);

    // The label's logit is read before pass 2 overwrites it; every thread reads the same address (broadcast).
    const float target = float(x[label]);
    threadgroup_barrier(mem_flags::mem_device);
    const float inv_n = 1.0f / divisor[0];
    if (tid == 0) loss[row] = lse - target;

    // Pass 2: d loss / d logit_j = (softmax_j - [j == label]) / n, written over the logits.
    for (uint j = tid; j < V; j += GROUP) {
        float p = exp(float(x[j]) - lse);
        x[j] = T((p - (long(j) == label ? 1.0f : 0.0f)) * inv_n);
    }
}

#define INSTANTIATE(T)                                                                                      \
    template [[host_name("ce_fwd_bwd_" #T)]] kernel void ce_fwd_bwd<T>(                                       \
        device T*, device float*, const device long*, const device float*, constant uint&, constant long&,   \
        uint, uint, uint, uint);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(bfloat)
"""

GROUP = 256


def ce_rows_(logits: torch.Tensor, labels: torch.Tensor, divisor: torch.Tensor,
             ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """Per-row cross-entropy of a (rows, V) contiguous mps tensor; overwrites `logits` with d(loss)/d(logits).

    `divisor` is a one-element float32 tensor on the GPU: the loss is later averaged over that many tokens, so the
    gradient is divided by it here. Returns the (rows,) float32 loss of each row (0 for ignored labels).
    """
    suffix = check(logits, "cross entropy")
    rows, vocab = logits.shape
    loss = torch.empty(rows, dtype=torch.float32, device=logits.device)
    if rows:
        kernel = getattr(compile_library(SOURCE), f"ce_fwd_bwd_{suffix}")
        kernel(logits, loss, labels, divisor, vocab, ignore_index, threads=rows * GROUP, group_size=GROUP)
    return loss


def split_k_mm(a: torch.Tensor, b: torch.Tensor, split: int = SPLIT_K) -> torch.Tensor:
    """a @ b with the inner dimension cut into pieces of at most `split`, summed in float32.

    Same result as `a @ b`, but avoids the slow path PyTorch's mps matmul takes for very long inner dimensions.
    """
    k = a.size(1)
    if k <= split:
        return a @ b
    if a.dtype == torch.float32:
        out = a[:, :split] @ b[:split]
        for i in range(split, k, split):
            out.addmm_(a[:, i:i + split], b[i:i + split])
        return out
    # float16 / bfloat16: each partial product in the input dtype, the running sum in float32.
    out = (a[:, :split] @ b[:split]).float()
    for i in range(split, k, split):
        out += a[:, i:i + split] @ b[i:i + split]
    return out.to(a.dtype)


def chunk_rows(vocab: int, rows: int) -> int:
    """Tokens per chunk: about CHUNK_ELEMENTS logits, a multiple of 64, at least 64."""
    c = max(64, CHUNK_ELEMENTS // max(vocab, 1) // 64 * 64)
    return min(c, rows) if rows else c


class LinearCrossEntropy(torch.autograd.Function):
    """loss = cross_entropy(x @ W.T + b, labels), summed over tokens and divided by `divisor`."""

    @staticmethod
    def forward(ctx, x, weight, bias, labels, divisor, ignore_index, rows_per_chunk):
        n, vocab = x.size(0), weight.size(0)
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_b = bias is not None and ctx.needs_input_grad[2]
        grad_x = torch.empty_like(x) if need_x else None
        # The weight gradient is summed over chunks; in float32 so low-precision models do not lose bits in the sum.
        grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=x.device) if need_w else None
        grad_b = torch.zeros(vocab, dtype=torch.float32, device=x.device) if need_b else None
        losses = []
        c = rows_per_chunk or chunk_rows(vocab, n)
        for start in range(0, n, c):
            xc = x[start:start + c]
            logits = xc @ weight.t()
            if bias is not None:
                logits += bias
            losses.append(ce_rows_(logits, labels[start:start + c], divisor, ignore_index))
            # `logits` now holds d(loss)/d(logits) for this chunk.
            if need_x:
                grad_x[start:start + c] = split_k_mm(logits, weight)
            if need_w:
                if logits.dtype == torch.float32:
                    grad_w.addmm_(logits.t(), xc)
                else:
                    grad_w += (logits.t() @ xc).float()
            if need_b:
                grad_b += logits.float().sum(0)
        loss = torch.cat(losses).sum() / divisor[0] if losses else x.new_zeros((), dtype=torch.float32)
        ctx.save_for_backward(grad_x, grad_w, grad_b)
        ctx.dtypes = (weight.dtype, bias.dtype if bias is not None else None)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        grad_x, grad_w, grad_b = ctx.saved_tensors
        w_dtype, b_dtype = ctx.dtypes
        dx = (grad_x * grad_loss.to(grad_x.dtype)) if grad_x is not None else None
        dw = (grad_w * grad_loss).to(w_dtype) if grad_w is not None else None
        db = (grad_b * grad_loss).to(b_dtype) if grad_b is not None else None
        return dx, dw, db, None, None, None, None


def linear_cross_entropy(x: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, bias: torch.Tensor | None = None,
                         ignore_index: int = IGNORE_INDEX, num_items: torch.Tensor | int | None = None,
                         rows_per_chunk: int | None = None) -> torch.Tensor:
    """cross_entropy(x @ weight.T + bias, labels) without materialising the logits, on mps tensors.

    x: (..., D) hidden states; weight: (V, D); labels: (...) int64 with `ignore_index` for tokens to skip. The loss
    is the mean over non-ignored tokens, or the sum divided by `num_items` if given (transformers'
    `num_items_in_batch`). Gradients flow to x, weight and bias.
    """
    x2 = x.reshape(-1, x.size(-1))
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    y = labels.reshape(-1).to(device=x.device, dtype=torch.long).contiguous()
    if y.numel() != x2.size(0):
        raise ValueError(f"labels have {y.numel()} elements for {x2.size(0)} tokens")
    if num_items is None:
        divisor = (y != ignore_index).sum().to(torch.float32).reshape(1)
    elif torch.is_tensor(num_items):
        divisor = num_items.to(device=x.device, dtype=torch.float32).reshape(1)
    else:
        divisor = torch.full((1,), float(num_items), dtype=torch.float32, device=x.device)
    return LinearCrossEntropy.apply(x2, weight, bias, y, divisor, ignore_index, rows_per_chunk)


def linear_cross_entropy_reference(x, weight, labels, bias=None, ignore_index: int = IGNORE_INDEX, num_items=None):
    """What transformers computes: full logits, upcast to float32, then cross_entropy (mean, or sum / num_items)."""
    logits = torch.nn.functional.linear(x, weight, bias).float()
    logits, labels = logits.reshape(-1, logits.size(-1)), labels.reshape(-1)
    if num_items is None:
        return torch.nn.functional.cross_entropy(logits, labels, ignore_index=ignore_index)
    return torch.nn.functional.cross_entropy(logits, labels, ignore_index=ignore_index, reduction="sum") / num_items
