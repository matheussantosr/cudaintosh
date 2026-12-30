"""Blocked ("flash") attention as Metal kernels: softmax(q @ k^T * scale) @ v without ever writing the T x T matrix.

Plain attention computes the (batch, heads, Tq, Tk) score matrix, softmaxes it and multiplies it by v. Autograd keeps
that matrix (or the probabilities) alive until the backward pass, in every layer, so its memory grows with T^2: at
T = 4096 it is 64 MB per head per layer in float32. That is usually what stops a long-context training run on a Mac.

These kernels never store it. The forward walks over the keys in small blocks and keeps, for each query row, a
running max and a running sum of the softmax ("online softmax"), rescaling the partial output when the max grows.
It saves only the output and one number per query row, the logsumexp L = max + log(sum), so memory grows with T
instead of T^2. The backward recomputes each block of scores from q and k and uses L to turn them back into
probabilities, as in FlashAttention-2 (Dao, 2023):

    P  = exp(S * scale - L)           S = q @ k^T, recomputed block by block
    dV = P^T @ dO
    dP = dO @ v^T
    dS = P * (dP - Delta)             Delta = rowsum(dO * O), one number per query row
    dQ = dS @ k * scale
    dK = dS^T @ q * scale

Supported: causal or not, an optional key padding mask (batch, Tk) where True means "attend" (the 2-D form Hugging Face
models build from `attention_mask`), grouped-query attention (fewer k/v heads than query heads), float32, float16 and
bfloat16 (all math in float32), head dims 32, 64, 80, 96 and 128, and any sequence length. The causal mask is aligned
to the bottom-right corner: query i of Tq sees keys 0 .. i + (Tk - Tq), which is the usual lower triangle when Tq == Tk
and the right mask for new queries that attend to a longer cache. A query row that can see no key at all (possible
with left padding) gets an output of exactly 0 and no gradient.

How the work is split (the comments in the shader say more):

    - A threadgroup has 2 to 8 SIMD groups of 32 threads (CONFIG below, tuned per head dim). In the forward and in
      the dQ kernel it owns 8 query rows of one (batch, head) per SIMD group; in the dK/dV kernel, 8 keys per SIMD
      group. With a causal mask, blocks that are entirely visible skip the mask test, and the threadgroups with the
      most work are started first.
    - Matrix products use simdgroup_float8x8, the 8 x 8 matrix tiles Apple GPUs multiply in hardware. Each SIMD group
      keeps its own rows of q (or k and v) and its accumulators in registers as a row of 8 x 8 tiles.
    - The other operand (a block of k and v, or of q and dO) is loaded once per threadgroup into threadgroup memory,
      converted to float32, and shared by the 4 SIMD groups.
    - Masks and the softmax are applied directly on the registers of the 8 x 8 tiles. Each thread holds 2 elements of a
      tile, and which ones is fixed by the hardware: `frag_row` and `frag_col` in the shader say which, and
      `fragment_layout_ok()` checks it on this GPU before the kernels are used.
"""

from __future__ import annotations

import functools
import math

import torch

from cudaintosh.kernels.metal import DTYPE_SUFFIX, check, compile_library

HEAD_DIMS = (32, 64, 80, 96, 128)  # head sizes the kernels are compiled for
# Launch shape of each kernel per head dim: (SIMD groups per threadgroup, keys or queries per block), tuned on an M2
# with `python -m cudaintosh.opbench attention-tune`. A threadgroup owns 8 query rows (forward, dQ) or 8 keys (dK/dV)
# per SIMD group, and loads blocks of keys (or queries) into threadgroup memory. More rows per threadgroup means each
# block loaded serves more rows; bigger blocks mean fewer barriers. Two blocks of block x (head_dim + 4) float32
# values must fit in the 32 KB of threadgroup memory.
CONFIG = {
    32: {"fwd": (8, 32), "dq": (4, 16), "dkv": (4, 16)},
    64: {"fwd": (8, 32), "dq": (8, 32), "dkv": (4, 32)},
    80: {"fwd": (8, 32), "dq": (4, 16), "dkv": (4, 16)},
    96: {"fwd": (8, 32), "dq": (4, 16), "dkv": (4, 16)},
    128: {"fwd": (8, 16), "dq": (4, 16), "dkv": (4, 16)},
}

SOURCE = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Loops over tiles have compile-time bounds (head dim / 8, block / 8). Unrolling them fully lets the compiler keep
// every 8 x 8 tile in registers; without it the tile arrays can end up in slow memory. Measured on an M2, this one
// line makes the forward kernel about 2.5x faster.
#define UNROLL _Pragma("clang loop unroll(full)")

// Each thread of a SIMD group holds 2 elements of an 8 x 8 simdgroup matrix: (frag_row, frag_col) and
// (frag_row, frag_col + 1). The 4 lanes that share a row differ only in bits 0 and 3 of the lane index, so a row-wise
// max or sum takes two simd_shuffle_xor steps (with 1 and with 8).
inline int frag_row(uint lane) { return int(((lane >> 1) & 3) + ((lane >> 4) << 2)); }
inline int frag_col(uint lane) { return int(((lane & 1) << 1) + (((lane >> 3) & 1) << 2)); }

inline float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}

inline float row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

// Used once at startup to check the element layout above on the GPU at hand: writes 0..63 into an 8 x 8 matrix and
// reports which two elements each lane holds.
kernel void fragment_layout(device float* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[64];
    for (uint i = lane; i < 64; i += 32) buf[i] = float(i);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 m;
    simdgroup_load(m, buf, 8);
    out[lane * 2] = m.thread_elements()[0];
    out[lane * 2 + 1] = m.thread_elements()[1];
}

// Integer parameters, passed from Python as one int64 array. Strides are in elements; the head dim is contiguous.
enum {
    P_H, P_HKV, P_TQ, P_TK, P_CAUSAL, P_HAS_MASK,
    P_Q_B, P_Q_H, P_Q_T,     // strides of q (and of dq in the dQ kernel)
    P_K_B, P_K_H, P_K_T,     // k (and dk)
    P_V_B, P_V_H, P_V_T,     // v (and dv)
    P_O_B, P_O_H, P_O_T,     // out (forward) or dO (backward)
};

// Copy `rows` rows of a (T, D) matrix starting at row t0 into threadgroup memory as float, with row pitch LD.
// Rows past the end are filled with zeros. All threads of the threadgroup take part, each moving 4 consecutive
// values at a time; consecutive threads read consecutive pieces of a row, so the reads from device memory are
// coalesced. (Python makes sure every row starts at a multiple of 4 elements.)
template <typename T, int D, int LD, int NTHREADS>
inline void load_tile(threadgroup float* dst, const device T* src, long stride_t, int t0, int rows, int T_len,
                      uint tid) {
    constexpr int V = D / 4;  // 4-wide pieces per row
    for (int idx = int(tid); idx < rows * V; idx += NTHREADS) {
        int r = idx / V, c = (idx % V) * 4;
        int t = t0 + r;
        float4 x = t < T_len ? float4(*(const device vec<T, 4>*)(src + long(t) * stride_t + c)) : float4(0.0f);
        *(threadgroup float4*)(dst + r * LD + c) = x;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Forward. Grid: (ceil(Tq / 32) threadgroups, H, B). Each SIMD group computes 8 query rows.
//
// For each block of BK keys: S = Q K^T (8 x BK per SIMD group), mask, online softmax update, O += P V.
// Scores are kept in base 2 (multiplied by scale * log2(e)) so exp2 can be used; L is stored in the same units.
template <typename T, int D, int BK, int NSG>
kernel void flash_fwd(device T* out [[buffer(0)]],
                      device float* lse [[buffer(1)]],
                      const device T* q [[buffer(2)]],
                      const device T* k [[buffer(3)]],
                      const device T* v [[buffer(4)]],
                      const device uchar* key_mask [[buffer(5)]],
                      constant long* p [[buffer(6)]],
                      constant float& scale [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint3 ntg [[threadgroups_per_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr int NTHREADS = NSG * 32;  // threads per threadgroup
    constexpr int ROWS = NSG * 8;       // query rows (or keys, in dK/dV) per threadgroup, 8 per SIMD group
    constexpr int LD = D + 4;  // row pitch in threadgroup memory; the padding avoids bank conflicts
    constexpr int DC = D / 8;  // 8-wide tiles along the head dim
    constexpr int KC = BK / 8; // 8-wide tiles along a key block
    threadgroup float ks[BK * LD];
    threadgroup float vs[BK * LD];

    const int H = int(p[P_H]), TQ = int(p[P_TQ]), TK = int(p[P_TK]);
    const bool causal = p[P_CAUSAL] != 0, has_mask = p[P_HAS_MASK] != 0;
    const int b = int(tg.z), h = int(tg.y), hk = h / (H / int(p[P_HKV]));
    // With a causal mask the last query blocks have the most keys to visit. Threadgroups start roughly in order of
    // their index, so give the first indices to the last blocks: the long ones start first and the GPU is not left
    // waiting on a few of them at the end.
    const int q0 = (causal ? int(ntg.x) - 1 - int(tg.x) : int(tg.x)) * ROWS;
    const int offset = TK - TQ;  // causal: query i sees keys j <= i + offset
    const float c2 = scale * M_LOG2E_F;

    const device T* qb = q + b * p[P_Q_B] + h * p[P_Q_H];
    const device T* kb = k + b * p[P_K_B] + hk * p[P_K_H];
    const device T* vb = v + b * p[P_V_B] + hk * p[P_V_H];
    const device uchar* mb = key_mask + long(b) * TK;

    const int r = frag_row(lane), c = frag_col(lane);
    const int qi = q0 + int(sg) * 8 + r;  // the query row of this thread's elements
    const bool row_ok = qi < TQ;

    // This SIMD group's 8 query rows, straight from device memory into registers, multiplied once by
    // scale * log2(e) so the scores come out of the matrix multiply already in base-2 units.
    simdgroup_float8x8 Q[DC];
    simdgroup_float8x8 O[DC];
    UNROLL for (int dc = 0; dc < DC; ++dc) {
        float2 x = 0.0f;
        if (row_ok) {
            const device T* src = qb + long(qi) * p[P_Q_T] + dc * 8 + c;
            x = float2(float(src[0]), float(src[1])) * c2;
        }
        Q[dc].thread_elements()[0] = x[0];
        Q[dc].thread_elements()[1] = x[1];
        O[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m = -INFINITY;  // running max of this row (base-2 units)
    float l = 0.0f;       // running sum of exp2(s - m)

    // With a causal mask, keys after the last row's diagonal are never visible: stop there. Blocks that end before
    // the first row's diagonal (k_diag) are fully visible to every row and skip the per-element mask test.
    const int k_end = causal ? min(TK, q0 + ROWS + offset) : TK;
    const int k_diag = causal ? q0 + offset : TK;
    for (int k0 = 0; k0 < k_end; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone is done with the previous block
        load_tile<T, D, LD, NTHREADS>(ks, kb, p[P_K_T], k0, BK, TK, tid);
        load_tile<T, D, LD, NTHREADS>(vs, vb, p[P_V_T], k0, BK, TK, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool need_mask = has_mask || k0 + BK > k_diag || k0 + BK > TK || q0 + ROWS > TQ;

        // S = Q K^T. A transposed load of an 8 x 8 piece of the key block gives the (dims x keys) operand.
        simdgroup_float8x8 S[KC];
        UNROLL for (int kc = 0; kc < KC; ++kc) {
            S[kc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            UNROLL for (int dc = 0; dc < DC; ++dc) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt, ks + kc * 8 * LD + dc * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[kc], Q[dc], kt, S[kc]);
            }
        }

        // Mask in registers (only where needed), then the online softmax update for this row.
        float bmax = -INFINITY;
        UNROLL for (int kc = 0; kc < KC; ++kc) {
            UNROLL for (int e = 0; e < 2; ++e) {
                float s = S[kc].thread_elements()[e];
                if (need_mask) {
                    int j = k0 + kc * 8 + c + e;
                    bool visible = row_ok && j < TK && (!causal || j <= qi + offset) && (!has_mask || mb[j] != 0);
                    s = visible ? s : -INFINITY;
                    S[kc].thread_elements()[e] = s;
                }
                bmax = max(bmax, s);
            }
        }
        float m_new = max(m, row_max(bmax));
        // While a row has seen no visible key, m_new is -inf; use 0 so exp2(-inf - 0) = 0 instead of NaN.
        float m_use = m_new == -INFINITY ? 0.0f : m_new;
        float alpha = exp2(m - m_use);  // rescales what was accumulated against the old max
        float bsum = 0.0f;
        UNROLL for (int kc = 0; kc < KC; ++kc) {
            UNROLL for (int e = 0; e < 2; ++e) {
                float pv = exp2(S[kc].thread_elements()[e] - m_use);
                S[kc].thread_elements()[e] = pv;  // S now holds the unnormalised probabilities P
                bsum += pv;
            }
        }
        l = l * alpha + row_sum(bsum);
        m = m_new;

        // O = alpha * O + P V
        UNROLL for (int dc = 0; dc < DC; ++dc) {
            O[dc].thread_elements() *= alpha;
            UNROLL for (int kc = 0; kc < KC; ++kc) {
                simdgroup_float8x8 vt;
                simdgroup_load(vt, vs + kc * 8 * LD + dc * 8, LD);
                simdgroup_multiply_accumulate(O[dc], S[kc], vt, O[dc]);
            }
        }
    }

    if (row_ok) {
        float inv = l > 0.0f ? 1.0f / l : 0.0f;  // a row with no visible key outputs 0
        device T* dst = out + b * p[P_O_B] + h * p[P_O_H] + long(qi) * p[P_O_T] + c;
        UNROLL for (int dc = 0; dc < DC; ++dc) {
            dst[dc * 8] = T(O[dc].thread_elements()[0] * inv);
            dst[dc * 8 + 1] = T(O[dc].thread_elements()[1] * inv);
        }
        // One lane per row (lane bits 0 and 3 clear) writes L. +inf for an empty row makes every P = 0 in backward.
        if ((lane & 9) == 0) {
            lse[(long(b) * H + h) * TQ + qi] = l > 0.0f ? m + log2(l) : INFINITY;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Backward for dQ. Same grid and layout as the forward. For each key block:
//   S = Q K^T, P = exp2(S * c2 - L), dP = dO V^T, dS = P * (dP - Delta), dQ += dS K. At the end dQ *= scale.
template <typename T, int D, int BK, int NSG>
kernel void flash_bwd_dq(device T* dq [[buffer(0)]],
                         const device T* q [[buffer(1)]],
                         const device T* k [[buffer(2)]],
                         const device T* v [[buffer(3)]],
                         const device T* dout [[buffer(4)]],
                         const device float* lse [[buffer(5)]],
                         const device float* delta [[buffer(6)]],
                         const device uchar* key_mask [[buffer(7)]],
                         constant long* p [[buffer(8)]],
                         constant float& scale [[buffer(9)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint3 ntg [[threadgroups_per_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr int NTHREADS = NSG * 32;  // threads per threadgroup
    constexpr int ROWS = NSG * 8;       // query rows (or keys, in dK/dV) per threadgroup, 8 per SIMD group
    constexpr int LD = D + 4;
    constexpr int DC = D / 8;
    constexpr int KC = BK / 8;
    threadgroup float ks[BK * LD];
    threadgroup float vs[BK * LD];

    const int H = int(p[P_H]), TQ = int(p[P_TQ]), TK = int(p[P_TK]);
    const bool causal = p[P_CAUSAL] != 0, has_mask = p[P_HAS_MASK] != 0;
    const int b = int(tg.z), h = int(tg.y), hk = h / (H / int(p[P_HKV]));
    const int q0 = (causal ? int(ntg.x) - 1 - int(tg.x) : int(tg.x)) * ROWS;  // long blocks first, as in the forward
    const int offset = TK - TQ;
    const float c2 = scale * M_LOG2E_F;

    const device T* qb = q + b * p[P_Q_B] + h * p[P_Q_H];
    const device T* kb = k + b * p[P_K_B] + hk * p[P_K_H];
    const device T* vb = v + b * p[P_V_B] + hk * p[P_V_H];
    const device T* gb = dout + b * p[P_O_B] + h * p[P_O_H];
    const device uchar* mb = key_mask + long(b) * TK;

    const int r = frag_row(lane), c = frag_col(lane);
    const int qi = q0 + int(sg) * 8 + r;
    const bool row_ok = qi < TQ;
    const long row_index = (long(b) * H + h) * TQ + qi;
    const float L = row_ok ? lse[row_index] : INFINITY;
    const float dlt = row_ok ? delta[row_index] : 0.0f;

    simdgroup_float8x8 Q[DC], G[DC], dQ[DC];  // G = this row block of dO
    UNROLL for (int dc = 0; dc < DC; ++dc) {
        float2 x = 0.0f, g = 0.0f;
        if (row_ok) {
            const device T* qs = qb + long(qi) * p[P_Q_T] + dc * 8 + c;
            const device T* gs = gb + long(qi) * p[P_O_T] + dc * 8 + c;
            x = float2(float(qs[0]), float(qs[1]));
            g = float2(float(gs[0]), float(gs[1]));
        }
        Q[dc].thread_elements()[0] = x[0];
        Q[dc].thread_elements()[1] = x[1];
        G[dc].thread_elements()[0] = g[0];
        G[dc].thread_elements()[1] = g[1];
        dQ[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int k_end = causal ? min(TK, q0 + ROWS + offset) : TK;
    const int k_diag = causal ? q0 + offset : TK;
    for (int k0 = 0; k0 < k_end; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile<T, D, LD, NTHREADS>(ks, kb, p[P_K_T], k0, BK, TK, tid);
        load_tile<T, D, LD, NTHREADS>(vs, vb, p[P_V_T], k0, BK, TK, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool need_mask = has_mask || k0 + BK > k_diag || k0 + BK > TK || q0 + ROWS > TQ;

        simdgroup_float8x8 S[KC], dP[KC];
        UNROLL for (int kc = 0; kc < KC; ++kc) {
            S[kc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dP[kc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            UNROLL for (int dc = 0; dc < DC; ++dc) {
                simdgroup_float8x8 kt, vt;
                simdgroup_load(kt, ks + kc * 8 * LD + dc * 8, LD, ulong2(0, 0), true);
                simdgroup_load(vt, vs + kc * 8 * LD + dc * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[kc], Q[dc], kt, S[kc]);
                simdgroup_multiply_accumulate(dP[kc], G[dc], vt, dP[kc]);
            }
        }
        // dS = P * (dP - Delta), written over S.
        UNROLL for (int kc = 0; kc < KC; ++kc) {
            UNROLL for (int e = 0; e < 2; ++e) {
                int j = k0 + kc * 8 + c + e;
                bool visible = !need_mask || (row_ok && j < TK && (!causal || j <= qi + offset) &&
                                              (!has_mask || mb[j] != 0));
                float pv = visible ? exp2(S[kc].thread_elements()[e] * c2 - L) : 0.0f;
                S[kc].thread_elements()[e] = pv * (dP[kc].thread_elements()[e] - dlt);
            }
        }
        // dQ += dS K (the key block, not transposed: keys x dims).
        UNROLL for (int dc = 0; dc < DC; ++dc) {
            UNROLL for (int kc = 0; kc < KC; ++kc) {
                simdgroup_float8x8 kd;
                simdgroup_load(kd, ks + kc * 8 * LD + dc * 8, LD);
                simdgroup_multiply_accumulate(dQ[dc], S[kc], kd, dQ[dc]);
            }
        }
    }

    if (row_ok) {
        device T* dst = dq + b * p[P_Q_B] + h * p[P_Q_H] + long(qi) * p[P_Q_T] + c;
        UNROLL for (int dc = 0; dc < DC; ++dc) {
            dst[dc * 8] = T(dQ[dc].thread_elements()[0] * scale);
            dst[dc * 8 + 1] = T(dQ[dc].thread_elements()[1] * scale);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Backward for dK and dV. Grid: (ceil(Tk / 32), HKV, B). Each SIMD group owns 8 keys and keeps their k, v, dK and dV
// in registers. With grouped-query attention a k/v head serves several query heads; the threadgroup loops over all of
// them, so dK and dV are summed in registers and no atomics are needed. For each block of BQ queries:
//   S^T = K Q^T, P^T = exp2(S^T * c2 - L), dV += P^T dO, dP^T = V dO^T, dS^T = P^T * (dP^T - Delta), dK += dS^T Q.
template <typename T, int D, int BQ, int NSG>
kernel void flash_bwd_dkv(device T* dk [[buffer(0)]],
                          device T* dv [[buffer(1)]],
                          const device T* q [[buffer(2)]],
                          const device T* k [[buffer(3)]],
                          const device T* v [[buffer(4)]],
                          const device T* dout [[buffer(5)]],
                          const device float* lse [[buffer(6)]],
                          const device float* delta [[buffer(7)]],
                          const device uchar* key_mask [[buffer(8)]],
                          constant long* p [[buffer(9)]],
                          constant float& scale [[buffer(10)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr int NTHREADS = NSG * 32;  // threads per threadgroup
    constexpr int ROWS = NSG * 8;       // query rows (or keys, in dK/dV) per threadgroup, 8 per SIMD group
    constexpr int LD = D + 4;
    constexpr int DC = D / 8;
    constexpr int QC = BQ / 8;
    threadgroup float qs[BQ * LD];
    threadgroup float gs[BQ * LD];  // the dO block
    threadgroup float ls[BQ];       // L of each query in the block
    threadgroup float ds[BQ];       // Delta of each query in the block

    const int H = int(p[P_H]), HKV = int(p[P_HKV]), TQ = int(p[P_TQ]), TK = int(p[P_TK]);
    const bool causal = p[P_CAUSAL] != 0, has_mask = p[P_HAS_MASK] != 0;
    const int b = int(tg.z), hk = int(tg.y), group = H / HKV;
    const int k0 = int(tg.x) * ROWS;
    const int offset = TK - TQ;
    const float c2 = scale * M_LOG2E_F;

    const int r = frag_row(lane), c = frag_col(lane);
    const int kj = k0 + int(sg) * 8 + r;  // the key of this thread's elements
    const bool key_ok = kj < TK && (!has_mask || key_mask[long(b) * TK + kj] != 0);

    const device T* kb = k + b * p[P_K_B] + hk * p[P_K_H];
    const device T* vb = v + b * p[P_V_B] + hk * p[P_V_H];
    simdgroup_float8x8 K[DC], V[DC], dK[DC], dV[DC];
    UNROLL for (int dc = 0; dc < DC; ++dc) {
        float2 x = 0.0f, y = 0.0f;
        if (kj < TK) {
            const device T* ksrc = kb + long(kj) * p[P_K_T] + dc * 8 + c;
            const device T* vsrc = vb + long(kj) * p[P_V_T] + dc * 8 + c;
            x = float2(float(ksrc[0]), float(ksrc[1]));
            y = float2(float(vsrc[0]), float(vsrc[1]));
        }
        K[dc].thread_elements()[0] = x[0];
        K[dc].thread_elements()[1] = x[1];
        V[dc].thread_elements()[0] = y[0];
        V[dc].thread_elements()[1] = y[1];
        dK[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dV[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // With a causal mask, queries before k0 - offset cannot see any key of this block: start at that query block.
    const int q_start = causal ? max(0, k0 - offset) / BQ * BQ : 0;
    for (int hq = hk * group; hq < (hk + 1) * group; ++hq) {
        const device T* qb = q + b * p[P_Q_B] + hq * p[P_Q_H];
        const device T* gb = dout + b * p[P_O_B] + hq * p[P_O_H];
        const long stats = (long(b) * H + hq) * TQ;
        for (int q0 = q_start; q0 < TQ; q0 += BQ) {
            // Every query of this block sees every key of the threadgroup (no mask test needed) when the block
            // starts after the last key's diagonal and nothing is out of range.
            const bool need_mask = has_mask || k0 + ROWS > TK || q0 + BQ > TQ || (causal && k0 + ROWS - 1 > q0 + offset);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_tile<T, D, LD, NTHREADS>(qs, qb, p[P_Q_T], q0, BQ, TQ, tid);
            load_tile<T, D, LD, NTHREADS>(gs, gb, p[P_O_T], q0, BQ, TQ, tid);
            for (int i = int(tid); i < BQ; i += NTHREADS) {
                bool ok = q0 + i < TQ;
                ls[i] = ok ? lse[stats + q0 + i] : INFINITY;
                ds[i] = ok ? delta[stats + q0 + i] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // S^T = K Q^T (8 keys x BQ queries per SIMD group), then P^T in place.
            simdgroup_float8x8 S[QC], dP[QC];
            UNROLL for (int qc = 0; qc < QC; ++qc) {
                S[qc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dP[qc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                UNROLL for (int dc = 0; dc < DC; ++dc) {
                    simdgroup_float8x8 qt, gt;
                    simdgroup_load(qt, qs + qc * 8 * LD + dc * 8, LD, ulong2(0, 0), true);
                    simdgroup_load(gt, gs + qc * 8 * LD + dc * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[qc], K[dc], qt, S[qc]);
                    simdgroup_multiply_accumulate(dP[qc], V[dc], gt, dP[qc]);
                }
            }
            UNROLL for (int qc = 0; qc < QC; ++qc) {
                UNROLL for (int e = 0; e < 2; ++e) {
                    int i = qc * 8 + c + e;  // query index inside the block
                    bool visible = !need_mask || (key_ok && q0 + i < TQ && (!causal || kj <= q0 + i + offset));
                    float pv = visible ? exp2(S[qc].thread_elements()[e] * c2 - ls[i]) : 0.0f;
                    S[qc].thread_elements()[e] = pv;                                   // P^T
                    dP[qc].thread_elements()[e] = pv * (dP[qc].thread_elements()[e] - ds[i]);  // dS^T
                }
            }
            // dV += P^T dO and dK += dS^T Q, with the query block as (queries x dims), not transposed.
            UNROLL for (int dc = 0; dc < DC; ++dc) {
                UNROLL for (int qc = 0; qc < QC; ++qc) {
                    simdgroup_float8x8 gd, qd;
                    simdgroup_load(gd, gs + qc * 8 * LD + dc * 8, LD);
                    simdgroup_load(qd, qs + qc * 8 * LD + dc * 8, LD);
                    simdgroup_multiply_accumulate(dV[dc], S[qc], gd, dV[dc]);
                    simdgroup_multiply_accumulate(dK[dc], dP[qc], qd, dK[dc]);
                }
            }
        }
    }

    if (kj < TK) {
        device T* kdst = dk + b * p[P_K_B] + hk * p[P_K_H] + long(kj) * p[P_K_T] + c;
        device T* vdst = dv + b * p[P_V_B] + hk * p[P_V_H] + long(kj) * p[P_V_T] + c;
        UNROLL for (int dc = 0; dc < DC; ++dc) {
            kdst[dc * 8] = T(dK[dc].thread_elements()[0] * scale);
            kdst[dc * 8 + 1] = T(dK[dc].thread_elements()[1] * scale);
            vdst[dc * 8] = T(dV[dc].thread_elements()[0]);
            vdst[dc * 8 + 1] = T(dV[dc].thread_elements()[1]);
        }
    }
}
"""

# Metal templates are not visible from Python, so each (kernel, dtype, head dim) gets a concrete name such as
# flash_fwd_half_64. The source is compiled once per head dim, the first time that head dim is used.
INSTANTIATE = r"""
template [[host_name("flash_fwd_{T}_{D}")]] kernel void flash_fwd<{T}, {D}, {FWD_B}, {FWD}>(
    device {T}*, device float*, const device {T}*, const device {T}*, const device {T}*, const device uchar*,
    constant long*, constant float&, uint3, uint3, uint, uint, uint);
template [[host_name("flash_bwd_dq_{T}_{D}")]] kernel void flash_bwd_dq<{T}, {D}, {DQ_B}, {DQ}>(
    device {T}*, const device {T}*, const device {T}*, const device {T}*, const device {T}*, const device float*,
    const device float*, const device uchar*, constant long*, constant float&, uint3, uint3, uint, uint, uint);
template [[host_name("flash_bwd_dkv_{T}_{D}")]] kernel void flash_bwd_dkv<{T}, {D}, {DKV_B}, {DKV}>(
    device {T}*, device {T}*, const device {T}*, const device {T}*, const device {T}*, const device {T}*,
    const device float*, const device float*, const device uchar*, constant long*, constant float&, uint3, uint, uint,
    uint);
"""


def _library(head_dim: int, config: dict | None = None):
    config = config or CONFIG[head_dim]
    parts = [SOURCE]
    for t in DTYPE_SUFFIX.values():
        parts.append(INSTANTIATE.format(T=t, D=head_dim, FWD=config["fwd"][0], FWD_B=config["fwd"][1],
                                        DQ=config["dq"][0], DQ_B=config["dq"][1], DKV=config["dkv"][0],
                                        DKV_B=config["dkv"][1]))
    return compile_library("\n".join(parts))


def _launch(kernel: str, head_dim: int, rows: int, heads: int, batch: int) -> dict:
    """Grid and threadgroup size for one kernel: one threadgroup per (block of rows, head, batch element)."""
    nsg = CONFIG[head_dim][kernel][0]
    blocks = math.ceil(rows / (nsg * 8))
    return {"threads": (blocks * nsg * 32, heads, batch), "group_size": (nsg * 32, 1, 1)}


def _kernel(name: str, dtype: torch.dtype, head_dim: int):
    return getattr(_library(head_dim), f"{name}_{DTYPE_SUFFIX[dtype]}_{head_dim}")


@functools.cache
def fragment_layout_ok() -> bool:
    """True if this GPU lays out simdgroup matrix elements the way the kernels assume (checked once, on the GPU)."""
    out = torch.zeros(64, device="mps")
    compile_library(SOURCE).fragment_layout(out, threads=32, group_size=32)
    got = out.view(32, 2).cpu().tolist()
    for lane, pair in enumerate(got):
        row = ((lane >> 1) & 3) + ((lane >> 4) << 2)
        col = ((lane & 1) << 1) + (((lane >> 3) & 1) << 2)
        if pair != [row * 8 + col, row * 8 + col + 1]:
            return False
    return True


def why_unsupported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> str | None:
    """None if the kernels can take these tensors, otherwise a short reason (used for fallbacks and reports)."""
    if not (q.device.type == k.device.type == v.device.type == "mps"):
        return f"tensors on {q.device.type}, not mps"
    if q.dtype not in DTYPE_SUFFIX:
        return f"dtype {q.dtype} (supported: float32, float16, bfloat16)"
    if not (q.dtype == k.dtype == v.dtype):
        return "q, k and v have different dtypes"
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return "q, k and v must be 4-d (batch, heads, T, head_dim)"
    if q.size(-1) not in HEAD_DIMS or k.size(-1) != q.size(-1) or v.size(-1) != q.size(-1):
        return f"head dim {q.size(-1)} (q) / {k.size(-1)} (k) / {v.size(-1)} (v); supported: {HEAD_DIMS}, all equal"
    if q.size(0) != k.size(0) or k.shape[:3] != v.shape[:3]:
        return "batch sizes or k/v shapes do not match"
    if k.size(1) == 0 or q.size(1) % k.size(1):
        return f"{q.size(1)} query heads are not a multiple of {k.size(1)} k/v heads"
    if not fragment_layout_ok():
        return "this GPU's simdgroup matrix layout is not the one the kernels assume"
    return None


def _kernel_layout(x: torch.Tensor) -> torch.Tensor:
    """x itself if the kernels can read it in place, else a contiguous copy.

    The kernels take any strides for batch, head and position (so transposed views from a model need no copy), but
    the head dim must be contiguous and every row must start at a multiple of 4 elements for the 4-wide loads.
    """
    if x.stride(-1) == 1 and x.storage_offset() % 4 == 0 and all(s % 4 == 0 for s in x.stride()[:-1]):
        return x
    return x.contiguous()


def _strides(x: torch.Tensor) -> list[int]:
    return [x.stride(0), x.stride(1), x.stride(2)]


def _params(q, k, v, o, causal: bool, key_mask) -> list[int]:
    return [q.size(1), k.size(1), q.size(2), k.size(2), int(causal), int(key_mask is not None),
            *_strides(q), *_strides(k), *_strides(v), *_strides(o)]


@functools.cache
def _no_mask(device) -> torch.Tensor:
    return torch.zeros(1, dtype=torch.uint8, device=device)  # unused by the kernels, but every buffer needs a tensor


def _mask_arg(key_mask: torch.Tensor | None, device) -> torch.Tensor:
    if key_mask is None:
        return _no_mask(torch.device(device))
    return key_mask.to(dtype=torch.uint8).contiguous()


def flash_forward(q, k, v, causal: bool, key_mask, scale: float):
    """Run the forward kernel. Returns (out, lse); out is (B, H, Tq, D) stored as (B, Tq, H, D), lse is base 2."""
    check(q, "flash attention")
    q, k, v = (_kernel_layout(t) for t in (q, k, v))
    B, H, TQ, D = q.shape
    # Store the output as (B, Tq, H, D) and return a transposed view: models immediately transpose attention output
    # back to (B, Tq, H * D), and this way that `.transpose(1, 2).contiguous()` costs nothing.
    out = torch.empty(B, TQ, H, D, dtype=q.dtype, device=q.device).transpose(1, 2)
    lse = torch.empty(B, H, TQ, dtype=torch.float32, device=q.device)
    if out.numel():
        params = _params(q, k, v, out, causal, key_mask)
        _kernel("flash_fwd", q.dtype, D)(out, lse, q, k, v, _mask_arg(key_mask, q.device), params, float(scale),
                                         **_launch("fwd", D, TQ, H, B))
    return out, lse


def flash_backward(grad_out, q, k, v, out, lse, causal: bool, key_mask, scale: float):
    """Run the two backward kernels. Returns (dq, dk, dv)."""
    grad_out = _kernel_layout(grad_out)
    q, k, v = (_kernel_layout(t) for t in (q, k, v))
    B, H, TQ, D = q.shape
    HKV, TK = k.size(1), k.size(2)
    # Delta = rowsum(dO * O), one float per query row: the term the softmax backward needs from the whole row.
    delta = (grad_out.float() * out.float()).sum(-1).contiguous()
    # Each gradient is written with the same strides as its input, so one parameter list describes both. empty_like
    # keeps the layout of dense tensors; for the others (views with gaps) the input is copied to a dense one first.
    grads = []
    inputs = []
    for x in (q, k, v):
        g = torch.empty_like(x)
        if g.stride() != x.stride():
            x = x.contiguous()
            g = torch.empty_like(x)
        inputs.append(x)
        grads.append(g)
    (q, k, v), (dq, dk, dv) = inputs, grads
    if q.numel() == 0 or k.numel() == 0:
        return dq.zero_(), dk.zero_(), dv.zero_()
    mask = _mask_arg(key_mask, q.device)
    params = _params(q, k, v, grad_out, causal, key_mask)
    _kernel("flash_bwd_dq", q.dtype, D)(dq, q, k, v, grad_out, lse, delta, mask, params, float(scale),
                                        **_launch("dq", D, TQ, H, B))
    _kernel("flash_bwd_dkv", q.dtype, D)(dk, dv, q, k, v, grad_out, lse, delta, mask, params, float(scale),
                                         **_launch("dkv", D, TK, HKV, B))
    return dq, dk, dv


class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, key_mask, causal, scale):
        out, lse = flash_forward(q, k, v, causal, key_mask, scale)
        # Saved for backward: the inputs, the output and one float per query row. Nothing of size T x T.
        ctx.save_for_backward(q, k, v, out, lse, key_mask)
        ctx.causal, ctx.scale = causal, scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, key_mask = ctx.saved_tensors
        dq, dk, dv = flash_backward(grad_out, q, k, v, out, lse, ctx.causal, key_mask, ctx.scale)
        return dq, dk, dv, None, None, None


def flash_attention(q, k, v, causal: bool = False, key_mask: torch.Tensor | None = None,
                    scale: float | None = None) -> torch.Tensor:
    """Blocked attention on mps tensors, with autograd. See cudaintosh.ops.attention for the version with fallbacks.

    q: (B, H, Tq, D); k, v: (B, Hkv, Tk, D) with H a multiple of Hkv; key_mask: (B, Tk) bool, True = attend.
    """
    reason = why_unsupported(q, k, v)
    if reason:
        raise ValueError(f"cudaintosh flash attention cannot run here: {reason}")
    if key_mask is not None and tuple(key_mask.shape) != (q.size(0), k.size(2)):
        raise ValueError(f"key_mask must be (batch, Tk) = {(q.size(0), k.size(2))}, got {tuple(key_mask.shape)}")
    if causal and k.size(2) < q.size(2):
        raise ValueError(f"causal attention needs Tk >= Tq, got Tq={q.size(2)}, Tk={k.size(2)}")
    if scale is None:
        scale = q.size(-1) ** -0.5
    return FlashAttention.apply(q, k, v, key_mask, bool(causal), float(scale))


def attention_reference(q, k, v, causal: bool = False, key_mask: torch.Tensor | None = None,
                        scale: float | None = None) -> torch.Tensor:
    """What the kernels compute, in plain PyTorch (materialises the T x T matrix). Empty rows give 0, as the kernel."""
    if scale is None:
        scale = q.size(-1) ** -0.5
    group = q.size(1) // k.size(1)
    if group > 1:
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    tq, tk = q.size(2), k.size(2)
    allowed = torch.ones(tq, tk, dtype=torch.bool, device=q.device)
    if causal:
        allowed = allowed.tril(diagonal=tk - tq)
    allowed = allowed.view(1, 1, tq, tk)
    if key_mask is not None:
        allowed = allowed & key_mask.view(key_mask.size(0), 1, 1, tk).bool()
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)  # a row with no visible key is all -inf -> NaN -> 0
    return (probs @ v.float()).to(q.dtype)
