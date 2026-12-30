"""Time a cudaintosh kernel against the PyTorch op it replaces, on the shapes the small GPT uses.

    python -m cudaintosh.opbench gelu
    python -m cudaintosh.opbench softmax --dtype float16
    python -m cudaintosh.opbench sweep --out runs/softmax-sweep.json   # context lengths 128 to 2048, for the charts
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def timeit(fn, iters: int = 200, warmup: int = 20) -> float:
    """Median ms per call over several batches of `iters` calls, with one sync per batch."""
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.mps.synchronize()
        samples.append((time.perf_counter() - t0) / iters * 1000)
    samples.sort()
    return samples[len(samples) // 2]


def bench_gelu(dtype: torch.dtype) -> None:
    from cudaintosh.kernels.gelu import gelu_backward, gelu_forward

    # MLP activation of the small preset: batch 32 x block 256 x 4*384, plus a larger and a smaller size.
    shapes = [(32, 256, 1536), (32, 128, 1024), (64, 256, 1536)]
    print(f"{'shape':<18}{'dtype':<10}{'pass':<6}{'torch ms':>10}{'metal ms':>10}{'speedup':>9}{'GB/s metal':>12}")
    for shape in shapes:
        x = torch.randn(shape, device="mps", dtype=dtype)
        g = torch.randn(shape, device="mps", dtype=dtype)
        nbytes = x.numel() * x.element_size()
        for name, ref, ours, traffic in [
            ("fwd", lambda: F.gelu(x), lambda: gelu_forward(x), 2 * nbytes),
            ("bwd", lambda: torch.ops.aten.gelu_backward(g, x), lambda: gelu_backward(g, x), 3 * nbytes),
        ]:
            t_ref = timeit(ref)
            t_ours = timeit(ours)
            gbps = traffic / (t_ours / 1000) / 1e9
            print(f"{str(shape):<18}{str(dtype).split('.')[-1]:<10}{name:<6}{t_ref:>10.3f}{t_ours:>10.3f}"
                  f"{t_ref / t_ours:>8.2f}x{gbps:>12.0f}")


def bench_softmax(dtype: torch.dtype) -> None:
    from cudaintosh.kernels.softmax import causal_mask, causal_softmax, causal_softmax_reference

    # Attention scores of the small preset (32 x 6 heads x 256 x 256), plus a longer context.
    shapes = [(32, 6, 256, 256), (32, 4, 128, 128), (8, 6, 1024, 1024)]
    print(f"{'shape':<22}{'dtype':<10}{'pass':<10}{'torch ms':>10}{'metal ms':>10}{'speedup':>9}")
    for shape in shapes:
        scale = 0.125
        s = torch.randn(shape, device="mps", dtype=dtype, requires_grad=True)
        g = torch.randn(shape, device="mps", dtype=dtype)
        mask = causal_mask(shape[-2], shape[-1], "mps")  # built once, like the model's buffer
        cases = [
            ("fwd", lambda: causal_softmax_reference(s, scale, mask), lambda: causal_softmax(s, scale)),
            ("fwd+bwd",
             lambda: torch.autograd.grad(causal_softmax_reference(s, scale, mask), s, g),
             lambda: torch.autograd.grad(causal_softmax(s, scale), s, g)),
        ]
        for name, ref, ours in cases:
            t_ref = timeit(ref, iters=50)
            t_ours = timeit(ours, iters=50)
            print(f"{str(shape):<22}{str(dtype).split('.')[-1]:<10}{name:<10}{t_ref:>10.3f}{t_ours:>10.3f}"
                  f"{t_ref / t_ours:>8.2f}x")


def timeit_pair(ref, ours, iters: int, rounds: int = 7) -> tuple[float, float]:
    """Like timeit for two functions, alternating them round by round so a machine that heats up slows both alike."""
    for fn in (ref, ours):
        for _ in range(5):
            fn()
    torch.mps.synchronize()
    samples = ([], [])
    for _ in range(rounds):
        for fn, out in zip((ref, ours), samples):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.mps.synchronize()
            out.append((time.perf_counter() - t0) / iters * 1000)
    return tuple(sorted(s)[len(s) // 2] for s in samples)


def sweep_softmax(dtype: torch.dtype, out: Path | None) -> None:
    """Fused softmax against PyTorch's scale + masked_fill + softmax, forward + backward, at growing context length.

    The number of tokens per batch stays at 8192 (batch x T), as in the small GPT, with 6 heads. Whole causal attention
    (head size 64) is timed too: F.scaled_dot_product_attention(is_causal=True) against cudaintosh.ops.causal_attention.
    """
    import torch.nn.functional as F

    from cudaintosh.ops import causal_attention
    from cudaintosh.bench import versions
    from cudaintosh.kernels.softmax import causal_mask, causal_softmax, causal_softmax_reference
    from cudaintosh.thermal import thermal_name

    rows = []
    print(f"{'shape':<22}{'torch ms':>10}{'metal ms':>10}{'speedup':>9}{'sdpa ms':>10}{'cudaintosh':>10}  thermal")
    for T in (128, 256, 512, 1024, 2048):
        shape = (8192 // T, 6, T, T)
        s = torch.randn(shape, device="mps", dtype=dtype, requires_grad=True)
        g = torch.randn(shape, device="mps", dtype=dtype)
        mask = causal_mask(T, T, "mps")
        scale = 0.125
        t_ref, t_ours = timeit_pair(
            lambda: torch.autograd.grad(causal_softmax_reference(s, scale, mask), s, g),
            lambda: torch.autograd.grad(causal_softmax(s, scale), s, g),
            iters=max(2, 400 // T),
        )
        del s, g
        qkv = [torch.randn(shape[0], 6, T, 64, device="mps", dtype=dtype, requires_grad=True) for _ in range(3)]
        g = torch.randn(shape[0], 6, T, 64, device="mps", dtype=dtype)
        t_sdpa, t_attn = timeit_pair(
            lambda: torch.autograd.grad(F.scaled_dot_product_attention(*qkv, is_causal=True), qkv, g),
            lambda: torch.autograd.grad(causal_attention(*qkv), qkv, g),
            iters=max(2, 400 // T),
        )
        state = thermal_name()
        rows.append({"shape": list(shape), "context": T, "torch_ms": t_ref, "cudaintosh_ms": t_ours,
                     "sdpa_ms": t_sdpa, "attention_ms": t_attn, "thermal": state})
        print(f"{str(shape):<22}{t_ref:>10.3f}{t_ours:>10.3f}{t_ref / t_ours:>8.2f}x{t_sdpa:>10.3f}{t_attn:>10.3f}"
              f"  {state}", flush=True)
        del qkv, g
        torch.mps.empty_cache()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"machine": versions(), "date": time.strftime("%Y-%m-%d"), "dtype": str(dtype).split(".")[-1],
                "op": "scale + causal mask + softmax, forward + backward; attention: SDPA vs causal_attention"}
        out.write_text(json.dumps({**meta, "rows": rows}, indent=1))
        print(f"saved {out}")


def tune_attention(dtype: torch.dtype, head_dims: list[int], seq: int) -> None:
    """Time every launch shape (SIMD groups, block size) of each blocked attention kernel and print the fastest.

    Shapes are SmolLM2-like (batch 1, 9 query heads, 3 k/v heads; 8 and 8 for head dim 128). Configurations are timed
    in alternating rounds and the minimum is kept, so a Mac that heats up during the run does not favour the first
    ones. Copy the winners into CONFIG in cudaintosh/kernels/flash_attention.py.
    """
    from cudaintosh.kernels import flash_attention as fa
    from cudaintosh.thermal import thermal_name

    for D in head_dims:
        H, HKV = (8, 8) if D == 128 else (9, 3)
        q = torch.randn(1, H, seq, D, device="mps", dtype=dtype)
        k, v = (torch.randn(1, HKV, seq, D, device="mps", dtype=dtype) for _ in range(2))
        g = torch.randn(1, H, seq, D, device="mps", dtype=dtype)
        scale = D ** -0.5
        out, lse = fa.flash_forward(q, k, v, True, None, scale)
        delta = (g.float() * out.float()).sum(-1).contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        mask = fa._mask_arg(None, q.device)
        params = fa._params(q, k, v, g, True, None)
        original = dict(fa.CONFIG[D])
        blocks = [b for b in (16, 32, 64) if 2 * b * (D + 4) * 4 + 2 * b * 4 <= 32768]
        for kernel in ("fwd", "dq", "dkv"):
            calls = {}
            for nsg in (2, 4, 8):
                for blk in blocks:
                    config = dict(original, **{kernel: (nsg, blk)})
                    lib = fa._library(D, config)
                    name = {"fwd": "flash_fwd", "dq": "flash_bwd_dq", "dkv": "flash_bwd_dkv"}[kernel]
                    fn = getattr(lib, f"{name}_{fa.DTYPE_SUFFIX[dtype]}_{D}")
                    rows, heads = (seq, HKV) if kernel == "dkv" else (seq, H)
                    launch = {"threads": (math.ceil(rows / (nsg * 8)) * nsg * 32, heads, 1),
                              "group_size": (nsg * 32, 1, 1)}
                    if kernel == "fwd":
                        args = (out, lse, q, k, v, mask, params, scale)
                    elif kernel == "dq":
                        args = (dq, q, k, v, g, lse, delta, mask, params, scale)
                    else:
                        args = (dk, dv, q, k, v, g, lse, delta, mask, params, scale)
                    calls[(nsg, blk)] = (lambda fn=fn, args=args, launch=launch: fn(*args, **launch))
            best = {key: float("inf") for key in calls}
            for _ in range(3):  # rounds
                for key, fn in calls.items():
                    for _ in range(2):
                        fn()
                    torch.mps.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(5):
                        fn()
                    torch.mps.synchronize()
                    best[key] = min(best[key], (time.perf_counter() - t0) / 5 * 1000)
            ranking = sorted(best.items(), key=lambda kv: kv[1])
            text = "  ".join(f"{n}x{b}: {t:.2f}" for (n, b), t in ranking)
            print(f"head dim {D:>3} {str(dtype).split('.')[-1]:<9} {kernel:<4} current {original[kernel]}  "
                  f"best {ranking[0][0]}   {text}   ({thermal_name()})", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("op", choices=["gelu", "softmax", "sweep", "attention-tune"])
    p.add_argument("--head-dims", type=int, nargs="+", default=[64, 128], help="attention-tune only")
    p.add_argument("--seq", type=int, default=2048, help="attention-tune only")
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--out", type=Path, help="sweep only: save the results as JSON here")
    args = p.parse_args(argv)
    print(f"torch {torch.__version__}")
    dtype = getattr(torch, args.dtype)
    if args.op == "sweep":
        sweep_softmax(dtype, args.out)
    elif args.op == "attention-tune":
        tune_attention(dtype, args.head_dims, args.seq)
    else:
        {"gelu": bench_gelu, "softmax": bench_softmax}[args.op](dtype)


if __name__ == "__main__":
    main()
