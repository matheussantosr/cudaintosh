"""Time a cudintosh kernel against the PyTorch op it replaces, on the shapes the small GPT uses.

    python -m cudintosh.opbench gelu
    python -m cudintosh.opbench softmax --dtype float16
"""

from __future__ import annotations

import argparse
import time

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
    from cudintosh.kernels.gelu import gelu_backward, gelu_forward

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
    from cudintosh.kernels.softmax import causal_mask, causal_softmax, causal_softmax_reference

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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=["gelu", "softmax"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    args = p.parse_args(argv)
    print(f"torch {torch.__version__}")
    {"gelu": bench_gelu, "softmax": bench_softmax}[args.op](getattr(torch, args.dtype))


if __name__ == "__main__":
    main()
