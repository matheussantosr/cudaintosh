"""Find where a PyTorch mps training step spends its time, and which ops touch the CPU.

    python -m cudaintosh.profile                 # small preset
    python -m cudaintosh.profile --steps 5 --trace traces/mps.json

Two views:

1. Synchronous per-op timing. A TorchDispatchMode runs every aten op (forward, backward and optimizer) and calls
   torch.mps.synchronize() after each one, so the wall time of the op is roughly its GPU time plus one round trip.
   The round trip (a one-element op plus a sync) is measured and subtracted, so tiny ops come out near zero. This
   makes the step slower overall, but it shows which ops the GPU time goes to, which the CPU-side profiler cannot
   do on mps (kernels run asynchronously).
2. CPU fallbacks. The same mode records any op that receives or returns a CPU tensor while the model is on mps,
   and the run is done with PYTORCH_ENABLE_MPS_FALLBACK=1 so ops without an mps kernel warn instead of failing.

With --trace, a torch.profiler trace (CPU-side dispatch view, open it in chrome://tracing or Perfetto) is saved too.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten  # noqa: E402

from cudaintosh import data  # noqa: E402
from cudaintosh.config import PRESETS, preset  # noqa: E402
from cudaintosh.data import Batches  # noqa: E402
from cudaintosh.models.torch_gpt import GPT  # noqa: E402

# Ops that only change metadata (views) and launch no GPU work.
VIEW_OPS = {
    "view", "_unsafe_view", "t", "transpose", "permute", "expand", "split", "split_with_sizes", "slice", "select",
    "unsqueeze", "squeeze", "alias", "detach", "as_strided", "_reshape_alias", "unbind", "reshape", "lift_fresh",
}

CATEGORIES = [
    ("matmul", ("mm", "bmm", "addmm", "matmul", "linear", "baddbmm")),
    ("softmax", ("_softmax", "_softmax_backward_data")),
    ("layernorm", ("native_layer_norm", "native_layer_norm_backward")),
    ("gelu", ("gelu", "gelu_backward")),
    ("cross-entropy", ("_log_softmax", "_log_softmax_backward_data", "nll_loss_forward", "nll_loss_backward")),
    ("embedding", ("embedding", "embedding_dense_backward")),
    ("optimizer (_foreach_*)", ("_foreach_", "_fused_adam")),
    ("mask (masked_fill/where)", ("masked_fill", "where")),
]


def category(op: str) -> str:
    for name, keys in CATEGORIES:
        if any(op == k or op.startswith(k) for k in keys):
            return name
    return "other elementwise / copies"


def base_name(func) -> str:
    return func._schema.name.split("::")[-1]


class SyncTimer(TorchDispatchMode):
    def __init__(self, device: str = "mps"):
        super().__init__()
        self.device = device
        self.times = defaultdict(float)
        self.counts = defaultdict(int)
        self.cpu_ops = defaultdict(int)
        self.sync_cost = self._measure_sync()

    @staticmethod
    def _measure_sync(n: int = 300) -> float:
        # Round trip of a one-element op plus a sync: launch + commit + wait, with almost no GPU work.
        x = torch.zeros(1, device="mps")
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            x.add_(1)
            torch.mps.synchronize()
        return (time.perf_counter() - t0) / n

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = base_name(func)
        t0 = time.perf_counter()
        out = func(*args, **kwargs)
        if name not in VIEW_OPS:
            torch.mps.synchronize()
            dt = time.perf_counter() - t0 - self.sync_cost
            self.times[name] += max(dt, 0.0)
            self.counts[name] += 1
        devices = {t.device.type for t in tree_flatten((args, kwargs, out))[0] if isinstance(t, torch.Tensor)}
        if "cpu" in devices and name not in ("_to_copy", "copy_"):
            self.cpu_ops[name] += 1
        return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--steps", type=int, default=5, help="profiled steps (after warm-up)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--sdpa", action="store_true")
    p.add_argument("--fused-adam", action="store_true", help="use AdamW(fused=True)")
    p.add_argument("--trace", type=Path, help="also save a torch.profiler chrome trace here")
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args(argv)

    ds = data.load()
    cfg = preset(args.preset, vocab_size=ds.vocab_size)
    torch.manual_seed(0)
    model = GPT(cfg, sdpa=args.sdpa).to("mps")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            **({"fused": True} if args.fused_adam else {}))
    batches = Batches(ds.train, cfg.batch_size, cfg.block_size)

    def step():
        xb, yb = batches.next()
        x = torch.from_numpy(xb).long().to("mps")
        y = torch.from_numpy(yb).long().to("mps")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    for _ in range(args.warmup):
        step().item()
    torch.mps.synchronize()

    # Plain timing for reference.
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step().item()
    torch.mps.synchronize()
    plain_ms = (time.perf_counter() - t0) / args.steps * 1000

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        timer = SyncTimer()
        with timer:
            for _ in range(args.steps):
                step().item()
    fallback_warnings = sorted({str(w.message).split("\n")[0] for w in caught if "fall back" in str(w.message)})

    total = sum(timer.times.values())
    print(f"preset {args.preset}, sdpa={args.sdpa}, fused_adam={args.fused_adam}, {args.steps} steps")
    print(f"plain step: {plain_ms:.1f} ms   "
          f"step with sync after every op: {total / args.steps * 1000:.1f} ms of op time "
          f"(after subtracting a {timer.sync_cost * 1e6:.0f} us round trip per op)")
    n_ops = sum(timer.counts.values()) / args.steps
    print(f"GPU-launching aten ops per step: {n_ops:.0f}\n")

    by_cat = defaultdict(float)
    cat_counts = defaultdict(int)
    for name, t in timer.times.items():
        by_cat[category(name)] += t
        cat_counts[category(name)] += timer.counts[name]
    print(f"{'category':<28}{'ms/step':>10}{'share':>8}{'ops/step':>10}")
    for cat, t in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        print(f"{cat:<28}{t / args.steps * 1000:>10.2f}{t / total:>8.1%}{cat_counts[cat] / args.steps:>10.0f}")

    print(f"\n{'aten op':<36}{'ms/step':>10}{'share':>8}{'calls/step':>12}{'us/call':>10}")
    for name, t in sorted(timer.times.items(), key=lambda kv: -kv[1])[: args.top]:
        c = timer.counts[name]
        print(f"{name:<36}{t / args.steps * 1000:>10.2f}{t / total:>8.1%}{c / args.steps:>12.0f}{t / c * 1e6:>10.0f}")

    # The optimizer on its own, timed without per-op syncs.
    for _ in range(3):
        opt.step()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        opt.step()
    torch.mps.synchronize()
    print(f"\noptimizer.step() alone, no per-op sync: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms")

    print("\nops that touched a CPU tensor:", dict(timer.cpu_ops) or "none")
    print("mps fallback warnings:", fallback_warnings or "none")

    if args.trace:
        from torch.profiler import ProfilerActivity, profile

        args.trace.parent.mkdir(parents=True, exist_ok=True)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            for _ in range(args.steps):
                step().item()
        prof.export_chrome_trace(str(args.trace))
        print(f"\ntorch.profiler (CPU dispatch time, not GPU time), top ops by self CPU time:")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
        print(f"trace saved to {args.trace}")


if __name__ == "__main__":
    main()
