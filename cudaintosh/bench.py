"""Train the same small GPT on PyTorch mps, PyTorch CPU and MLX, and compare time per step and memory.

    python -m cudaintosh.bench                      # all backends, "small" preset
    python -m cudaintosh.bench --backends mps mlx --steps 200
    python -m cudaintosh.bench --backends mlx --out runs/mlx.json     # one backend at a time, when the Mac is cool
    python -m cudaintosh.bench --merge runs/mps.json runs/mlx.json --out docs/data/bench.json

Each backend runs in its own process so memory numbers do not leak from one run into the next. A fanless Mac slows
down after two or three backends in a row, so for numbers you want to publish, run one backend per command with a
pause in between and merge the files: the merged file keeps each result's own date and thermal record.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

from cudaintosh.config import PRESETS, preset
from cudaintosh.thermal import STATES, thermal_name, thermal_state

BACKENDS = ["mps", "cpu", "mlx"]
# PyTorch backends that go through cudaintosh.optimize, and the options they pass to it. "cudaintosh" is the plain
# PyTorch model with every pattern switched on and cudaintosh.AdamW; "cudaintosh-model" is the same model with
# PyTorch's default AdamW, to show what the model kernels alone give; the last two switch on one pattern at a time.
CUDAINTOSH_BACKENDS = {
    "cudaintosh": {},
    "cudaintosh-model": {},
    "mps-metal-gelu": {"attention": False},
    "mps-fused-softmax": {"gelu": False},
}
# The optimizer each PyTorch backend uses (default: torch.optim.AdamW with its default implementation).
OPTIMIZERS = {"cudaintosh": "cudaintosh", "mps-fused-adam": "torch-fused"}
EXTRA_BACKENDS = ["cudaintosh", "cudaintosh-model", "mps-fused-adam", "mps-sdpa", "mlx-sdpa", "mlx-compiled",
                  "mps-metal-gelu", "mps-fused-softmax"]
RUNS_DIR = Path("runs")  # relative to where you run the bench, so the JSON is easy to find


def _sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()


def versions() -> dict:
    """Machine and library versions, saved with every result so numbers always carry their conditions."""
    out = {"python": platform.python_version(), "macos": platform.mac_ver()[0]}
    try:
        out["chip"] = _sysctl("machdep.cpu.brand_string")
        out["ram_gb"] = round(int(_sysctl("hw.memsize")) / 2**30)
    except Exception:
        pass
    for mod in ("torch", "mlx.core", "numpy", "transformers"):
        try:
            out[mod.split(".")[0]] = __import__(mod, fromlist=["__version__"]).__version__
        except Exception:
            pass
    return out


def run_worker(backend: str, args) -> dict:
    from cudaintosh import data, train

    ds = data.load()
    cfg = preset(args.preset, vocab_size=ds.vocab_size, batch_size=args.batch_size, block_size=args.block_size)
    if backend.startswith("mlx"):
        gen = train.train_mlx(cfg, ds, args.steps, sdpa=backend == "mlx-sdpa", compile=backend == "mlx-compiled")
    else:
        device = "cpu" if backend == "cpu" else "mps"
        gen = train.train_torch(cfg, ds, args.steps, device=device, sdpa=backend == "mps-sdpa",
                                cudaintosh=CUDAINTOSH_BACKENDS.get(backend),
                                optimizer=OPTIMIZERS.get(backend, "torch"))

    records = []
    params = None
    for r in gen:
        if r["event"] == "start":
            params = r["params"]
            continue
        r["thermal"] = thermal_state()
        records.append(r)
        if r["step"] % max(1, args.steps // 10) == 0 or r["step"] == args.steps - 1:
            print(f"  [{backend}] step {r['step']:4d}  loss {r['loss']:.4f}  {r['ms']:8.1f} ms",
                  file=sys.stderr, flush=True)

    tokens_per_step = cfg.batch_size * cfg.block_size
    summary = train.summarize(records, args.warmup, tokens_per_step)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    if backend.startswith("mlx"):
        import mlx.core as mx

        mem = {"peak_gpu_bytes": mx.get_peak_memory(), "gpu_mem_kind": "mx.get_peak_memory (true peak)"}
    elif backend != "cpu":
        import torch

        mem = {
            "peak_gpu_bytes": max(r["mem"] for r in records),
            "gpu_mem_kind": "max of torch.mps.current_allocated_memory after forward, backward and optimizer step",
            "driver_bytes_end": torch.mps.driver_allocated_memory(),
        }
    else:
        mem = {}
    return {
        "backend": backend,
        "config": cfg.as_dict(),
        "params": params,
        "tokens_per_step": tokens_per_step,
        **summary,
        **mem,
        "peak_rss_bytes": peak_rss,
        "nominal_share": sum(r["thermal"] == 0 for r in records[args.warmup:]) / max(1, len(records) - args.warmup),
        "losses": [r["loss"] for r in records],
        "ms": [r["ms"] for r in records],
        "thermal": [r["thermal"] for r in records],
    }


def run_lockstep(backends: list[str], args) -> list[dict]:
    """PyTorch backends in one process, one step each in turn (order flipped every step), so they share conditions.

    Time only: the models live in the same process, so their memory numbers would mix and are not reported. Each
    backend gets `speedup_vs_<first>`, the median over neighbouring step pairs of first-backend ms / this backend's ms.
    """
    import numpy as np

    from cudaintosh import data, train

    ds = data.load()
    cfg = preset(args.preset, vocab_size=ds.vocab_size, batch_size=args.batch_size, block_size=args.block_size)
    gens = {b: train.train_torch(cfg, ds, args.steps, sdpa=b == "mps-sdpa", cudaintosh=CUDAINTOSH_BACKENDS.get(b),
                                 optimizer=OPTIMIZERS.get(b, "torch")) for b in backends}
    params = {b: next(g)["params"] for b, g in gens.items()}
    records: dict[str, list] = {b: [] for b in backends}
    for step in range(args.steps):
        for b in (backends if step % 2 == 0 else list(reversed(backends))):
            r = next(gens[b])
            r["thermal"] = thermal_state()
            records[b].append(r)
    results = []
    for b in backends:
        recs = records[b]
        summary = train.summarize(recs, args.warmup, cfg.batch_size * cfg.block_size)
        results.append({"backend": b, "config": cfg.as_dict(), "params": params[b],
                        "tokens_per_step": cfg.batch_size * cfg.block_size, **summary, "peak_rss_bytes": 0,
                        "nominal_share": sum(r["thermal"] == 0 for r in recs[args.warmup:])
                        / max(1, len(recs) - args.warmup),
                        "losses": [r["loss"] for r in recs], "ms": [r["ms"] for r in recs],
                        "thermal": [r["thermal"] for r in recs], "lockstep": True})
    base = results[0]
    for r in results[1:]:
        pairs = [x / y for x, y in zip(base["ms"][args.warmup:], r["ms"][args.warmup:])]
        r["speedup_vs_" + base["backend"]] = float(np.median(pairs))
        r["pair_speedups"] = pairs
        print(f"{r['backend']}: {np.median(pairs):.3f}x vs {base['backend']} (median of {len(pairs)} step pairs, "
              f"p10 {np.percentile(pairs, 10):.3f}x, p90 {np.percentile(pairs, 90):.3f}x)")
    return results


def wait_cool(max_s: float) -> None:
    t0 = time.time()
    if thermal_state() > 0 and max_s > 0:
        print(f"  waiting for the thermal state to return to nominal (now {thermal_name()})", flush=True)
    while thermal_state() > 0 and time.time() - t0 < max_s:
        time.sleep(2)


def fmt_bytes(n) -> str:
    if not n:
        return "-"
    return f"{n / 2**20:,.0f} MB"


def print_table(results: list[dict]) -> None:
    base = next((r for r in results if r["backend"] == "mps"), None)
    hdr = (f"{'backend':<16}{'ms/step':>10}{'p10-p90':>16}{'tok/s':>10}{'vs mps':>8}{'gpu mem':>10}{'rss':>10}"
           f"{'loss':>8}{'cool':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if "error" in r:
            print(f"{r['backend']:<16} FAILED: {r['error']}")
            continue
        speed = f"{base['ms_median'] / r['ms_median']:.2f}x" if base and "error" not in base else "-"
        spread = f"{r['ms_p10']:.1f}-{r['ms_p90']:.1f}"
        print(
            f"{r['backend']:<16}{r['ms_median']:>10.1f}{spread:>16}{r['tokens_per_s']:>10,.0f}{speed:>8}"
            f"{fmt_bytes(r.get('peak_gpu_bytes')):>10}{fmt_bytes(r['peak_rss_bytes']):>10}"
            f"{r['loss_last10_mean']:>8.3f}{r['nominal_share']:>7.0%}"
        )


def merge(files: list[Path], out: Path) -> None:
    """Merge bench result files into one. The same backend in two files is an error: pick one run."""
    data = [json.loads(f.read_text()) for f in files]
    presets = {d["preset"] for d in data}
    if len(presets) != 1:
        raise SystemExit(f"cannot merge results of different presets: {sorted(presets)}")
    results, seen = [], {}
    for f, d in zip(files, data):
        for r in d["results"]:
            if r["backend"] in seen:
                raise SystemExit(f"{r['backend']} is in both {seen[r['backend']]} and {f}")
            seen[r["backend"]] = f
            r.setdefault("date", d["date"])
            results.append(r)
    merged = {"machine": data[0]["machine"], "date": max(d["date"] for d in data), "preset": data[0]["preset"],
              "merged_from": [str(f) for f in files], "results": results}
    print_table(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1))
    print(f"\nsaved {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS + EXTRA_BACKENDS)
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--steps", type=int, default=50, help="steps per backend (GPU backends)")
    p.add_argument("--cpu-steps", type=int, default=20, help="steps for the CPU backend, which is much slower")
    p.add_argument("--warmup", type=int, default=10, help="steps excluded from timing")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--block-size", type=int)
    p.add_argument("--cooldown", type=float, default=30,
                   help="before each backend, wait up to this many seconds for the thermal state to return to nominal")
    p.add_argument("--out", type=Path, help="where to save the JSON results (default: runs/bench-<time>.json)")
    p.add_argument("--merge", nargs="+", type=Path, metavar="FILE",
                   help="instead of running, merge result files (one backend each, say) into --out")
    p.add_argument("--lockstep", action="store_true",
                   help="PyTorch backends only: run them in one process, one step each in turn (time only, no memory)")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker:
        print(json.dumps(run_worker(args.worker, args)))
        return
    if args.merge:
        merge(args.merge, args.out or RUNS_DIR / f"bench-merged-{time.strftime('%Y%m%d-%H%M%S')}.json")
        return

    from cudaintosh.data import download

    download()
    cfg = preset(args.preset, batch_size=args.batch_size, block_size=args.block_size)
    info = versions()
    print(f"{info.get('chip', '?')} {info.get('ram_gb', '?')} GB, macOS {info['macos']}, "
          f"torch {info.get('torch')}, mlx {info.get('mlx')}")
    print(f"preset {args.preset}: {cfg.n_layer} layers, {cfg.n_head} heads, n_embd {cfg.n_embd}, "
          f"block {cfg.block_size}, batch {cfg.batch_size}\n")

    results = []
    if args.lockstep:
        wait_cool(args.cooldown)
        print(f"lockstep: {', '.join(args.backends)} ({args.steps} steps each, thermal state {thermal_name()})")
        results = run_lockstep(args.backends, args)
        for r in results:
            r["date"] = time.strftime("%Y-%m-%d %H:%M")
    for backend in ([] if args.lockstep else args.backends):
        steps = args.cpu_steps if backend == "cpu" else args.steps
        cmd = [sys.executable, "-m", "cudaintosh.bench", "--worker", backend, "--preset", args.preset,
               "--steps", str(steps), "--warmup", str(min(args.warmup, steps // 2))]
        if args.batch_size:
            cmd += ["--batch-size", str(args.batch_size)]
        if args.block_size:
            cmd += ["--block-size", str(args.block_size)]
        wait_cool(args.cooldown)
        state_before = thermal_name()
        print(f"running {backend} ({steps} steps, thermal state {state_before})", flush=True)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            results.append({"backend": backend, "error": f"exit code {proc.returncode}"})
            continue
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        result["date"] = time.strftime("%Y-%m-%d %H:%M")
        result["thermal_before"] = state_before
        results.append(result)

    print()
    print_table(results)
    out = args.out or RUNS_DIR / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"machine": info, "date": time.strftime("%Y-%m-%d"), "preset": args.preset,
                               "thermal_levels": STATES, "results": results}, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
