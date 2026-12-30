"""How long a context (or how big a batch) fits in a full training step on this Mac, with and without cudaintosh.

    python -m cudaintosh.memory search --model HuggingFaceTB/SmolLM2-135M      # longest sequence, batch 1
    python -m cudaintosh.memory search --model openai-community/gpt2 --mode batch --seq 1024
    python -m cudaintosh.memory speed --model HuggingFaceTB/SmolLM2-135M --lengths 512 1024 2048
    python -m cudaintosh.memory loss --model HuggingFaceTB/SmolLM2-135M --dtype bfloat16
    python -m cudaintosh.memory merge runs/memory-*.json --out docs/data/memory.json

A training step is the real thing: forward, backward and an AdamW step on a Hugging Face model, with random tokens
as input and labels. Each attempt runs in a fresh Python process, so an out-of-memory error cannot leave the next
attempt with a fragmented or half-full allocator, and every attempt starts from the same state.

Safety on a 16 GB Mac. PyTorch lets the GPU allocate up to 1.7 x the "recommended" working set by default, which
on a 16 GB machine is enough to push macOS into heavy swapping. The children run with
PYTORCH_MPS_HIGH_WATERMARK_RATIO = 0.8 (`--memory-fraction`), so an attempt that needs more raises a clean
out-of-memory error instead. Lengths are capped (`--max-seq`, and the model's own position limit unless
`--beyond-positions` is given), the search climbs by doubling and stops at the first failure, and each attempt
has a timeout. The longest length found is therefore "the longest that fits under this cap", not under 16 GB.

Peak memory is sampled after the forward pass, after the backward pass and after the optimizer step:
torch.mps.current_allocated_memory() (live tensors) and torch.mps.driver_allocated_memory() (everything the
process holds from the Metal driver, including PyTorch's cache of freed blocks). A peak in the middle of the
backward pass can be missed by the first; the second keeps freed blocks, so it tends to include it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUNS_DIR = Path("runs")
BACKENDS = ["sdpa", "cudaintosh"]
# "cudaintosh" is cudaintosh.optimize with PyTorch's AdamW; "cudaintosh-adamw" adds cudaintosh.AdamW.
EXTRA_BACKENDS = ["cudaintosh-adamw", "eager"]
DEFAULT_MODELS = ["HuggingFaceTB/SmolLM2-135M", "openai-community/gpt2"]


# ---------------------------------------------------------------------------------------------------------------------
# One attempt, in its own process.


def load_model(name: str, backend: str, dtype_name: str, checkpointing: bool = False):
    """A Hugging Face causal LM on mps with the given attention backend, in training mode, without dropout.

    Dropout is switched off everywhere (GPT-2 has it by default) so both backends do exactly the same computation;
    with attention dropout on, cudaintosh hands those layers to SDPA anyway.
    """
    import torch
    import transformers

    import cudaintosh

    config = transformers.AutoConfig.from_pretrained(name)
    for key in ("attn_pdrop", "resid_pdrop", "embd_pdrop", "attention_dropout", "hidden_dropout", "dropout"):
        if isinstance(getattr(config, key, None), float):
            setattr(config, key, 0.0)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, config=config, dtype=getattr(torch, dtype_name), attn_implementation="sdpa" if backend != "eager"
        else "eager").to("mps")
    if backend.startswith("cudaintosh"):
        cudaintosh.optimize(model, verbose=False)
    if checkpointing:
        # Recompute each layer's activations in backward instead of keeping them: the usual way to fit long context.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def max_positions(name: str) -> int | None:
    import transformers

    config = transformers.AutoConfig.from_pretrained(name)
    return getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None)


def run_attempt(args) -> dict:
    """Train for a few steps at (batch, seq). Returns timings, peak memory and thermal states; raises on failure."""
    import numpy as np
    import torch

    import cudaintosh
    from cudaintosh.thermal import thermal_state

    torch.manual_seed(0)
    model = load_model(args.model, args.backend, args.dtype, args.checkpointing)
    opt = (cudaintosh.AdamW if args.backend == "cudaintosh-adamw" else torch.optim.AdamW)(model.parameters(), lr=1e-5)
    gen = torch.Generator().manual_seed(1)
    vocab = model.config.vocab_size
    peak_alloc = peak_driver = 0
    ms, losses, thermal = [], [], []

    def sample():
        nonlocal peak_alloc, peak_driver
        peak_alloc = max(peak_alloc, torch.mps.current_allocated_memory())
        peak_driver = max(peak_driver, torch.mps.driver_allocated_memory())

    serve = getattr(args, "serve", False)
    for i in itertools.count():
        # --serve: the parent says when to take each step ("step" on stdin), so several backends can take turns.
        if (sys.stdin.readline().strip() != "step") if serve else i >= args.steps:
            break
        ids = torch.randint(0, vocab, (args.batch, args.seq), generator=gen).to("mps")
        torch.mps.synchronize()
        thermal.append(thermal_state())
        t0 = time.perf_counter()
        loss = model(input_ids=ids, labels=ids).loss
        sample()
        loss.backward()
        sample()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sample()
        losses.append(loss.item())  # also waits for the GPU
        ms.append((time.perf_counter() - t0) * 1000)
        if serve:
            print(json.dumps({"step_ms": ms[-1], "thermal": thermal[-1]}), flush=True)
    report = cudaintosh.report(model)
    timed = ms[args.warmup:] or ms
    return {
        "ok": True,
        "ms": ms,
        "ms_median": float(np.median(timed)),
        "tokens_per_s": args.batch * args.seq / (float(np.median(timed)) / 1000),
        "losses": losses,
        "thermal": thermal,
        "peak_allocated_bytes": peak_alloc,
        "peak_driver_bytes": peak_driver,
        "fallbacks": dict(report.fallbacks) if report else {},
    }


def worker_main(args) -> None:
    try:
        result = run_attempt(args)
    except (RuntimeError, MemoryError) as e:  # MPS out-of-memory is a RuntimeError
        message = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        oom = "out of memory" in message.lower() or "invalid buffer size" in message.lower()
        result = {"ok": False, "oom": oom, "error": message[:300]}
    print(json.dumps(result), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# The parent: launches attempts, searches, saves.


def attempt(args, backend: str, batch: int, seq: int, steps: int, warmup: int) -> dict:
    """Run one attempt in a fresh process with the memory cap; never raises."""
    env = dict(os.environ)
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(args.memory_fraction)
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = str(min(args.memory_fraction, 0.6))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    cmd = [sys.executable, "-m", "cudaintosh.memory", "worker", "--model", args.model, "--backend", backend,
           "--dtype", args.dtype, "--batch", str(batch), "--seq", str(seq), "--steps", str(steps),
           "--warmup", str(warmup)] + (["--checkpointing"] if args.checkpointing else [])
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                              timeout=args.timeout)
        lines = [line for line in proc.stdout.strip().splitlines() if line.startswith("{")]
        if lines:
            result = json.loads(lines[-1])
        else:
            tail = proc.stderr.strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            result = {"ok": False, "oom": False, "error": tail[0][:300]}
    except subprocess.TimeoutExpired:
        result = {"ok": False, "oom": False, "error": f"timed out after {args.timeout} s"}
    result.update({"model": args.model, "backend": backend, "dtype": args.dtype, "batch": batch, "seq": seq,
                   "checkpointing": args.checkpointing, "wall_s": round(time.time() - t0, 1)})
    return result


def hottest(r: dict) -> str:
    """The highest thermal pressure level seen during an attempt's steps ("nominal" for an unthrottled run)."""
    from cudaintosh.thermal import thermal_name

    return thermal_name(max(r.get("thermal") or [-1]))


def describe(r: dict) -> str:
    if r["ok"]:
        return (f"ok   {r['ms_median']:8.0f} ms/step  {r['tokens_per_s']:8.0f} tok/s  "
                f"peak {r['peak_driver_bytes'] / 2**30:5.2f} GB driver, {r['peak_allocated_bytes'] / 2**30:5.2f} GB "
                f"tensors  thermal {hottest(r)}" + (f"  FALLBACKS {r['fallbacks']}" if r.get("fallbacks") else ""))
    return ("OOM  " if r.get("oom") else "FAIL ") + r.get("error", "")[:140]


def search(args, backend: str) -> dict:
    """Largest seq (mode "seq") or batch (mode "batch") whose training step completes, by doubling then bisecting."""
    step = args.granularity if args.mode == "seq" else 1
    limit = args.max_seq if args.mode == "seq" else args.max_batch
    value = args.start if args.mode == "seq" else 1
    tried, best, worst = [], None, None

    def run(v: int) -> bool:
        batch, seq = (args.batch, v) if args.mode == "seq" else (v, args.seq)
        wait_cool(args.cooldown, args.max_thermal)
        r = attempt(args, backend, batch, seq, steps=args.steps, warmup=1)
        tried.append(r)
        print(f"  {backend:<11} batch {batch:>3} seq {seq:>6}: {describe(r)}", flush=True)
        return r["ok"]

    # Climb by doubling until the first failure or the cap.
    while value <= limit:
        if run(value):
            best = value
            value *= 2
        else:
            worst = value
            break
    if best is None:
        return {"backend": backend, "best": None, "attempts": tried}
    if worst is None:
        if best < limit and run(limit):  # the cap itself may fit even when the doubling overshot it
            best = limit
        return {"backend": backend, "best": best, "capped": True, "attempts": tried}
    # Bisect between the last success and the first failure, to the granularity.
    lo, hi = best, worst
    while hi - lo > step:
        mid = (lo + hi) // 2 // step * step
        if mid <= lo:
            break
        if run(mid):
            lo = mid
        else:
            hi = mid
    return {"backend": backend, "best": lo, "capped": False, "first_failure": hi, "attempts": tried}


def wait_cool(max_s: float, level: int = 1) -> None:
    """Wait up to max_s seconds for the thermal state to drop to `level` or below (1 = moderate, "fair").

    A fanless Mac can sit at "heavy" for an hour while it charges, so waiting for "nominal" may never end; the
    commands that compare backends interleave them instead, so both see the same conditions. At "trapping" (3) or
    worse the wait has no time limit: nothing measured there would mean anything.
    """
    from cudaintosh.thermal import thermal_name, thermal_state

    t0 = time.time()
    if thermal_state() > level and max_s > 0:
        print(f"  waiting up to {max_s:.0f} s for thermal state <= {thermal_name(level)} (now {thermal_name()})",
              flush=True)
    while thermal_state() >= 3 or (thermal_state() > level and time.time() - t0 < max_s):
        time.sleep(2)


def save(args, kind: str, payload: dict) -> Path:
    from cudaintosh.bench import versions

    out = args.out or RUNS_DIR / f"memory-{kind}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"machine": versions(), "date": time.strftime("%Y-%m-%d"), "kind": kind,
            "memory_fraction": args.memory_fraction, **payload}
    out.write_text(json.dumps(data, indent=1))
    print(f"saved {out}")
    return out


def cmd_search(args) -> None:
    from cudaintosh.thermal import thermal_name

    if args.mode == "seq" and not args.beyond_positions:
        positions = max_positions(args.model)
        if positions and positions < args.max_seq:
            print(f"{args.model} has {positions} positions; capping the search there (--beyond-positions to go on)")
            args.max_seq = positions
    print(f"{args.model}, {args.dtype}, mode {args.mode}" + (", gradient checkpointing" if args.checkpointing else "")
          + f", memory cap {args.memory_fraction} x recommended working set, thermal state {thermal_name()}")
    results = [search(args, b) for b in args.backends]
    for r in results:
        what = "seq" if args.mode == "seq" else "batch"
        cap = " (the cap; it may fit more)" if r.get("capped") else ""
        print(f"{r['backend']:<11} longest {what} that trains: {r['best']}{cap}")
    save(args, "search", {"model": args.model, "dtype": args.dtype, "checkpointing": args.checkpointing, "mode": args.mode,
                          "batch": args.batch if args.mode == "seq" else None,
                          "seq": args.seq if args.mode == "batch" else None,
                          "cap": args.max_seq if args.mode == "seq" else args.max_batch, "results": results})


def cmd_speed(args) -> None:
    """Tokens per second at a few lengths, the backends in lockstep: one step each in turn, in separate processes.

    For each length one worker process per backend loads the model; then the parent tells them to take one training
    step at a time, alternating, with the order flipped every step (A B, B A, ...). A fanless Mac that heats up or
    cools down during the measurement then slows every backend alike, and each pair of neighbouring steps gives a
    ratio. The median of those ratios is the number to trust; the absolute times carry the thermal state they were
    measured in. Both processes are alive at the same time, so each one's peak memory is its own.
    """
    import numpy as np

    from cudaintosh.thermal import thermal_name, thermal_state

    rows = []
    for seq in args.lengths:
        wait_cool(args.cooldown, args.max_thermal)
        state = thermal_name()
        procs = {b: _serve(args, b, args.batch, seq) for b in args.backends}
        steps: dict[str, list] = {b: [] for b in args.backends}
        failed: dict[str, dict] = {}
        for i in range(args.warmup + args.steps):
            while thermal_state() >= 3:  # trapping or worse: wait, do not measure
                time.sleep(5)
            for b in (args.backends if i % 2 == 0 else list(reversed(args.backends))):
                if b in failed:
                    continue
                procs[b].stdin.write("step\n")
                procs[b].stdin.flush()
                reply = _read_json(procs[b])
                if "step_ms" in reply:
                    steps[b].append(reply)
                else:
                    failed[b] = reply
        results = {}
        for b, proc in procs.items():
            if b not in failed:
                proc.stdin.write("done\n")
                proc.stdin.flush()
                r = _read_json(proc)
            else:
                r = failed[b]
            proc.wait()
            r.update({"model": args.model, "backend": b, "dtype": args.dtype, "batch": args.batch, "seq": seq,
                      "checkpointing": args.checkpointing, "thermal_before": state})
            if r.get("ok"):
                timed = r["ms"][args.warmup:]
                r.update({"ms_median": float(np.median(timed)), "ms_p10": float(np.percentile(timed, 10)),
                          "ms_p90": float(np.percentile(timed, 90)),
                          "tokens_per_s": args.batch * seq / (float(np.median(timed)) / 1000),
                          "thermal": r["thermal"][args.warmup:]})
            results[b] = r
            print(f"  {b:<16} batch {args.batch} seq {seq:>6} (thermal {state}): {describe(r)}", flush=True)
        base = results[args.backends[0]]
        for b in args.backends[1:]:
            r = results[b]
            if r.get("ok") and base.get("ok"):
                pairs = [x / y for x, y in zip(base["ms"][args.warmup:], r["ms"][args.warmup:])]
                r["pair_speedups"] = pairs
                r["speedup"] = float(np.median(pairs))
                print(f"  seq {seq}: {b} {r['speedup']:.2f}x vs {args.backends[0]} (median of {len(pairs)} step pairs, "
                      f"p10 {np.percentile(pairs, 10):.2f}x, p90 {np.percentile(pairs, 90):.2f}x)", flush=True)
        rows.extend(results.values())
    save(args, "speed", {"model": args.model, "dtype": args.dtype, "checkpointing": args.checkpointing,
                         "batch": args.batch, "steps": args.steps, "warmup": args.warmup, "lockstep": True,
                         "results": rows})


def _serve(args, backend: str, batch: int, seq: int) -> subprocess.Popen:
    env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO=str(args.memory_fraction),
               PYTORCH_MPS_LOW_WATERMARK_RATIO=str(min(args.memory_fraction, 0.6)), TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-m", "cudaintosh.memory", "worker", "--serve", "--model", args.model, "--backend",
           backend, "--dtype", args.dtype, "--batch", str(batch), "--seq", str(seq), "--warmup", "0"]
    cmd += ["--checkpointing"] if args.checkpointing else []
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, env=env)


def _read_json(proc: subprocess.Popen) -> dict:
    for line in proc.stdout:
        if line.startswith("{"):
            return json.loads(line)
    return {"ok": False, "oom": False, "error": f"worker exited with code {proc.wait()}"}


def cmd_loss(args) -> None:
    """A short training run on real text with each backend: the loss curves should lie on top of each other."""
    rows = []
    for backend in args.backends:
        wait_cool(args.cooldown, args.max_thermal)
        env_args = argparse.Namespace(**{**vars(args), "backend": backend})
        r = _loss_run_subprocess(env_args)
        rows.append(r)
        if r.get("ok"):
            print(f"  {backend:<11} losses {[round(x, 3) for x in r['losses'][:3]]} ... "
                  f"{[round(x, 3) for x in r['losses'][-3:]]}", flush=True)
        else:
            print(f"  {backend:<11} {describe(r)}")
    ok = [r for r in rows if r.get("ok")]
    for other in ok[1:]:
        diff = max(abs(a - b) for a, b in zip(ok[0]["losses"], other["losses"]))
        print(f"largest difference between the {ok[0]['backend']} and {other['backend']} loss curves: {diff:.2e}")
    save(args, "loss", {"model": args.model, "dtype": args.dtype, "checkpointing": args.checkpointing, "batch": args.batch, "seq": args.seq,
                        "steps": args.steps, "results": rows})


def _loss_run_subprocess(args) -> dict:
    cmd = [sys.executable, "-m", "cudaintosh.memory", "loss-worker", "--model", args.model, "--backend",
           args.backend, "--dtype", args.dtype, "--batch", str(args.batch), "--seq", str(args.seq), "--steps",
           str(args.steps), "--lr", str(args.lr)]
    env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO=str(args.memory_fraction),
               PYTORCH_MPS_LOW_WATERMARK_RATIO=str(min(args.memory_fraction, 0.6)), TOKENIZERS_PARALLELISM="false")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, env=env, timeout=args.timeout)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    result = json.loads(lines[-1]) if lines else {"ok": False, "error": f"exit code {proc.returncode}"}
    result.update({"backend": args.backend, "model": args.model, "dtype": args.dtype})
    return result


def loss_worker_main(args) -> None:
    import torch
    import transformers

    import cudaintosh
    from cudaintosh.data import download
    from cudaintosh.thermal import thermal_state

    torch.manual_seed(0)
    model = load_model(args.model, args.backend, args.dtype, args.checkpointing)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    ids = tok(download().read_text()[:400_000], return_tensors="pt").input_ids[0]
    opt = (cudaintosh.AdamW if args.backend == "cudaintosh-adamw" else torch.optim.AdamW)(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(1)
    losses, thermal = [], []
    for _ in range(args.steps):
        thermal.append(thermal_state())
        starts = torch.randint(0, len(ids) - args.seq - 1, (args.batch,), generator=gen)
        x = torch.stack([ids[s:s + args.seq] for s in starts]).to("mps")
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    report = cudaintosh.report(model)
    print(json.dumps({"ok": True, "losses": losses, "thermal": thermal,
                      "fallbacks": dict(report.fallbacks) if report else {}}))


def cmd_merge(args) -> None:
    """Merge result files of the same kind (for example one per backend, run at different times) into one."""
    files = [json.loads(Path(f).read_text()) for f in args.files]
    kinds = {f["kind"] for f in files}
    if len(kinds) != 1:
        raise SystemExit(f"cannot merge different kinds: {kinds}")
    merged = dict(files[0])
    merged["results"] = [r for f in files for r in f["results"]]
    merged["dates"] = sorted({f["date"] for f in files})
    merged["merged_from"] = [str(f) for f in args.files]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=1))
    print(f"merged {len(files)} files ({len(merged['results'])} results) into {args.out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s, steps: int, warmup: int):
        s.add_argument("--model", default=DEFAULT_MODELS[0])
        s.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS + EXTRA_BACKENDS)
        s.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
        s.add_argument("--batch", type=int, default=1)
        s.add_argument("--steps", type=int, default=steps)
        s.add_argument("--warmup", type=int, default=warmup)
        s.add_argument("--memory-fraction", type=float, default=0.8,
                       help="PYTORCH_MPS_HIGH_WATERMARK_RATIO for the attempts (default 0.8)")
        s.add_argument("--cooldown", type=float, default=600,
                       help="before each attempt, wait up to this many seconds for --max-thermal (default 600)")
        s.add_argument("--max-thermal", type=int, default=1,
                       help="thermal state to wait for: 0 nominal, 1 moderate (default), 2 heavy")
        s.add_argument("--timeout", type=float, default=900, help="seconds before an attempt is killed")
        s.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (recompute activations)")
        s.add_argument("--out", type=Path)

    s = sub.add_parser("search", help="longest sequence (or largest batch) that trains")
    common(s, steps=2, warmup=1)
    s.add_argument("--mode", choices=["seq", "batch"], default="seq")
    s.add_argument("--seq", type=int, default=1024, help="sequence length in batch mode")
    s.add_argument("--start", type=int, default=512, help="first length tried in seq mode")
    s.add_argument("--max-seq", type=int, default=32768)
    s.add_argument("--max-batch", type=int, default=256)
    s.add_argument("--granularity", type=int, default=256, help="seq mode: stop bisecting at this resolution")
    s.add_argument("--beyond-positions", action="store_true",
                   help="search past the model's max_position_embeddings (memory only; not a trained length)")

    s = sub.add_parser("speed", help="tokens per second at a few lengths, backends interleaved")
    common(s, steps=10, warmup=3)
    s.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])

    s = sub.add_parser("loss", help="short training run on real text: do the loss curves match?")
    common(s, steps=30, warmup=0)
    s.add_argument("--seq", type=int, default=512)
    s.add_argument("--lr", type=float, default=1e-4)

    s = sub.add_parser("merge", help="merge result files of the same kind")
    s.add_argument("files", nargs="+")
    s.add_argument("--out", type=Path, required=True)

    for name in ("worker", "loss-worker"):
        s = sub.add_parser(name, help=argparse.SUPPRESS)
        s.add_argument("--model", required=True)
        s.add_argument("--backend", required=True)
        s.add_argument("--dtype", default="float32")
        s.add_argument("--batch", type=int, default=1)
        s.add_argument("--seq", type=int, default=512)
        s.add_argument("--steps", type=int, default=2)
        s.add_argument("--warmup", type=int, default=1)
        s.add_argument("--lr", type=float, default=1e-4)
        s.add_argument("--checkpointing", action="store_true")
        s.add_argument("--serve", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "worker":
        worker_main(args)
    elif args.cmd == "loss-worker":
        loss_worker_main(args)
    else:
        {"search": cmd_search, "speed": cmd_speed, "loss": cmd_loss, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
