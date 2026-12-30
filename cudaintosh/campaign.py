"""Every v2 measurement in one resumable command: ops, end-to-end training steps, longest context, the v1 small GPT.

    python -m cudaintosh.campaign              # everything; results in docs/data/, then the charts
    python -m cudaintosh.campaign --dry-run    # print the plan (and what is already done) without running anything
    python -m cudaintosh.campaign --quick      # smoke test: tiny runs of a few parts, into runs/campaign-quick/
    python -m cudaintosh.campaign --only speed-smollm2-135m-float32-b1 --redo

Each part writes one JSON file. A part whose file already exists is skipped, so the campaign can be stopped (Ctrl-C)
and started again; --redo runs the selected parts again anyway. Parts run one after another, each in its own
processes (see the commands they print), and a failed part is reported and skipped, not fatal.

Fairness on a fanless Mac. Before each part the campaign waits up to --wait seconds for the macOS thermal pressure to
drop to "moderate" or below, and at "trapping" or worse it waits without a time limit. Speed comparisons run PyTorch
and cudaintosh in lockstep (`python -m cudaintosh.memory speed`, `python -m cudaintosh.bench --lockstep`): one
training step each in turn, so heat slows both alike, and the headline is the median ratio over neighbouring step
pairs. Every result keeps the thermal state of each step; a row measured above "moderate" is marked as throttled in
the summary and the charts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SMOLLM2 = "HuggingFaceTB/SmolLM2-135M"
GPT2 = "openai-community/gpt2"
QWEN = "Qwen/Qwen2.5-0.5B"
FULL = "cudaintosh-adamw"  # optimize() + cudaintosh.AdamW


@dataclass
class Part:
    name: str  # also the JSON file name, without .json
    kind: str  # ops, speed, search, loss, bench
    args: list[str]
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def command(self, out: Path) -> list[str]:
        module = {"ops": "cudaintosh.opbench", "bench": "cudaintosh.bench"}.get(self.kind, "cudaintosh.memory")
        return [sys.executable, "-m", module, *self.args, "--out", str(out)]


def _short(model: str) -> str:
    return model.split("/")[-1].lower()


def plan(quick: bool = False) -> list[Part]:
    """The parts of the campaign, most important first."""
    if quick:  # a few tiny runs that exercise every kind of part in a minute or two
        return [
            Part("speed-smollm2-135m-float32-b1", "speed",
                 ["speed", "--model", SMOLLM2, "--backends", "sdpa", FULL, "--lengths", "128", "--steps", "2",
                  "--warmup", "1", "--cooldown", "0", "--max-thermal", "2"]),
            Part("search-smollm2-135m-float32", "search",
                 ["search", "--model", SMOLLM2, "--backends", "sdpa", FULL, "--start", "256", "--max-seq", "512",
                  "--cooldown", "0", "--max-thermal", "2"]),
            Part("loss-smollm2-135m-float32", "loss",
                 ["loss", "--model", SMOLLM2, "--backends", "sdpa", FULL, "--seq", "128", "--steps", "3",
                  "--cooldown", "0", "--max-thermal", "2"]),
            Part("bench-lockstep", "bench",
                 ["--lockstep", "--backends", "mps", "cudaintosh", "--steps", "4", "--warmup", "1", "--cooldown",
                  "0"]),
        ]
    parts = [
        # The ops (each against the PyTorch code it replaces, timed alternately). Attention and the loss were
        # measured cool on 2026-12-30 and are kept unless --redo; the layers table was measured "moderate".
        Part("attention-float32", "ops", ["attention", "--dtype", "float32"]),
        Part("attention-bfloat16", "ops", ["attention", "--dtype", "bfloat16"]),
        Part("loss-float32", "ops", ["loss", "--dtype", "float32"]),
        Part("layers-float32", "ops", ["layers", "--dtype", "float32"]),
    ]
    speed = ["--cooldown", "600", "--max-thermal", "1"]
    # End to end: (model, dtype, batch, lengths, backends). GPT-2 has 1024 positions, so it stops there.
    for model, dtype, batch, lengths, backends in [
        (SMOLLM2, "float32", 1, [512, 1024, 2048], ["sdpa", "cudaintosh", FULL]),
        (SMOLLM2, "bfloat16", 1, [512, 1024, 2048], ["sdpa", FULL]),
        (SMOLLM2, "float32", 4, [512, 1024, 2048], ["sdpa", FULL]),
        (GPT2, "float32", 1, [512, 1024], ["sdpa", FULL]),
        (GPT2, "float32", 4, [512, 1024], ["sdpa", FULL]),
        (QWEN, "bfloat16", 1, [512, 1024, 2048], ["sdpa", FULL]),
        (QWEN, "float32", 1, [512, 1024, 2048], ["sdpa", FULL]),
    ]:
        parts.append(Part(f"speed-{_short(model)}-{dtype}-b{batch}", "speed",
                          ["speed", "--model", model, "--dtype", dtype, "--batch", str(batch), "--lengths",
                           *map(str, lengths), "--backends", *backends, *speed]))
    parts.append(Part("loss-smollm2-135m-float32", "loss",
                      ["loss", "--model", SMOLLM2, "--backends", "sdpa", FULL, "--batch", "2", "--seq", "512",
                       "--steps", "40", "--cooldown", "600", "--max-thermal", "2"]))
    # Longest context. Only memory matters here, so the attempts do not wait for a cool Mac (except at trapping).
    search = ["--backends", "sdpa", FULL, "--cooldown", "0", "--max-thermal", "2"]
    for ckpt in (False, True):
        flag, suffix = (["--checkpointing"], "-ckpt") if ckpt else ([], "")
        parts.append(Part(f"search-smollm2-135m-float32{suffix}", "search",
                          ["search", "--model", SMOLLM2, "--beyond-positions", "--max-seq", "32768", *flag, *search],
                          notes="past 8192 tokens SmolLM2 runs beyond its trained positions: a memory limit only"))
        parts.append(Part(f"search-qwen2.5-0.5b-bfloat16{suffix}", "search",
                          ["search", "--model", QWEN, "--dtype", "bfloat16", "--max-seq", "32768", *flag, *search]))
    parts.append(Part("search-gpt2-float32-batch", "search",
                      ["search", "--model", GPT2, "--mode", "batch", "--seq", "1024", "--max-batch", "64", *search],
                      notes="GPT-2 has 1024 positions, so for it the search is over the batch size at 1024 tokens"))
    # The v1 small GPT, PyTorch and cudaintosh in lockstep.
    parts.append(Part("bench-lockstep", "bench", ["--lockstep", "--backends", "mps", "cudaintosh", "--steps", "60",
                                                  "--warmup", "10", "--cooldown", "600"]))
    return parts


# ---------------------------------------------------------------------------------------------------------------------
# Running.


def wait_fair(max_s: float) -> str:
    from cudaintosh.memory import wait_cool
    from cudaintosh.thermal import thermal_name

    wait_cool(max_s, level=1)
    return thermal_name()


def run(parts: list[Part], out_dir: Path, redo: bool, dry_run: bool, wait: float) -> list[tuple[Part, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for i, part in enumerate(parts, 1):
        out = out_dir / f"{part.name}.json"
        cmd = part.command(out)
        if out.exists() and not redo:
            print(f"[{i}/{len(parts)}] {part.name}: done already ({out}), skipped")
            log.append((part, "skipped"))
            continue
        print(f"\n[{i}/{len(parts)}] {part.name}" + (f"  ({part.notes})" if part.notes else ""))
        print("  " + " ".join(cmd[1:]), flush=True)
        if dry_run:
            log.append((part, "planned"))
            continue
        state = wait_fair(wait)
        t0 = time.time()
        tmp = out.with_name(out.name + ".partial")  # renamed at the end: an interrupted part is not "done"
        proc = subprocess.run(part.command(tmp))
        if proc.returncode == 0 and tmp.exists():
            tmp.rename(out)
            log.append((part, f"ok in {time.time() - t0:.0f} s (thermal before: {state})"))
        else:
            log.append((part, f"FAILED (exit code {proc.returncode})"))
            print(f"  {part.name} failed; going on with the next part", flush=True)
    return log


# ---------------------------------------------------------------------------------------------------------------------
# The summary.


def _hot(r: dict) -> bool:
    return max(r.get("thermal") or [0]) > 1


def summary(out_dir: Path) -> list[str]:
    """Short text tables of whatever results exist in out_dir."""
    from cudaintosh.thermal import thermal_name

    lines = []
    speed = sorted(out_dir.glob("speed-*.json"))
    if speed:
        lines += ["", "end to end (full training step; ratio = median over lockstep step pairs)",
                  f"{'model':<20}{'dtype':<10}{'batch':>6}{'seq':>7}{'pytorch tok/s':>15}{'cudaintosh tok/s':>18}"
                  f"{'ratio':>8}  thermal"]
        for f in speed:
            d = json.loads(f.read_text())
            by = {}
            for r in d["results"]:
                by.setdefault(r["seq"], {})[r["backend"]] = r
            for seq, v in sorted(by.items()):
                base = v.get("sdpa", {})
                ours = v.get(FULL) or v.get("cudaintosh") or {}
                if not ours:
                    continue
                b_tps = f"{base['tokens_per_s']:,.0f}" if base.get("ok") else "out of memory"
                o_tps = f"{ours['tokens_per_s']:,.0f}" if ours.get("ok") else "out of memory"
                ratio = f"{ours['speedup']:.2f}x" if ours.get("speedup") else "-"
                hottest = max((t for r in (base, ours) for t in (r.get("thermal") or [])), default=-1)
                lines.append(f"{_short(d['model']):<20}{d['dtype']:<10}{d['batch']:>6}{seq:>7}{b_tps:>15}{o_tps:>18}"
                             f"{ratio:>8}  {thermal_name(hottest)}" + ("  THROTTLED" if hottest > 1 else ""))
    search = sorted(out_dir.glob("search-*.json"))
    if search:
        lines += ["", "longest training step that fits (PyTorch memory cap 0.8 x recommended working set)",
                  f"{'setting':<46}{'pytorch':>10}{'cudaintosh':>12}"]
        for f in search:
            d = json.loads(f.read_text())
            best = {r["backend"]: r for r in d["results"]}
            what = "seq" if d["mode"] == "seq" else f"batch @ {d['seq']}"
            name = f"{_short(d['model'])} {d['dtype']} {what}" + (" ckpt" if d.get("checkpointing") else "")

            def show(r):
                if not r or not r.get("best"):
                    return "none"
                return f"{r['best']:,}" + ("+" if r.get("capped") else "")

            lines.append(f"{name:<46}{show(best.get('sdpa')):>10}{show(best.get(FULL) or best.get('cudaintosh')):>12}")
        lines.append("(+ = fits at the largest value tried)")
    loss = sorted(out_dir.glob("loss-smollm2*.json"))
    for f in loss:
        d = json.loads(f.read_text())
        ok = [r for r in d["results"] if r.get("ok")]
        if len(ok) >= 2:
            diff = max(abs(a - b) for a, b in zip(ok[0]["losses"], ok[1]["losses"]))
            lines += ["", f"loss curves ({_short(d['model'])}, {len(ok[0]['losses'])} steps): largest difference "
                          f"{diff:.2e}, final {ok[0]['losses'][-1]:.4f} vs {ok[1]['losses'][-1]:.4f}"]
    bench = out_dir / "bench-lockstep.json"
    if bench.exists():
        d = json.loads(bench.read_text())
        for r in d["results"][1:]:
            key = next((k for k in r if k.startswith("speedup_vs_")), None)
            if key:
                lines += ["", f"v1 small GPT: {r['backend']} {r[key]:.3f}x vs {key[len('speedup_vs_'):]} "
                              f"({r['ms_median']:.1f} vs {d['results'][0]['ms_median']:.1f} ms per step, thermal "
                              f"{thermal_name(max(r.get('thermal') or [-1]))})"]
    return lines


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, help="where the JSON results go (default docs/data, or "
                   "runs/campaign-quick with --quick)")
    p.add_argument("--quick", action="store_true", help="smoke test: tiny runs, not results")
    p.add_argument("--dry-run", action="store_true", help="print the plan without running anything")
    p.add_argument("--only", nargs="+", metavar="PART", help="run only these parts (names from --dry-run)")
    p.add_argument("--redo", action="store_true", help="run the selected parts even if their results exist")
    p.add_argument("--wait", type=float, default=600,
                   help="before each part, wait up to this many seconds for thermal state <= moderate (default 600)")
    p.add_argument("--no-charts", action="store_true")
    args = p.parse_args(argv)

    out_dir = args.out_dir or (Path("runs") / "campaign-quick" if args.quick else Path("docs") / "data")
    parts = plan(args.quick)
    if args.only:
        unknown = set(args.only) - {x.name for x in parts}
        if unknown:
            raise SystemExit(f"unknown parts: {', '.join(sorted(unknown))} (see --dry-run)")
        parts = [x for x in parts if x.name in args.only]
    log = run(parts, out_dir, args.redo, args.dry_run, args.wait)
    if not args.dry_run and not args.no_charts:
        charts = ["--out-dir", str(out_dir.parent / "campaign-quick-charts")] if args.quick else []
        subprocess.run([sys.executable, "-m", "cudaintosh.plots", "--memory", *map(str, sorted(
            out_dir.glob("search-*.json"))), "--speed", *map(str, sorted(out_dir.glob("speed-*.json"))), *charts])
    print("\n" + "\n".join(f"{part.name:<42} {status}" for part, status in log))
    print("\n".join(summary(out_dir)))


if __name__ == "__main__":
    main()
