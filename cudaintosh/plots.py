"""Draw the README charts from benchmark JSON files, as SVG, with the standard library only.

    python -m cudaintosh.plots                                  # docs/data/*.json -> docs/images/*.svg
    python -m cudaintosh.plots --bench runs/bench-....json --out-dir my-charts
    python -m cudaintosh.plots --memory runs/v2/search-*.json --speed runs/v2/speed-*.json
    python -m cudaintosh.plots --attention runs/v2/attention-fp32.json

Each chart is written twice, `<name>-light.svg` and `<name>-dark.svg`, with a transparent background, so a README can
pick the right one with <picture> on GitHub's light and dark themes.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

# Relative to the current directory: run it from the root of the repo.
DATA_DIR = Path("docs") / "data"
IMAGES_DIR = Path("docs") / "images"

THEMES = {
    "light": {"text": "#191919", "muted": "#666666", "grid": "#d9d9d9", "accent": "#f47230", "base": "#257de0",
              "other": "#b4b4b4"},
    "dark": {"text": "#efefef", "muted": "#9c9c9c", "grid": "#3a3a3a", "accent": "#e76624", "base": "#338ced",
             "other": "#5e5e5e"},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

LABELS = {
    "mps": "PyTorch (mps)",
    "cudaintosh": "cudaintosh",
    "mps-sdpa": "PyTorch (mps), SDPA",
    "mlx": "MLX",
    "mlx-compiled": "MLX, mx.compile",
    "mlx-sdpa": "MLX, fast SDPA",
    "cpu": "PyTorch (CPU)",
    "mps-metal-gelu": "PyTorch + Metal GELU only",
    "mps-fused-softmax": "PyTorch + fused softmax only",
    "mps-fused-adam": "PyTorch (mps), AdamW(fused=True)",
    "cudaintosh-model": "cudaintosh, PyTorch's AdamW",
}
NOISY_SPREAD = 0.05  # a row whose p10..p90 range is wider than 5% of its median is marked as noisy


def _svg(width: int, height: int, body: list[str], title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT}" role="img" aria-label="{escape(title)}">\n'
            f"<title>{escape(title)}</title>\n" + "\n".join(body) + "\n</svg>\n")


def _text(x, y, s, fill, size=13, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(s)}</text>')


def _bar_h(x, y, w, h, fill) -> str:
    """Horizontal bar anchored on the left, rounded only at its data end."""
    r = min(4, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def _bar_v(x, y, w, h, fill) -> str:
    """Vertical bar anchored at the bottom (y + h), rounded only at its top."""
    r = min(4, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z" fill="{fill}"/>')


def _conditions(machine: dict, date: str | None, dtype: str | None = "float32", mlx: bool = True) -> str:
    parts = [f"{machine.get('chip', '?')} {machine.get('ram_gb', '?')} GB", f"macOS {machine.get('macos', '?')}",
             f"PyTorch {machine.get('torch', '?')}"]
    if mlx and machine.get("mlx"):
        parts.append(f"MLX {machine['mlx']}")
    if machine.get("transformers"):
        parts.append(f"transformers {machine['transformers']}")
    if dtype:
        parts.append(dtype)
    if date:
        parts.append(date)
    return " · ".join(parts)


def bench_chart(data: dict, theme: str) -> str:
    """ms per training step for each backend: horizontal bars, fastest on top, cudaintosh highlighted."""
    c = THEMES[theme]
    rows = sorted((r for r in data["results"] if "error" not in r), key=lambda r: r["ms_median"])
    base = next((r for r in rows if r["backend"] == "mps"), None)
    width, left, right, top, row_h = 760, 190, 175, 78, 34
    height = top + row_h * len(rows) + 54
    plot_w = width - left - right
    vmax = max(r["ms_p90"] for r in rows) * 1.02
    title = "Time per training step, 10.8M-parameter GPT (lower is better)"
    body = [_text(0, 22, title, c["text"], 16, weight=600),
            _text(0, 44, _conditions(data["machine"], data.get("date")), c["muted"], 12.5)]

    for i, r in enumerate(rows):
        y = top + i * row_h
        name = r["backend"]
        color = c["accent"] if name == "cudaintosh" else c["base"] if name == "mps" else c["other"]
        w = plot_w * r["ms_median"] / vmax
        weight = 600 if name == "cudaintosh" else 400
        body.append(_text(left - 12, y + 17, LABELS.get(name, name), c["text"], 13, "end", weight))
        body.append(_bar_h(left, y + 4, w, row_h - 12, color))
        # p10..p90 whisker: how stable the row was
        x10, x90 = left + plot_w * r["ms_p10"] / vmax, left + plot_w * r["ms_p90"] / vmax
        body.append(f'<line x1="{x10:.1f}" x2="{x90:.1f}" y1="{y + 15:.1f}" y2="{y + 15:.1f}" '
                    f'stroke="{c["text"]}" stroke-opacity="0.55" stroke-width="1.5"/>')
        label = f"{r['ms_median']:.0f} ms"
        if base:
            label += f" · {base['ms_median'] / r['ms_median']:.2f}x"
        text = _text(max(left + w, x90) + 8, y + 17, label, c["text"], 13, weight=weight)
        if (r["ms_p90"] - r["ms_p10"]) / r["ms_median"] > NOISY_SPREAD:
            text = text.replace("</text>", f'<tspan fill="{c["muted"]}" font-size="11.5" font-weight="400"> · noisy'
                                           "</tspan></text>")
        body.append(text)

    foot = top + row_h * len(rows) + 14
    body.append(f'<line x1="{left}" x2="{left}" y1="{top - 4}" y2="{foot - 10}" stroke="{c["grid"]}"/>')
    body.append(_text(left, foot + 12, "median ms per step; thin line = p10 to p90; speed relative to PyTorch (mps)",
                      c["muted"], 12))
    return _svg(width, height, body, title)


def sweep_chart(data: dict, theme: str) -> str:
    """Speedup of the fused softmax over PyTorch at each context length: vertical bars with a 1x baseline."""
    c = THEMES[theme]
    rows = data["rows"]
    width, left, top, plot_h, bottom = 760, 46, 84, 230, 56
    height = top + plot_h + bottom
    speedups = [r["torch_ms"] / r["cudaintosh_ms"] for r in rows]
    vmax = max(5.0, max(speedups) * 1.15)
    plot_w = width - left - 10
    slot = plot_w / len(rows)
    bar_w = min(64, slot * 0.5)
    title = "Fused scale + causal mask + softmax vs PyTorch, forward + backward (higher is better)"
    body = [_text(0, 22, title, c["text"], 16, weight=600),
            _text(0, 44, _conditions(data["machine"], data.get("date")) + " · 8192 tokens per batch, 6 heads",
                  c["muted"], 12.5)]

    def y_of(v):
        return top + plot_h * (1 - v / vmax)

    for tick in range(0, int(vmax) + 1):
        y = y_of(tick)
        body.append(f'<line x1="{left}" x2="{width - 10}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c["grid"]}" '
                    f'stroke-width="{1.5 if tick == 1 else 1}"' + (' stroke-dasharray="4 4"' if tick == 1 else "")
                    + "/>")
        body.append(_text(left - 8, y + 4, f"{tick}x", c["muted"], 12, "end"))
    for i, (r, s) in enumerate(zip(rows, speedups)):
        cx = left + slot * (i + 0.5)
        y = y_of(s)
        body.append(_bar_v(cx - bar_w / 2, y, bar_w, top + plot_h - y, c["accent"]))
        body.append(_text(cx, y - 8, f"{s:.1f}x", c["text"], 14, "middle", 600))
        body.append(_text(cx, top + plot_h + 20, f"T = {r['context']}", c["text"], 13, "middle"))
    note = "context length T; PyTorch time / cudaintosh time, the two timed alternately; dashed line = same speed"
    body.append(_text(left, height - 6, note, c["muted"], 12))
    return _svg(width, height, body, title)


def attention_chart(data: dict, theme: str) -> str:
    """Speedup of the blocked attention over SDPA (forward + backward) per context length, one bar per head dim."""
    c = THEMES[theme]
    rows = data["rows"]
    dims = sorted({r["head_dim"] for r in rows})
    lengths = sorted({r["context"] for r in rows})
    by = {(r["head_dim"], r["context"]): r["sdpa_ms"] / r["cudaintosh_ms"] for r in rows}
    width, left, top, plot_h, bottom = 760, 46, 84, 220, 60
    height = top + plot_h + bottom
    vmax = max(2.5, max(by.values()) * 1.2)
    plot_w = width - left - 10
    slot = plot_w / len(lengths)
    bar_w = min(48, slot * 0.3)
    colors = [c["accent"], c["other"]]
    title = "Causal attention, cudaintosh vs PyTorch SDPA, forward + backward (higher is better)"
    body = [_text(0, 22, title, c["text"], 16, weight=600),
            _text(0, 44, _conditions(data["machine"], data.get("date"), dtype=data.get("dtype"), mlx=False),
                  c["muted"], 12.5)]

    def y_of(v):
        return top + plot_h * (1 - v / vmax)

    for k in range(0, int(vmax * 2) + 1):
        tick = k / 2
        y = y_of(tick)
        body.append(f'<line x1="{left}" x2="{width - 10}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c["grid"]}" '
                    f'stroke-width="{1.5 if tick == 1 else 1}"' + (' stroke-dasharray="4 4"' if tick == 1 else "")
                    + "/>")
        body.append(_text(left - 8, y + 4, f"{tick:g}x", c["muted"], 12, "end"))
    for i, n in enumerate(lengths):
        cx = left + slot * (i + 0.5)
        for j, d in enumerate(dims):
            if (d, n) not in by:
                continue
            v = by[(d, n)]
            x = cx - len(dims) * (bar_w + 4) / 2 + j * (bar_w + 4)
            y = y_of(v)
            body.append(_bar_v(x, y, bar_w, top + plot_h - y, colors[j % 2]))
            body.append(_text(x + bar_w / 2, y - 6, f"{v:.2f}x", c["text"], 12, "middle", 600 if j == 0 else 400))
        body.append(_text(cx, top + plot_h + 20, f"T = {n:,}", c["text"], 13, "middle"))
    legend_y = height - 8
    x = left
    for j, d in enumerate(dims):
        r = next(r for r in rows if r["head_dim"] == d)
        label = f"head dim {d} ({r['heads']} heads, {r['kv_heads']} k/v heads)"
        body.append(f'<rect x="{x}" y="{legend_y - 10}" width="10" height="10" fill="{colors[j % 2]}"/>')
        body.append(_text(x + 15, legend_y, label, c["text"], 12))
        x += 30 + 7 * len(label)
    body.append(_text(x, legend_y, "batch 1; SDPA time / cudaintosh time; dashed = same speed", c["muted"], 12))
    return _svg(width, height, body, title)


def _short(model: str) -> str:
    return model.split("/")[-1].replace("openai-community/", "")


def memory_chart(files: list[dict], theme: str) -> str:
    """Longest trainable sequence (or largest batch) per setting: PyTorch SDPA against cudaintosh, side by side."""
    c = THEMES[theme]
    rows = []
    for d in files:
        best = {r["backend"]: r for r in d["results"]}
        best.setdefault("cudaintosh", best.get("cudaintosh-adamw"))  # optimize() + cudaintosh.AdamW
        if "sdpa" not in best or not best["cudaintosh"]:
            continue
        what = "sequence length, batch 1" if d["mode"] == "seq" else f"batch size at {d['seq']} tokens"
        setting = f"{_short(d['model'])}, {d['dtype']}" + (", checkpointing" if d.get("checkpointing") else "")
        rows.append((setting, what, d.get("cap"), best["sdpa"], best["cudaintosh"]))
    width, left, right, top, group_h, bar_h = 760, 250, 150, 78, 64, 20
    height = top + group_h * len(rows) + 48
    plot_w = width - left - right
    title = "Longest training step that fits in memory (higher is better)"
    machine = files[0]["machine"] if files else {}
    dates = sorted({d["date"] for d in files})
    body = [_text(0, 22, title, c["text"], 16, weight=600),
            _text(0, 44, _conditions(machine, dates[-1] if dates else None, dtype=None, mlx=False)
                  + f" · PyTorch memory cap {files[0].get('memory_fraction', '?')} x recommended" if files else "",
                  c["muted"], 12.5)]
    for i, (setting, what, cap, sdpa, ours) in enumerate(rows):
        y = top + i * group_h
        vmax = max(v["best"] or 0 for v in (sdpa, ours)) * 1.05 or 1
        body.append(_text(left - 12, y + 17, setting, c["text"], 13, "end", 600))
        body.append(_text(left - 12, y + 34, what, c["muted"], 12, "end"))
        for j, (name, r, color) in enumerate([("PyTorch SDPA", sdpa, c["base"]), ("cudaintosh", ours, c["accent"])]):
            by = y + j * (bar_h + 4)
            value = r["best"] or 0
            w = max(2, plot_w * value / vmax)
            body.append(_bar_h(left, by, w, bar_h, color))
            label = f"{name}: {value:,}" if value else f"{name}: does not fit"
            if r.get("capped"):
                label += " (the limit tried)"
            body.append(_text(left + w + 8, by + 14.5, label, c["text"], 12.5, weight=600 if name == "cudaintosh"
                              else 400))
    foot = top + group_h * len(rows)
    body.append(_text(0, foot + 18, "full step: forward, backward and AdamW, random tokens; each attempt in a fresh "
                      "process; searched by doubling, then bisecting", c["muted"], 12))
    return _svg(width, height, body, title)


OURS = ("cudaintosh-adamw", "cudaintosh")  # the full cudaintosh path first: optimize() + cudaintosh.AdamW


def _throttled(*results) -> bool:
    return any(max(r.get("thermal") or [0]) > 0 for r in results if r)


def e2e_rows(files: list[dict]) -> list[dict]:
    """One row per (model, dtype, batch, length) measured with PyTorch and with cudaintosh, from memory speed files."""
    rows = []
    for d in files:
        by_len: dict[int, dict] = {}
        for r in d["results"]:
            by_len.setdefault(r["seq"], {})[r["backend"]] = r
        for n in sorted(by_len):
            v = by_len[n]
            ours = next((v[k] for k in OURS if k in v), None)
            base = v.get("sdpa")
            if not ours or not base or not ours.get("ok"):
                continue
            rows.append({"model": _short(d["model"]), "dtype": d["dtype"], "batch": d["batch"], "seq": n, "base": base,
                         "ours": ours, "speedup": (ours.get("speedup") or ours["tokens_per_s"] / base["tokens_per_s"])
                         if base.get("ok") else None, "throttled": _throttled(base, ours)})
    return rows


def e2e_chart(files: list[dict], theme: str) -> str:
    """Full training step, cudaintosh against plain PyTorch: one horizontal bar (tokens/s ratio) per setting."""
    c = THEMES[theme]
    rows = e2e_rows(files)
    width, left, right, top, row_h = 760, 300, 190, 78, 26
    height = top + row_h * len(rows) + 64
    plot_w = width - left - right
    vmax = max([r["speedup"] or 1 for r in rows] + [1.5]) * 1.08
    title = "Full training step, cudaintosh vs PyTorch (higher is better)"
    machine = files[0]["machine"] if files else {}
    dates = sorted({f["date"] for f in files})
    body = [_text(0, 22, title, c["text"], 16, weight=600),
            _text(0, 44, _conditions(machine, dates[-1] if dates else None, dtype=None, mlx=False), c["muted"], 12.5)]
    x1 = left + plot_w / vmax
    body.append(f'<line x1="{x1:.1f}" x2="{x1:.1f}" y1="{top - 6}" y2="{top + row_h * len(rows)}" '
                f'stroke="{c["grid"]}" stroke-width="1.5" stroke-dasharray="4 4"/>')
    body.append(_text(x1, top - 10, "1x", c["muted"], 11.5, "middle"))
    previous = None
    for i, r in enumerate(rows):
        y = top + i * row_h
        group = (r["model"], r["dtype"], r["batch"])
        label = (f"{r['model']} · {r['dtype']} · batch {r['batch']} · " if group != previous else "") + f"{r['seq']:,}"
        previous = group
        body.append(_text(left - 10, y + 15, label, c["text"], 12.5, "end", 600 if label[0] != str(r["seq"])[0] else 400))
        if r["speedup"] is None:
            body.append(_text(left + 4, y + 15, "PyTorch: out of memory · cudaintosh: "
                              f"{r['ours']['tokens_per_s']:,.0f} tok/s", c["accent"], 12.5, weight=600))
            continue
        w = plot_w * r["speedup"] / vmax
        body.append(_bar_h(left, y + 4, w, row_h - 9, c["accent"] if not r["throttled"] else c["other"]))
        text = _text(left + w + 8, y + 15, f"{r['speedup']:.2f}x", c["text"], 12.5, weight=600)
        extra = f" {r['base']['tokens_per_s']:,.0f} → {r['ours']['tokens_per_s']:,.0f} tok/s"
        if r["throttled"]:
            extra += " · throttled"
        body.append(text.replace("</text>", f'<tspan fill="{c["muted"]}" font-size="11.5" font-weight="400">{escape(extra)}'
                                            "</tspan></text>"))
    foot = top + row_h * len(rows) + 18
    body.append(_text(0, foot, "full step (forward, backward, AdamW), random tokens; ratio = median over step pairs, "
                      "the two run in lockstep; PyTorch = SDPA + torch.optim.AdamW;", c["muted"], 12))
    body.append(_text(0, foot + 16, "cudaintosh = optimize() + cudaintosh.AdamW; grey bar = the Mac was throttled "
                      "during the run; row label ending = tokens per sequence", c["muted"], 12))
    return _svg(width, height, body, title)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=DATA_DIR / "bench.json", help="output of python -m cudaintosh.bench")
    p.add_argument("--sweep", type=Path, default=DATA_DIR / "softmax-sweep.json",
                   help="output of python -m cudaintosh.opbench sweep")
    p.add_argument("--memory", type=Path, nargs="*", help="outputs of python -m cudaintosh.memory search "
                   "(default: docs/data/memory-search-*.json)")
    p.add_argument("--speed", type=Path, nargs="*", help="outputs of python -m cudaintosh.memory speed "
                   "(default: docs/data/memory-speed-*.json)")
    p.add_argument("--attention", type=Path, nargs="*", help="outputs of python -m cudaintosh.opbench attention "
                   "(default: docs/data/attention-*.json)")
    p.add_argument("--out-dir", type=Path, default=IMAGES_DIR)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    memory = args.memory if args.memory is not None else sorted(DATA_DIR.glob("memory-search-*.json"))
    if memory:
        files = [json.loads(f.read_text()) for f in memory]
        for theme in THEMES:
            out = args.out_dir / f"memory-{theme}.svg"
            out.write_text(memory_chart(files, theme))
            print(f"wrote {out}")
    speed = args.speed if args.speed is not None else sorted(DATA_DIR.glob("memory-speed-*.json"))
    if speed:
        files = [json.loads(f.read_text()) for f in speed]
        if e2e_rows(files):
            for theme in THEMES:
                out = args.out_dir / f"e2e-{theme}.svg"
                out.write_text(e2e_chart(files, theme))
                print(f"wrote {out}")
    attention = args.attention if args.attention is not None else sorted(DATA_DIR.glob("attention-*.json"))
    for f in attention:
        data = json.loads(f.read_text())
        for theme in THEMES:
            out = args.out_dir / f"{f.stem}-{theme}.svg"
            out.write_text(attention_chart(data, theme))
            print(f"wrote {out}")
    for name, path, draw in [("bench", args.bench, bench_chart), ("softmax-sweep", args.sweep, sweep_chart),
                             ("bench-lockstep", args.bench.with_name("bench-lockstep.json"), bench_chart)]:
        if not path.exists():
            print(f"skipped {name}: {path} not found")
            continue
        data = json.loads(path.read_text())
        for theme in THEMES:
            out = args.out_dir / f"{name}-{theme}.svg"
            out.write_text(draw(data, theme))
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
