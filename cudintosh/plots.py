"""Draw the README charts from benchmark JSON files, as SVG, with the standard library only.

    python -m cudintosh.plots                                  # docs/data/*.json -> docs/images/*.svg
    python -m cudintosh.plots --bench runs/bench-....json --out-dir my-charts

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
    "cudintosh": "cudintosh",
    "mps-sdpa": "PyTorch (mps), SDPA",
    "mlx": "MLX",
    "mlx-compiled": "MLX, mx.compile",
    "mlx-sdpa": "MLX, fast SDPA",
    "cpu": "PyTorch (CPU)",
    "mps-metal-gelu": "PyTorch + Metal GELU only",
    "mps-fused-softmax": "PyTorch + fused softmax only",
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


def _conditions(machine: dict, date: str | None) -> str:
    parts = [f"{machine.get('chip', '?')} {machine.get('ram_gb', '?')} GB", f"macOS {machine.get('macos', '?')}",
             f"PyTorch {machine.get('torch', '?')}"]
    if machine.get("mlx"):
        parts.append(f"MLX {machine['mlx']}")
    parts.append("float32")
    if date:
        parts.append(date)
    return " · ".join(parts)


def bench_chart(data: dict, theme: str) -> str:
    """ms per training step for each backend: horizontal bars, fastest on top, cudintosh highlighted."""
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
        color = c["accent"] if name == "cudintosh" else c["base"] if name == "mps" else c["other"]
        w = plot_w * r["ms_median"] / vmax
        weight = 600 if name == "cudintosh" else 400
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
    width, left, top, plot_h, bottom = 760, 46, 84, 230, 70
    height = top + plot_h + bottom
    speedups = [r["torch_ms"] / r["cudintosh_ms"] for r in rows]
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
        body.append(_text(cx, top + plot_h + 38, f"{r['torch_ms']:.1f} → {r['cudintosh_ms']:.1f} ms", c["muted"],
                          12, "middle"))
    body.append(_text(left, height - 6, "context length T; PyTorch ms → cudintosh ms per call; dashed line = same speed",
                      c["muted"], 12))
    return _svg(width, height, body, title)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=DATA_DIR / "bench.json", help="output of python -m cudintosh.bench")
    p.add_argument("--sweep", type=Path, default=DATA_DIR / "softmax-sweep.json",
                   help="output of python -m cudintosh.opbench sweep")
    p.add_argument("--out-dir", type=Path, default=IMAGES_DIR)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, path, draw in [("bench", args.bench, bench_chart), ("softmax-sweep", args.sweep, sweep_chart)]:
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
