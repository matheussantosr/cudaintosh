"""Live training dashboard: plain PyTorch and cudintosh (and optionally MLX) training side by side.

    python -m cudintosh.dashboard                     # opens http://127.0.0.1:8765
    python -m cudintosh.dashboard --lanes mps cudintosh mlx --steps 500

The lanes train the same model on the same batches in one process, one step each in turn, so they share the GPU
fairly and see the same thermal conditions. Each step ends with a full sync, so the times shown are real.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cudintosh.config import PRESETS, preset
from cudintosh.thermal import thermal_state

HERE = Path(__file__).resolve().parent

LANES = {
    "mps": "PyTorch (mps)",
    "cudintosh": "cudintosh",
    "mlx": "MLX",
    "mlx-compiled": "MLX (compiled)",
    "cpu": "PyTorch (CPU)",
}


class Hub:
    """Keeps every record and wakes up the streaming clients when a new one arrives."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.records: list[dict] = []
        self.done = False
        self.cond = threading.Condition()

    def push(self, record: dict) -> None:
        with self.cond:
            self.records.append(record)
            self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.done = True
            self.cond.notify_all()


def make_gen(lane: str, cfg, ds, steps: int):
    from cudintosh import train

    if lane == "mps":
        return train.train_torch(cfg, ds, steps, device="mps")
    if lane == "cpu":
        return train.train_torch(cfg, ds, steps, device="cpu")
    if lane == "cudintosh":
        from cudintosh.kernels import MetalGELU

        return train.train_torch(cfg, ds, steps, device="mps", act_factory=MetalGELU, fused_softmax=True)
    if lane in ("mlx", "mlx-compiled"):
        return train.train_mlx(cfg, ds, steps, compile=lane == "mlx-compiled")
    raise ValueError(lane)


def trainer(hub: Hub, lanes: list[str], cfg, ds, steps: int) -> None:
    tokens = cfg.batch_size * cfg.block_size
    gens = {lane: make_gen(lane, cfg, ds, steps) for lane in lanes}
    for lane, gen in gens.items():
        start = next(gen)
        hub.meta["params"] = start["params"]
    active = list(lanes)
    while active:
        for lane in list(active):
            try:
                r = next(gens[lane])
            except StopIteration:
                active.remove(lane)
                continue
            hub.push({
                "lane": lane,
                "step": r["step"],
                "loss": r["loss"],
                "ms": r["ms"],
                "tok_s": tokens / (r["ms"] / 1000),
                "mem": r["mem"],
                "thermal": thermal_state(),
                "t": time.time(),
            })
    hub.finish()


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (HERE / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/meta":
                body = json.dumps(hub.meta).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                self.stream()
            else:
                self.send_error(404)

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            sent = 0
            try:
                while True:
                    with hub.cond:
                        if sent == len(hub.records) and not hub.done:
                            hub.cond.wait(timeout=15)
                        batch = hub.records[sent:]
                        done = hub.done and sent + len(batch) == len(hub.records)
                    if batch:
                        self.wfile.write(f"event: steps\ndata: {json.dumps(batch)}\n\n".encode())
                        sent += len(batch)
                    elif not done:
                        self.wfile.write(b": keep-alive\n\n")
                    if done:
                        self.wfile.write(b"event: done\ndata: {}\n\n")
                        self.wfile.flush()
                        return
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lanes", nargs="+", default=["mps", "cudintosh"], choices=list(LANES))
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = p.parse_args(argv)

    from cudintosh import data
    from cudintosh.bench import versions

    ds = data.load()
    cfg = preset(args.preset, vocab_size=ds.vocab_size)
    meta = {
        "machine": versions(),
        "preset": args.preset,
        "config": cfg.as_dict(),
        "steps": args.steps,
        "lanes": [{"id": lane, "name": LANES[lane]} for lane in args.lanes],
    }
    hub = Hub(meta)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(hub))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}"
    print(f"cudintosh dashboard at {url}  (ctrl-c to stop)")
    threading.Thread(target=trainer, args=(hub, args.lanes, cfg, ds, args.steps), daemon=True).start()
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
