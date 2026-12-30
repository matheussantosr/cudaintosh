"""Training loops for each backend, written as generators that yield one record per step.

Every step ends with a full synchronization (torch.mps.synchronize() / loss.item() for PyTorch, mx.eval for MLX), so
the wall time of a step is the time the hardware really took to do it.
"""

from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from cudaintosh.config import GPTConfig
from cudaintosh.data import Batches, CharDataset


def train_torch(
    cfg: GPTConfig,
    ds: CharDataset,
    steps: int,
    device: str = "mps",
    sdpa: bool = False,
    cudaintosh: dict | None = None,
    seed: int = 0,
    optimizer: str = "torch",
) -> Iterator[dict]:
    """Train the PyTorch GPT. `cudaintosh` is None for plain PyTorch, or the keyword arguments for cudaintosh.optimize.

    optimizer: "torch" (torch.optim.AdamW, its default foreach implementation), "torch-fused" (AdamW(fused=True)) or
    "cudaintosh" (cudaintosh.AdamW, the Metal kernel).
    """
    import torch

    from cudaintosh.models.torch_gpt import GPT

    torch.manual_seed(seed)
    model = GPT(cfg, sdpa=sdpa).to(device)
    if cudaintosh is not None:
        from cudaintosh import optimize

        optimize(model, verbose=False, **cudaintosh)
    if optimizer == "cudaintosh":
        from cudaintosh import AdamW

        opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                **({"fused": True} if optimizer == "torch-fused" else {}))
    batches = Batches(ds.train, cfg.batch_size, cfg.block_size, seed=seed)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    def mem() -> int:
        if device == "mps":
            return torch.mps.current_allocated_memory()
        return 0

    yield {"event": "start", "params": model.num_params()}
    for step in range(steps):
        xb, yb = batches.next()
        sync()
        t0 = time.perf_counter()
        x = torch.from_numpy(xb).long().to(device)
        y = torch.from_numpy(yb).long().to(device)
        _, loss = model(x, y)
        m_forward = mem()  # activations saved for backward are alive here
        opt.zero_grad(set_to_none=True)
        loss.backward()
        m_backward = mem()  # gradients are alive here
        opt.step()
        sync()
        loss_val = loss.item()
        dt = time.perf_counter() - t0
        peak = max(m_forward, m_backward, mem())
        yield {"event": "step", "step": step, "loss": loss_val, "ms": dt * 1000.0, "mem": peak}


def train_mlx(cfg: GPTConfig, ds: CharDataset, steps: int, sdpa: bool = False, compile: bool = False, seed: int = 0):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from cudaintosh.models.mlx_gpt import GPT

    mx.random.seed(seed)
    model = GPT(cfg, sdpa=sdpa)
    mx.eval(model.parameters())
    # bias_correction=True matches torch.optim.AdamW
    opt = optim.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay, bias_correction=True)
    loss_and_grad = nn.value_and_grad(model, model.loss)

    def step_fn(x, y):
        loss, grads = loss_and_grad(x, y)
        opt.update(model, grads)
        return loss

    if compile:
        state = [model.state, opt.state]
        step_fn = mx.compile(step_fn, inputs=state, outputs=state)

    batches = Batches(ds.train, cfg.batch_size, cfg.block_size, seed=seed)
    mx.reset_peak_memory()
    yield {"event": "start", "params": model.num_params()}
    for step in range(steps):
        xb, yb = batches.next()
        t0 = time.perf_counter()
        x = mx.array(xb)
        y = mx.array(yb)
        loss = step_fn(x, y)
        mx.eval(loss, model.parameters(), opt.state)
        loss_val = loss.item()
        dt = time.perf_counter() - t0
        yield {"event": "step", "step": step, "loss": loss_val, "ms": dt * 1000.0, "mem": mx.get_active_memory()}


def summarize(records: list[dict], warmup: int, tokens_per_step: int) -> dict:
    steps = [r for r in records if r["event"] == "step"]
    timed = np.array([r["ms"] for r in steps[warmup:]])
    return {
        "steps": len(steps),
        "timed_steps": len(timed),
        "ms_median": float(np.median(timed)),
        "ms_mean": float(timed.mean()),
        "ms_p10": float(np.percentile(timed, 10)),
        "ms_p90": float(np.percentile(timed, 90)),
        "tokens_per_s": float(tokens_per_step / (np.median(timed) / 1000.0)),
        "loss_first": steps[0]["loss"],
        "loss_last": steps[-1]["loss"],
        "loss_last10_mean": float(np.mean([r["loss"] for r in steps[-10:]])),
    }
