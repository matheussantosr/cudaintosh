<p align="right"><b>English</b> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.de.md">Deutsch</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/lockup-dark.svg">
    <img src="docs/logo/lockup.svg" alt="cudaintosh" width="460">
  </picture>
</p>

**CUDA never came to the Macintosh. So we wrote some kernels ourselves.**

cudaintosh makes training PyTorch models faster on Apple Silicon Macs, with hand-written Metal kernels and one line of
code. No C++ build, no Xcode, no leaving PyTorch.

[![tests](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml/badge.svg)](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench-dark.svg">
  <img alt="Milliseconds per training step for each backend on an M2 MacBook Air. cudaintosh is the fastest." src="docs/images/bench-light.svg">
</picture>

```python
import cudaintosh

model = cudaintosh.optimize(model.to("mps"))  # that's it; train as usual
```

> **Status: early and honest.** One kernel makes a real training step faster today: 1.10x on a 10.8M-parameter GPT on
> an M2 MacBook Air (measurement and caveats [below](#results)). That's a start, not a revolution. The goal is to keep
> adding fused kernels until training on a Mac stops feeling like a compromise, and to measure every claim.

## Install

You need a Mac with Apple Silicon (M1 or newer), Python 3.10+ and PyTorch 2.6+ (developed on macOS 26 with PyTorch 2.16).

```sh
pip install git+https://github.com/matheussantosr/cudaintosh
```

From source, with MLX for the comparison benchmarks and pytest for the tests:

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,dev]"
```

## Quickstart

```python
import torch
import cudaintosh

model = MyGPT().to("mps")
model = cudaintosh.optimize(model)          # same object, changed in place

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for x, y in batches:
    loss = model(x, y)                     # first call: cudaintosh looks at the model and prints what it replaced
    opt.zero_grad()
    loss.backward()
    opt.step()
```

On the first forward pass it prints something like:

```
cudaintosh: active
  replaced 6 x scale + causal mask + softmax -> fused Metal kernel
  replaced 6 x GELU -> Metal GELU
```

If it finds nothing it can speed up, it removes itself, leaves your model exactly as it was, and warns you.
`cudaintosh.report(model)` tells you what was found at any time, including what it skipped and why.

### What `optimize` can find

| pattern in your model | replaced with | effect measured here |
|---|---|---|
| `att = (q @ k.transpose(-2, -1)) * scale`<br>`att = att.masked_fill(mask, float("-inf"))`<br>`att = F.softmax(att, dim=-1)`<br>(nanoGPT, "Let's build GPT" and most small GPTs) | one fused Metal kernel for scale + causal mask + softmax, forward and backward | 3.2x to 4.1x on the op, 1.10x on the training step |
| `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, no mask, no dropout | the same fused kernel between two matmuls | about 1.4x faster than PyTorch's mps SDPA, forward + backward, at every context length from 128 to 2048, but uses more memory than SDPA (see [results](#results)) |
| `nn.GELU()` and `F.gelu(x)` (exact form) | Metal GELU | same speed as PyTorch (it's already at memory bandwidth) |

Everything else runs as plain PyTorch. In particular, cudaintosh does **not** (yet) touch: attention masks that come
from your inputs (padding masks), `masked_fill` with `torch.finfo(dtype).min` instead of `-inf`, SDPA with
`attn_mask` or dropout, LayerNorm, matmuls, optimizers, or anything on a device other than `mps`. Every rewrite checks
its inputs again when it runs (device, dtype, shapes, and that the mask really is causal) and falls back to the original
PyTorch code if anything doesn't fit, so a false match costs speed, not correctness.

How it works: `optimize` wraps your model's `forward` in `torch.compile` with a small custom backend (not Inductor).
TorchDynamo captures the forward as a graph; cudaintosh pattern-matches it, swaps in its ops and runs the graph as
ordinary eager PyTorch. Your parameters, buffers and `state_dict` are untouched. Two things to know: tracing makes
the first step slower (by under a second on the benchmark model), and a `copy.deepcopy` of an optimized model
shares the wrapped forward, so optimize the copy separately.

### The ops

If `optimize` can't follow your model, call the kernels directly. They run the Metal kernel on `mps` tensors
(float32, float16, bfloat16) and fall back to plain PyTorch anywhere else, with autograd in both cases:

```python
import cudaintosh.ops as cops

y = cops.causal_attention(q, k, v)                     # (batch, heads, T, head_dim), like SDPA with is_causal=True
p = cops.causal_softmax(scores, scale=head_dim ** -0.5)  # softmax(scores * scale) with a causal mask
h = cops.gelu(x)
```

## Live dashboard

```sh
python -m cudaintosh.dashboard                        # PyTorch (mps) vs cudaintosh, live in your browser
python -m cudaintosh.dashboard --lanes mps cudaintosh mlx --steps 500
```

It trains the same model on the same batches in each lane, one step each in turn, and plots time per step, tokens per
second, loss and memory as they happen. Only the standard library and one HTML file.

## Results

All numbers below were measured on one machine: **MacBook Air M2 (8-core GPU, 16 GB, fanless), macOS 26.3, Python
3.12.13, PyTorch 2.16.0, MLX 0.33.0, float32, on 2026-12-29.**

The model is a character-level GPT in the spirit of Karpathy's "Let's build GPT": 6 layers, 6 heads, embedding 384,
context 256, batch 32, GELU, no dropout, 10.8M parameters, trained on Tiny Shakespeare with AdamW (lr 3e-4). The same
model is written in PyTorch and in MLX with the same initialization scheme, optimizer settings and batches. Every step
ends with a full GPU synchronization; the first 10 of 50 steps are not timed (CPU: 20 steps); the number is the median.
Each backend runs in its own process after a pause for the Mac to cool down, and the macOS thermal state is recorded
at every step.

| backend | ms / step (median) | p10 to p90 | tokens / s | vs PyTorch mps |
|---|---:|---:|---:|---:|
| **cudaintosh** (PyTorch `mps` + Metal kernels) | **354.6** | 354.3 to 354.9 | **23,100** | **1.10x** |
| PyTorch `mps`, `scaled_dot_product_attention` | 381.8 | 377.5 to 398.2 | 21,458 | 1.02x |
| PyTorch `mps` | 389.8 | 389.7 to 390.1 | 21,016 | 1.00x |
| MLX, `mx.compile` | 404.2 | 403.6 to 405.8 | 20,265 | 0.96x |
| MLX | 519.6 | 518.9 to 520.7 | 15,766 | 0.75x |
| MLX, `mx.fast.scaled_dot_product_attention` | 677.1 | 570.9 to 928.4 | 12,099 | 0.58x |
| PyTorch CPU | 1664.6 | 1507.7 to 1753.0 | 4,921 | 0.23x |

Command: `python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa mlx-sdpa cpu --cooldown 60`
(raw data in [`docs/data/bench.json`](docs/data/bench.json)). In that run the cudaintosh backend switched the kernels on
through flags in the benchmark model; it now goes through `cudaintosh.optimize`, which uses the same kernels. A shorter
re-run through `optimize` the same evening gave 379.3 ms against 417.5 ms for plain PyTorch, again 1.10x (20 steps,
thermal state "fair", which is why both are slower than in the table).

Caveats, honestly:

- **One model, one chip.** A bigger model spends more of its time in matmuls, which cudaintosh does not touch, so it will
  probably gain less than 1.10x (not measured yet). Other chips may differ in either direction. [Send your numbers.](#run-the-benchmark-on-your-mac-and-send-your-numbers)
- **MLX was slower than PyTorch here**, which goes against what many people expect. I have not profiled the MLX side
  yet, so treat those rows as "what this benchmark measured", not as a verdict on MLX.
- **Some rows are noisy.** PyTorch and cudaintosh ran with the thermal state "nominal" and a p10 to p90 spread under 1%;
  from the MLX rows on the Mac reported "fair". The two SDPA rows and the CPU row had wide spreads; an earlier run gave
  377.5 ms for PyTorch SDPA, 483.4 ms for MLX fast SDPA and 1162.1 ms for the CPU. Later that evening, with other apps
  busy, steps on every backend became up to 10x slower in the middle of a run, so those runs were thrown away. On a
  fanless Mac, run the bench more than once and distrust wide spreads.
- **Same loss.** Over 50 steps the cudaintosh and PyTorch loss curves differ by at most 8e-6. Memory is the same as
  plain PyTorch (1,635 vs 1,636 MB); PyTorch's SDPA used less (1,421 MB).

### The fused softmax across context lengths

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/softmax-sweep-dark.svg">
  <img alt="Speedup of the fused scale, causal mask and softmax kernel over PyTorch at context lengths 128 to 2048: between 3.2x and 4.1x." src="docs/images/softmax-sweep-light.svg">
</picture>

`python -m cudaintosh.opbench sweep`, forward + backward, float32, 8192 tokens per batch, 6 heads; PyTorch and
cudaintosh were timed in alternating rounds so a busy or warm machine slows both alike. This run had the thermal state
"fair" and background load, so the absolute times are higher than on an idle Mac (on an idle Mac, at T = 256:
8.21 ms for PyTorch against 2.25 ms, 3.6x); the ratios are what the chart shows. In the same run, whole causal
attention (head size 64) through `cudaintosh.ops.causal_attention` against PyTorch's `scaled_dot_product_attention`:
5.4 vs 7.7 ms at T = 128, 9.2 vs 13.1 at 256, 16.5 vs 23.7 at 512, 39.9 vs 55.5 at 1024 and 249 vs 363 at 2048
(raw data in [`docs/data/softmax-sweep.json`](docs/data/softmax-sweep.json)).

The GELU kernel runs at the same speed as PyTorch's (about 90 GB/s, close to the M2's memory bandwidth, 1.00x forward
and backward). An elementwise op on its own can't beat a good kernel; it will help once fused into the matmul before
it. It's in the repo as the simplest complete example of a kernel.

## How it works

PyTorch's `mps` backend runs most operations as separate GPU kernels, and each one reads its inputs from memory and
writes its output back. For big matrix multiplications that's fine: they are compute-bound, and on this M2 they already
run at roughly 80% of the GPU's estimated float32 peak. But a third of a small GPT's step is the opposite kind of work: cheap
elementwise ops that each make a full pass over large tensors. Attention is the worst case, since scaling, masking
and softmaxing the (batch, heads, T, T) score matrix takes three passes forward and three backward, 50 MB each on
the benchmark model.

cudaintosh replaces groups of those passes with one Metal kernel. The fused softmax gives each row of the score matrix
to one SIMD group (32 GPU threads), reads only the visible half of the causal triangle, computes the max and the sum
in a single pass with the "online softmax" trick, and writes the probabilities once; the backward is a single pass too.
The kernels are plain Metal source strings compiled at runtime with `torch.mps.compile_shader`, which ships with
PyTorch, so installing cudaintosh is just `pip install`. Read [`cudaintosh/kernels/softmax.py`](cudaintosh/kernels/softmax.py):
the thread layout and the online softmax are explained in the comments.

## Roadmap

- [x] Benchmark harness: PyTorch `mps` vs MLX vs CPU, with synchronization, warm-up and thermal tracking
- [x] First kernels: GELU, fused scale + causal mask + softmax (forward and backward)
- [x] `cudaintosh.optimize(model)`
- [ ] Fused attention that never writes the T x T matrix (flash-attention style): less memory and the next big speedup
- [ ] float16 / bfloat16 training with `torch.autocast`, measured against MLX in bf16
- [ ] Fused LayerNorm, and GELU fused into the matmul before it
- [ ] Profile the MLX side to understand why it was slower here
- [ ] Compare with `torch.compile` (Inductor) on `mps`
- [ ] Results on more chips: M1, M3, M4, Pro, Max, Ultra (that's where you come in)

## Run the benchmark on your Mac and send your numbers

The numbers above come from one chip. If you have a different Mac, two commands get yours:

```sh
pip install -e ".[mlx]"     # in a clone of this repo
python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60
```

Then open a [benchmark result issue](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml)
and paste the output. It takes 15 to 20 minutes, most of it waiting for the Mac to cool down between backends. Results
from M1, M3 and M4 chips, and from Macs with fans, are especially welcome.

Other tools in the repo:

```sh
python -m cudaintosh.profile          # where the GPU time of one mps training step goes, per op
python -m cudaintosh.opbench softmax  # one kernel against the PyTorch ops it replaces
python -m cudaintosh.opbench sweep    # the fused softmax at context lengths 128 to 2048
python -m cudaintosh.plots            # redraw the charts in docs/images from docs/data
python -m pytest tests               # every kernel against PyTorch, forward and backward
```

## Contributing

Bug reports, benchmark numbers, models that `optimize` should understand, and new kernels are all welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and a step-by-step guide to adding a kernel.

## License

[MIT](LICENSE). Mac only, on purpose: there are no plans for Windows or Linux (they have CUDA).
