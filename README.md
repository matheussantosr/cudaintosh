# cudintosh

Faster training of small PyTorch models on Apple Silicon Macs.

The name is a joke: CUDA, the thing every training stack is built on, does not exist on the Macintosh. cudintosh is the
part that should have been there.

## Why

A Mac with Apple Silicon has a capable GPU and memory shared between CPU and GPU. Training on it is still slow. PyTorch's
`mps` backend runs many operations as separate GPU calls, each one a full pass over memory. Apple's MLX is the other
option, but it means leaving PyTorch.

cudintosh keeps PyTorch and makes small-model training on a Mac faster with Metal kernels written for this hardware,
measured against plain PyTorch on `mps` and against MLX. It is open source, Mac only (Apple Silicon), and meant to be
easy to try: one install, one command to see the numbers on your own machine.

**Status:** early. Two Metal kernels exist and one of them makes a real training step faster. There is no one-line
`cudintosh.optimize(model)` yet; the kernels are used by the benchmark model in this repo.

## Try it

Needs an Apple Silicon Mac and Python 3.10+.

```sh
git clone <this repo> && cd cudintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,dev]"

python -m cudintosh.dashboard   # live view in the browser: PyTorch (mps) vs cudintosh, side by side
python -m cudintosh.bench       # the table below, on your machine
```

Tiny Shakespeare (1 MB) is downloaded into `data/` on the first run.

Other commands:

```sh
python -m cudintosh.bench --backends mps cudintosh mlx mlx-compiled mps-sdpa mlx-sdpa cpu
python -m cudintosh.dashboard --lanes mps cudintosh mlx --steps 500
python -m cudintosh.profile          # where the time goes in one mps training step
python -m cudintosh.opbench softmax  # one kernel against the PyTorch ops it replaces
python -m pytest tests               # kernels against PyTorch, forward and backward
```

## What is measured

A small character-level GPT in the spirit of Karpathy's "Let's build GPT": 6 layers, 6 heads, embedding 384, context
256, batch 32, GELU, no dropout, about 10.8M parameters, trained on Tiny Shakespeare with AdamW (lr 3e-4). The same
model is written in PyTorch (`cudintosh/models/torch_gpt.py`) and MLX (`cudintosh/models/mlx_gpt.py`) with the same
initialization scheme, the same optimizer settings and the same batches.

- Every step ends with a full synchronization (`torch.mps.synchronize()` and `loss.item()`, or `mx.eval`), so the time
  is what the hardware took.
- 50 steps per GPU backend (20 on CPU); the first 10 are warm-up and are not timed. The number reported is the median.
- Each backend runs in its own process, after a pause for the machine to cool down. The macOS thermal state is recorded
  per step: on a fanless MacBook Air, sustained load can make a step several times slower within a run.

## Results

Apple M2 MacBook Air (8-core GPU, 16 GB), macOS 26.3, Python 3.12.13, PyTorch 2.16.0, MLX 0.33.0, float32.
Measured on 2026-12-29 with `python -m cudintosh.bench --backends mps cudintosh mlx mlx-compiled mps-sdpa mlx-sdpa cpu`.

| backend | ms / step (median) | tokens / s | vs PyTorch mps |
|---|---:|---:|---:|
| PyTorch `mps` | 389.8 | 21,016 | 1.00x |
| **cudintosh** (PyTorch `mps` + Metal kernels) | **354.6** | **23,100** | **1.10x** |
| PyTorch `mps`, `scaled_dot_product_attention` | 381.8 | 21,458 | 1.02x |
| MLX | 519.6 | 15,766 | 0.75x |
| MLX, `mx.compile` | 404.2 | 20,265 | 0.96x |
| MLX, `mx.fast.scaled_dot_product_attention` | 677.1 | 12,099 | 0.58x |
| PyTorch CPU | 1664.6 | 4,921 | 0.23x |

PyTorch `mps` and cudintosh ran with the thermal state nominal; from the MLX rows on, the Mac reported "fair". The
first four rows had a p10 to p90 spread under 1%, and an earlier run of the same backends (all GPU rows nominal) gave
389.9 ms for PyTorch `mps`, 519.1 ms for MLX and 404.3 ms for compiled MLX. The SDPA and CPU rows were noisier in this
run; in the earlier one, PyTorch SDPA took 377.5 ms, MLX fast SDPA 483.4 ms and the CPU 1162.1 ms. On this model and
this Mac, MLX was not faster than PyTorch `mps`.

The cudintosh model reaches the same loss as plain PyTorch: over 50 steps the two loss curves differ by at most 8e-6.

### The kernels

Both are written in Metal Shading Language and compiled at runtime with `torch.mps.compile_shader`, which ships with
PyTorch, so there is no C++ extension to build. Each one has a backward pass and is tested against PyTorch in float32,
float16 and bfloat16.

- **Fused scale + causal mask + softmax** (`cudintosh/kernels/softmax.py`). Plain PyTorch attention does
  `att * scale`, `masked_fill` and `softmax` as three passes over the (batch, heads, T, T) score tensor, and three more
  backward. The kernel does one pass each way, reads only the unmasked triangle, and uses one SIMD group per row with
  an online softmax. On the small GPT's shape (32, 6, 256, 256) in float32: forward 3.88 ms to 1.08 ms (3.6x), forward
  plus backward 8.21 ms to 2.25 ms (3.6x). This is where the 1.10x step speedup comes from.
- **GELU** (`cudintosh/kernels/gelu.py`). Same speed as PyTorch's (about 90 GB/s, close to the M2's memory
  bandwidth). An elementwise op on its own cannot beat a good existing kernel; it only helps once fused into something
  else. It is here as the simplest working example of the approach.

## Dashboard

`python -m cudintosh.dashboard` opens a local page that trains PyTorch `mps` and cudintosh (and MLX with
`--lanes mps cudintosh mlx`) on the same batches, one step each in turn, and shows time per step, tokens per second,
loss and memory live. It uses only the Python standard library and a single HTML file. A terminal version and more
views are planned.

## Plan

1. ~~**Measure:** train the same small GPT with PyTorch on `mps`, on the CPU and with MLX, and find where the time goes.~~
2. ~~**First kernel:** one Metal kernel called from PyTorch, checked against the original operation and timed.~~
3. **Fused kernels** for the heaviest steps: attention (next: a fused attention that never writes the T x T matrix),
   LayerNorm, the optimizer update.
4. **One line to use it:** a model passed through `cudintosh.optimize(model)` trains faster with no other change.
5. **Publish the numbers:** time and memory per step against plain PyTorch and MLX, on every Mac it has been tested on.

Only Apple Silicon is supported. There are no plans for Windows or Linux.
