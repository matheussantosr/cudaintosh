<p align="right"><b>English</b> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.de.md">Deutsch</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/lockup-dark.svg">
    <img src="docs/logo/lockup.svg" alt="cudaintosh" width="460">
  </picture>
</p>

**CUDA never came to the Macintosh. So we wrote some kernels ourselves.**

cudaintosh is a set of hand-written Metal kernels for training PyTorch models on Apple Silicon Macs, switched on with
one line: blocked ("flash") attention that never stores the T x T matrix, a fused linear + cross-entropy that never
stores the logits, fused RMSNorm, SwiGLU and RoPE, and an AdamW step in one pass. It works on Hugging Face models
(Llama/SmolLM2, Qwen2, Qwen3, Mistral, GPT-2) and on your own. No C++ build, no Xcode, no leaving PyTorch.

[![tests](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml/badge.svg)](https://github.com/matheussantosr/cudaintosh/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

```python
import cudaintosh
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").to("mps")
cudaintosh.optimize(model)                              # prints what it switched
opt = cudaintosh.AdamW(model.parameters(), lr=3e-4)     # drop-in for torch.optim.AdamW

loss = model(input_ids=ids, labels=ids).loss            # train as usual
loss.backward(); opt.step(); opt.zero_grad()
```

> **Status: v2, early and honest.** Measured on an M2 MacBook Air, against PyTorch 2.16 on `mps`, forward + backward:
> the attention kernels are **2.0x to 2.2x faster than PyTorch's SDPA** at head dim 64 (context 1024 to 4096), the
> fused loss is **2.7x faster and keeps 110 to 130 MB alive instead of 192 to 1,536 MB**, and RMSNorm, RoPE, SwiGLU
> and AdamW are 1.4x to 5.5x faster on their own. The one end-to-end number measured so far is from v1: **1.10x on a
> full training step of a 10.8M-parameter GPT**. The v2 end-to-end numbers on SmolLM2, GPT-2 and Qwen2.5 are
> **pending**: the Mac they were run on stayed thermally throttled for hours, and throttled numbers are not
> published here. One command reproduces them (see [End to end](#end-to-end-pending)).

## Install

You need a Mac with Apple Silicon (M1 or newer), Python 3.10+ and PyTorch 2.6+ (developed on macOS 26.3 with PyTorch
2.16.0); for Hugging Face models, transformers 5 (developed with 5.27.1).

```sh
pip install "cudaintosh[hf] @ git+https://github.com/matheussantosr/cudaintosh"
```

From source, with MLX for the v1 comparison benchmark and pytest for the tests:

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[hf,mlx,dev]"
```

## What `optimize` switches

`cudaintosh.optimize(model)` changes the model in place and returns it. On a Hugging Face model it prints a report
like this; `cudaintosh.report(model)` shows it again at any time, with anything that fell back and why.

```
cudaintosh: active (attn_implementation 'sdpa' -> 'cudaintosh', fused loss, RMSNorm, SwiGLU, RoPE)
  replaced attention -> blocked Metal attention (transformers attention backend) in 30 layers
  replaced lm_head + cross-entropy -> fused linear cross-entropy (logits never stored) in the output layer
  replaced RMSNorm -> Metal RMSNorm in 61 norms
  replaced MLP silu(gate) * up -> Metal SwiGLU in 30 MLPs
  replaced rotary embeddings (apply_rotary_pos_emb) -> Metal RoPE in all layers
```

| part | Llama, SmolLM2, Qwen2, Qwen3, Mistral | GPT-2 | other transformers models | your own model |
|---|---|---|---|---|
| attention: blocked kernels, memory grows with T, not T² | yes (head dim 32, 64, 80, 96; head dim 128 keeps SDPA, see below) | yes | yes, if the model takes transformers' attention backends | `F.scaled_dot_product_attention(..., is_causal=True)`; the nanoGPT masked-softmax pattern gets the v1 fused softmax instead |
| loss: lm_head + cross-entropy fused, logits never stored | yes | yes | no | `cudaintosh.ops.linear_cross_entropy` |
| RMSNorm | yes | - | no | `cudaintosh.ops.rms_norm` |
| SwiGLU (`silu(gate) * up`) | yes | - | no | `cudaintosh.ops.swiglu` |
| RoPE | yes | - | no | `cudaintosh.ops.apply_rope` |
| GELU | - | PyTorch's single-kernel tanh GELU instead of eight ops | no | `nn.GELU` / `F.gelu` (v1 kernel) |
| optimizer | `cudaintosh.AdamW` for any model, a drop-in for `torch.optim.AdamW` (no `amsgrad`, no `maximize`) | | | |

Every replacement checks its inputs when it runs and falls back to the original PyTorch code when they don't fit, so
a false match costs speed, not correctness. Things that fall back to PyTorch: tensors not on `mps` or not in
float32/float16/bfloat16, attention dropout while training (set it to 0.0; GPT-2 has it on by default), sliding-window
layers, logit soft-capping, attention sinks, ALiBi and other position biases, non-causal attention (encoders,
cross-attention), custom 4-d masks and packed sequences, `output_attentions=True`. Padding masks from
`attention_mask` are supported, and so is generation with a KV cache. In training calls with `labels` the fused loss
returns `logits=None`, because it never builds them; calls without labels (generation, evaluation) are unchanged.
Each part can be turned off: `cudaintosh.optimize(model, loss=False, norm=False, mlp=False, rope=False,
attention=False)`.

Not a Hugging Face model? The same call finds the patterns in your own model's graph (it traces `forward` with
TorchDynamo and runs the result as plain eager PyTorch), or you can call the ops directly:

```python
import cudaintosh.ops as cops

y = cops.attention(q, k, v, causal=True)                        # (batch, heads, T, head_dim); never stores T x T
loss = cops.linear_cross_entropy(h, lm_head.weight, labels)     # never stores the (tokens, vocab) logits
y = cops.rms_norm(x, weight, eps=1e-6)
y = cops.swiglu(gate, up)                                       # silu(gate) * up
q, k = cops.apply_rope(q, k, cos, sin)                          # like transformers' apply_rotary_pos_emb
```

They run the Metal kernel on `mps` tensors and plain PyTorch anywhere else, with autograd in both cases.

## Results

All numbers come from one machine: **MacBook Air M2 (8-core GPU, 16 GB, fanless), macOS 26.3, Python 3.12.13,
PyTorch 2.16.0, transformers 5.27.1**, measured on the date given with each table. A fanless Air slows down when it
is hot, so every row carries the macOS thermal pressure level it was measured in ("nominal" is cool; "moderate" means
the system had started to manage heat; "heavy" means throttled, and those timings are left out). Op timings
alternate PyTorch and cudaintosh in rounds, so a change in temperature affects both alike; the ratio is the number
to trust.

### Attention (forward + backward)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-float32-dark.svg">
  <img alt="Causal attention forward and backward, cudaintosh vs PyTorch SDPA, float32: 1.75x to 2.19x at head dim 64, 0.90x to 1.02x at head dim 128." src="docs/images/attention-float32-light.svg">
</picture>

Causal, batch 1, `python -m cudaintosh.opbench attention`, 2026-12-30, every row "nominal". Head dim 64 is
SmolLM2-135M's shape (9 query heads, 3 key/value heads); head dim 128 uses 8 heads.

| context | head dim 64, float32: SDPA / cudaintosh | bfloat16 | head dim 128, float32 | bfloat16 |
|---:|---:|---:|---:|---:|
| 512 | 2.22 / 1.27 ms, **1.75x** | 2.41 / 1.31 ms, **1.84x** | 2.87 / 3.21 ms, 0.90x | 3.26 / 3.23 ms, 1.01x |
| 1,024 | 8.17 / 4.12 ms, **1.98x** | 8.62 / 4.37 ms, **1.97x** | 10.78 / 11.24 ms, 0.96x | 11.73 / 11.53 ms, 1.02x |
| 2,048 | 33.16 / 15.16 ms, **2.19x** | 35.10 / 16.20 ms, **2.17x** | 43.63 / 42.89 ms, 1.02x | 44.52 / 44.45 ms, 1.00x |
| 4,096 | 125.54 / 60.70 ms, **2.07x** | 127.78 / 60.67 ms, **2.11x** | 168.24 / 175.21 ms, 0.96x | 158.78 / 171.78 ms, 0.92x |

At head dim 128 the kernels are no faster than SDPA, so `optimize()` keeps SDPA for those models by default
(`attention=True` uses the kernels anyway, which still saves memory). The memory saving is the bigger point at long
context: PyTorch's SDPA on `mps` materialises the (heads, T, T) score matrix, which at 8,192 tokens is 2.25 GiB per
layer for SmolLM2; the blocked kernels keep one number per query row.

### Fused linear + cross-entropy (forward + backward)

lm_head + loss at SmolLM2's sizes (hidden 576, vocabulary 49,152), float32, `python -m cudaintosh.opbench loss`,
2026-12-30. "Kept" is the memory still allocated after the forward pass, i.e. what the loss holds for the backward.

| tokens | PyTorch | cudaintosh | speedup | PyTorch kept | cudaintosh kept | thermal |
|---:|---:|---:|---:|---:|---:|---|
| 1,024 | 347.7 ms | 125.8 ms | **2.76x** | 192 MB | 110 MB | nominal |
| 2,048 | 659.1 ms | 244.3 ms | **2.70x** | 384 MB | 113 MB | nominal |
| 4,096 | - | - | - | 768 MB | 117 MB | heavy (times left out) |
| 8,192 | - | - | - | 1,536 MB | 126 MB | heavy (times left out) |

The memory columns do not depend on temperature, so all four rows are shown; PyTorch's grows with the number of
tokens, cudaintosh's stays flat.

### RMSNorm, SwiGLU, RoPE, AdamW

`python -m cudaintosh.opbench layers`, float32, SmolLM2-135M's sizes, 2026-12-30, thermal state **moderate** for
every row (not "nominal": treat the absolute times as a little slow; the ratios come from alternating rounds).

| op (forward + backward) | shape | PyTorch | cudaintosh | speedup |
|---|---|---:|---:|---:|
| RMSNorm | 1,024 x 576 | 0.654 ms | 0.170 ms | **3.84x** |
| RMSNorm | 4,096 x 576 | 3.008 ms | 0.814 ms | **3.69x** |
| SwiGLU | 1,024 x 1,536 | 1.013 ms | 0.597 ms | **1.70x** |
| SwiGLU | 4,096 x 1,536 | 3.954 ms | 2.278 ms | **1.74x** |
| RoPE (q: 9 heads, k: 3 heads, head dim 64) | 1,024 positions | 0.798 ms | 0.189 ms | **4.22x** |
| RoPE | 4,096 positions | 3.990 ms | 0.723 ms | **5.52x** |
| AdamW step, 134.5M parameters, vs `torch.optim.AdamW()` (default) | | 105.0 ms | 44.9 ms | **2.34x** |
| AdamW step, vs `torch.optim.AdamW(fused=True)` | | 62.0 ms | 44.9 ms | **1.38x** |

Raw data for all of the above: [`docs/data/`](docs/data/).

### End to end (pending)

The numbers that matter are full training steps (forward, backward and optimizer) on real models, and the longest
context that trains. They are **not measured yet**: on the night of 2026-12-30 the Mac stayed at thermal pressure
"heavy" for hours while charging, with step times up to 12x slower than a cool run, and those results were thrown
away. This section will be filled in from the following command, which anyone can run:

```sh
python -m cudaintosh.campaign          # hours, mostly waiting for the Mac to cool; resumable; writes docs/data/ and the charts
```

It measures SmolLM2-135M, GPT-2 small and Qwen2.5-0.5B at contexts 512, 1,024 and 2,048 (GPT-2 stops at its 1,024
positions), float32 and bfloat16, batch 1 and 4: PyTorch (SDPA + `torch.optim.AdamW`) against cudaintosh
(`optimize()` + `cudaintosh.AdamW`), running **in lockstep**, one training step each in turn, so heat slows both
alike, with the median ratio over neighbouring step pairs as the headline. Then the longest context that trains,
with and without gradient checkpointing, a loss check over 40 steps on real text, and the v1 small GPT. See
[CONTRIBUTING.md](CONTRIBUTING.md#the-v2-campaign).

What to expect, honestly: a training step is mostly matrix multiplications, which cudaintosh leaves to PyTorch. The
kernels speed up the rest (attention, the loss, norms, the optimizer), so the end-to-end gain will be smaller than
the op-level ratios above, and largest at long context and small batch, where attention, the loss and the optimizer
are a big share of the step. The memory savings do not shrink that way.

### v1: a small GPT, full training step

Measured 2026-12-29 with v1 (the fused scale + causal mask + softmax and GELU kernels), before the v2 kernels
existed: a 10.8M-parameter character-level GPT (6 layers, 6 heads, embedding 384, context 256, batch 32, float32,
Tiny Shakespeare, AdamW), median of 40 timed steps, each backend in its own process after a cool-down.

| backend | ms / step | tokens / s | vs PyTorch `mps` |
|---|---:|---:|---:|
| **cudaintosh** v1 | **354.6** | **23,100** | **1.10x** |
| PyTorch `mps` + SDPA | 381.8 | 21,458 | 1.02x |
| PyTorch `mps` | 389.8 | 21,016 | 1.00x |
| MLX + `mx.compile` | 404.2 | 20,265 | 0.96x |
| MLX | 519.6 | 15,766 | 0.75x |

The same comparison through v2's `optimize()` and `cudaintosh.AdamW` is part of the campaign above
(`python -m cudaintosh.bench --lockstep --backends mps cudaintosh`). MLX was not compared in v2.

## Caveats

- **One chip, one machine.** Everything above is an M2 MacBook Air. Other chips may differ either way;
  [send your numbers](#run-it-on-your-mac).
- **Fanless throttling.** A MacBook Air under sustained load, or while charging, can sit at "heavy" thermal pressure
  for a long time, and step times then swing by several times. The tools record the thermal state of every step and
  the campaign interleaves PyTorch and cudaintosh so both see the same conditions; even so, close other apps and
  distrust wide spreads.
- **Head dim 128** (many 1B+ models): the attention kernels are not faster than SDPA there, so `optimize()` keeps
  SDPA unless you ask for the kernels to save memory.
- **Unsupported features fall back to PyTorch** (listed [above](#what-optimize-switches)); the report says which.
- **transformers 5 resets some layers on `model.train()`.** Its "kernels" integration deletes per-instance `forward`
  overrides of RMSNorm on every `train()` / `eval()`. cudaintosh switches the module's class instead, so the swap
  survives; an earlier v2 build lost it silently.
- **MLX is not compared in v2**, and `torch.compile` (Inductor) on `mps` is not compared at all yet.

## How it works

PyTorch's `mps` backend runs most operations as separate GPU kernels, each reading its inputs from memory and writing
its output back. Big matrix multiplications are compute-bound and PyTorch already runs them well. Everything around
them is memory-bound: a norm, an activation, a rotary embedding or an optimizer step makes several full passes over
large tensors, and attention and the loss build temporaries of size T x T and tokens x vocabulary. cudaintosh
replaces those groups of passes with one Metal kernel each, and never builds the big temporaries:

- **Attention** walks over the keys in blocks with an online softmax, using the 8 x 8 `simdgroup` matrix tiles the
  Apple GPU multiplies in hardware, and saves only the output and one number per query row; the backward recomputes
  the scores block by block (FlashAttention-2). [`kernels/flash_attention.py`](cudaintosh/kernels/flash_attention.py)
- **The loss** processes the tokens in chunks: the logits of one chunk, then one kernel that computes the loss and
  overwrites them with their gradient, then the gradients of the hidden states and the weight, all during the
  forward pass. It also splits the vocabulary-long matrix product into pieces, because `mps` matmuls get very slow
  with a very long inner dimension. [`kernels/cross_entropy.py`](cudaintosh/kernels/cross_entropy.py)
- **RMSNorm, SwiGLU, RoPE and AdamW** each become one pass forward and one or two backward
  ([`kernels/`](cudaintosh/kernels/)).

The kernels are Metal source strings compiled at run time with `torch.mps.compile_shader`, which ships with PyTorch,
so installing cudaintosh is just `pip install`. Hugging Face models are switched through transformers' own attention
interface and per-module replacements; other models through a small TorchDynamo backend that pattern-matches the
graph. Each kernel file explains its thread layout in the comments.

## Run it on your Mac

```sh
pip install -e ".[hf,mlx]"                     # in a clone of this repo
python -m cudaintosh.campaign                  # v2: everything, resumable; --quick for a short smoke test
python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60   # v1 bench
```

Then open a [benchmark result issue](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml)
with the output. Results from M1, M3 and M4 chips, and from Macs with fans, are especially welcome.

Other tools in the repo:

```sh
python -m cudaintosh.opbench attention        # one kernel against the PyTorch op it replaces (also loss, layers)
python -m cudaintosh.memory search --model HuggingFaceTB/SmolLM2-135M   # longest context that trains
python -m cudaintosh.memory speed --model HuggingFaceTB/SmolLM2-135M    # full steps, PyTorch vs cudaintosh in lockstep
python -m cudaintosh.profile --hf HuggingFaceTB/SmolLM2-135M --backend cudaintosh-adamw   # where a step's time goes
python -m cudaintosh.dashboard                # PyTorch vs cudaintosh, live in your browser (small GPT)
python -m cudaintosh.plots                    # redraw the charts in docs/images from docs/data
python -m pytest tests                        # every kernel against PyTorch, forward and backward
```

## Roadmap

- [x] Benchmark harness with synchronization, warm-up and thermal tracking; v1 fused softmax and GELU
- [x] Blocked (flash) attention, forward and backward, with padding masks and grouped-query attention
- [x] Fused linear + cross-entropy, RMSNorm, SwiGLU, RoPE, AdamW
- [x] `cudaintosh.optimize` for Hugging Face models (Llama, Qwen2, Qwen3, Mistral, GPT-2)
- [ ] End-to-end numbers for v2 on a cool Mac (`python -m cudaintosh.campaign`)
- [ ] Faster attention at head dim 128
- [ ] Compare with `torch.compile` (Inductor) on `mps`, and with MLX in bf16
- [ ] Results on more chips: M1, M3, M4, Pro, Max, Ultra (that's where you come in)

## Contributing

Bug reports, benchmark numbers, models that `optimize` should understand, and new kernels are all welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests, the measurement campaign and a step-by-step guide to adding a
kernel.

## License

[MIT](LICENSE). Mac only, on purpose: there are no plans for Windows or Linux (they have CUDA).
