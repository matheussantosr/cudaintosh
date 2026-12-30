# Contributing to cudaintosh

Thanks for helping! There are two easy ways in, and neither needs you to write Metal:

- **Run the benchmark on your Mac and post the numbers** (see [below](#submitting-benchmark-numbers)). Every chip we
  hear from makes the results more useful.
- **Try `cudaintosh.optimize` on your own model** and open an issue with what `cudaintosh.report(model)` says, especially
  if it found nothing. Real models are how the pattern matcher gets better.

## Setup

You need an Apple Silicon Mac (M1 or newer) and Python 3.10+.

```sh
git clone https://github.com/matheussantosr/cudaintosh && cd cudaintosh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,hf,dev]"
```

## Running the tests

```sh
python -m pytest tests
```

The tests compare every kernel with the PyTorch code it replaces, forward and backward, in float32, float16 and
bfloat16, on odd shapes as well as the benchmark's. They need the GPU: on a machine without mps (including GitHub's
hosted runners, which are virtual machines) the kernel tests are skipped, so run them on a real Mac before opening a
pull request that touches a kernel.

`tests/test_hf.py` checks the Hugging Face integration on tiny models built from a config (no download). The same
check on real checkpoints (GPT-2 small, SmolLM2-135M and Qwen2.5-0.5B, about 1.8 GB of downloads into the normal
Hugging Face cache) runs only when you ask for it:

```sh
CUDAINTOSH_HF_MODELS=1 python -m pytest tests/test_hf.py -v
```

## How the code is laid out

| path | what it is |
|---|---|
| `cudaintosh/kernels/` | the Metal kernels. `gelu.py` is the simplest one; read it first. `metal.py` has the shared helpers. `flash_attention.py` is the blocked attention (forward, and the two backward kernels), `cross_entropy.py` the fused linear cross-entropy, `rmsnorm.py`, `swiglu.py` and `rope.py` the Llama-style layers, `adamw.py` the optimizer step (`cudaintosh.AdamW`). |
| `cudaintosh/ops.py` | public ops: the kernel on mps, plain PyTorch everywhere else |
| `cudaintosh/rewrite.py` | `cudaintosh.optimize`: finds patterns in a model's graph and swaps in the ops |
| `cudaintosh/hf.py` | `cudaintosh.optimize` for Hugging Face models: the attention backend, the fused loss, and the RMSNorm, SwiGLU and RoPE replacements |
| `cudaintosh/memory.py` | longest context (or batch) that trains, tokens per second (PyTorch and cudaintosh in lockstep), and a loss check, on Hugging Face models |
| `cudaintosh/campaign.py` | every v2 measurement in one resumable command, results into `docs/data/` (see [below](#the-v2-campaign)) |
| `cudaintosh/bench.py` | full training-step benchmark, one process per backend, with cool-down and thermal tracking |
| `cudaintosh/opbench.py` | one kernel against the PyTorch ops it replaces (`attention`, `loss`, `layers`, ...), and `attention-tune` for the attention kernels' launch shapes |
| `cudaintosh/profile.py` | where the GPU time of an mps training step goes, per aten op |
| `cudaintosh/plots.py` | the README charts, as SVG, from the benchmark JSON in `docs/data/` |
| `cudaintosh/thermal.py` | the macOS thermal pressure level, read through libnotify so it is current in long-running processes |
| `cudaintosh/dashboard/` | the live browser dashboard (standard library server + one HTML file) |
| `cudaintosh/models/` | the same small GPT in PyTorch and in MLX |

## Adding a kernel

1. **Profile first.** `python -m cudaintosh.profile` shows which ops take the GPU time. A kernel is worth writing when
   it removes passes over memory (fusing several ops) or does less work; an elementwise op on its own runs at
   memory speed already (see the GELU numbers in the README).
2. **Write the kernel** in `cudaintosh/kernels/<name>.py`, following `softmax.py`: the Metal source as a string, a
   template instantiated for `float`, `half` and `bfloat`, compiled with `compile_library(SOURCE)`, and a
   `torch.autograd.Function` with forward and backward. Do the math in `float` inside the kernel. Comment the thread
   layout: which thread handles which elements, and how threads combine their results.
   Put `UNROLL` (`_Pragma("clang loop unroll(full)")`, see `flash_attention.py`) before loops with compile-time
   bounds that index arrays of registers or simdgroup matrices: without it the Metal compiler may keep those arrays
   in memory, which made the attention kernels 2.5x slower.
3. **Write a reference** in plain PyTorch next to it and **test against it** in `tests/test_<name>.py`: forward and
   backward, float32 with tight tolerances, float16 and bfloat16 with loose ones, and awkward shapes (size 1, sizes
   that are not multiples of 32, the largest shape you care about).
4. **Expose it** in `cudaintosh/ops.py`, with the PyTorch fallback for tensors that are not on mps.
5. **Time it** with a case in `cudaintosh/opbench.py`, and then in a real training step with `python -m cudaintosh.bench`.
   An op that is faster on its own does not always make the step faster.
6. **Optionally, teach `optimize` to find it**: add a rewrite in `cudaintosh/rewrite.py` and a test in
   `tests/test_optimize.py` that checks both a model it should change and one it should leave alone. The rewritten
   call must re-check its inputs at run time and fall back to the original computation when they do not fit.

## Measuring without fooling yourself

- End every timed step with `torch.mps.synchronize()` (or `.item()`); the GPU runs asynchronously.
- Skip the first steps (shader compilation, allocation) and report the median with its p10 to p90 range.
- Fanless Macs slow down when they get hot. The bench records the macOS thermal pressure level per step and waits
  for the machine to cool between backends; if a row's p10 to p90 range is wide, run it again. A MacBook Air
  throttles after two or three backends in a row, so for numbers you want to publish, run one backend per command
  and merge the files: `python -m cudaintosh.bench --backends mps --out runs/mps.json`, a pause, the next backend,
  then `python -m cudaintosh.bench --merge runs/mps.json runs/cudaintosh.json --out docs/data/bench.json`.
- Do not read the thermal state with `NSProcessInfo.thermalState` in a script: in a process without a Cocoa run loop
  it never updates after the first read. `cudaintosh/thermal.py` explains this and reads the system notification
  instead.
- Close GPU-heavy apps. A browser tab with video or WebGL can make the GPU several times slower for everyone.
- Report numbers with their conditions: Mac model, chip, memory, macOS, Python, PyTorch, MLX, dtype and date.

## The v2 campaign

`python -m cudaintosh.campaign` runs every measurement the README reports, one part after another: the ops against
PyTorch; full training steps of SmolLM2-135M, GPT-2 small and Qwen2.5-0.5B at contexts 512, 1024 and 2048, PyTorch
(SDPA + `torch.optim.AdamW`) against cudaintosh (`optimize()` + `cudaintosh.AdamW`); a loss check on real text; the
longest context that trains, with and without gradient checkpointing; and the v1 small GPT. Each part writes one JSON
file to `docs/data/`; at the end it redraws the charts and prints a summary table.

```sh
python -m cudaintosh.campaign --dry-run    # the plan, and which parts are done already
python -m cudaintosh.campaign --quick      # smoke test: tiny runs into runs/campaign-quick/, not results
python -m cudaintosh.campaign              # the real thing; Ctrl-C at any time and run it again to continue
python -m cudaintosh.campaign --only speed-gpt2-float32-b1 --redo   # one part again
```

- **Resumable.** A part whose JSON exists is skipped. A part writes to `<name>.json.partial` and renames it when it
  finishes, so an interrupted part runs again from the start next time.
- **Fair on a fanless Mac.** Before each part it waits up to 10 minutes (`--wait`) for the thermal pressure to drop to
  "moderate" or below, and at "trapping" it waits with no limit. Speed comparisons run in lockstep: one worker
  process per backend, one training step each in turn with the order flipped every step, and the reported speedup
  is the median over neighbouring step pairs. Every step's thermal state is saved and the summary marks rows that
  ran above "moderate" as throttled.
- **Before you start:** plug the Mac in, put it on a hard surface, quit everything else (browsers, chat apps, editors
  with language servers, cloud sync), and leave it alone for 15 minutes so it starts cool. Model downloads (about
  1.8 GB) go to the normal Hugging Face cache on the first run.

## Submitting benchmark numbers

1. Plug in the power adapter and close other heavy apps.
2. Run `python -m cudaintosh.campaign` (v2, see above), or the v1 bench:

   ```sh
   python -m cudaintosh.bench --backends mps cudaintosh mlx mlx-compiled mps-sdpa cpu --cooldown 60
   ```

3. Open a [benchmark result issue](https://github.com/matheussantosr/cudaintosh/issues/new?template=benchmark_result.yml),
   paste the whole output and attach the JSON files (`docs/data/` for the campaign, `runs/` for the bench).

## Pull requests

- Keep them small and about one thing.
- Run `python -m pytest tests` on a Mac.
- If a change claims a speedup, include the command and the before/after output with the conditions above.
- Do not change behaviour without a test that shows the new behaviour.

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE).
