# cudintosh

Faster training of small models on Apple Silicon Macs.

The name is a joke: CUDA, the thing every training stack is built on, does not exist on the Macintosh. cudintosh is the
part that should have been there.

## Why

A Mac with Apple Silicon has a capable GPU and memory shared between CPU and GPU. Training on it is still slow. PyTorch's
`mps` backend runs many operations as separate GPU calls and falls back to the CPU for some of them. Apple's MLX is
faster, but it means leaving PyTorch.

cudintosh aims to keep PyTorch and make small-model training on a Mac measurably faster, with Metal kernels written for
this hardware.

**Status:** nothing yet. Measuring comes first.

## Plan

1. **Measure:** train the same small GPT with PyTorch on `mps`, on the CPU and with MLX, and find where the time goes.
2. **First kernel:** one Metal kernel called from PyTorch, checked against the original operation and timed.
3. **Fused kernels** for the heaviest steps: attention, normalization, the optimizer update.
4. **One line to use it:** a model passed through cudintosh trains faster with no other change.
5. **Publish the numbers:** time and memory per step against plain PyTorch and MLX, on every Mac it has been tested on.

Only Apple Silicon is supported. There are no plans for Windows or Linux.
