"""`cudaintosh.optimize(model)`: find the patterns cudaintosh has kernels for in a PyTorch model and use the kernels.

How it works. `optimize` wraps `model.forward` with `torch.compile` using a small custom backend, not Inductor.
TorchDynamo traces the forward into an FX graph (a list of the torch calls it makes, with the shapes, dtypes and
devices of every tensor); the backend looks for the patterns below, swaps each match for a call to a cudaintosh op, and
runs the graph as ordinary eager PyTorch. Code Dynamo cannot trace stays as it was. Autograd works as usual.

Patterns it rewrites, on mps tensors in float32, float16 or bfloat16:

  1. scale + causal mask + softmax, written out by hand, as in nanoGPT and "Let's build GPT":
         att = (q @ k.transpose(-2, -1)) * scale        # or / sqrt(d), or no scale
         att = att.masked_fill(mask, float("-inf"))     # mask built from a buffer such as self.bias[:, :, :T, :T] == 0
         att = F.softmax(att, dim=-1)                   # or torch.softmax / att.softmax
  2. F.scaled_dot_product_attention(q, k, v, is_causal=True) with no attn_mask and no dropout: blocked attention
     kernels that never store the T x T matrix (cudaintosh/kernels/flash_attention.py).
  3. GELU: nn.GELU() modules and F.gelu calls with approximate="none" (same speed as PyTorch; see the README).

Every rewrite is checked again when it runs: if the tensors are not on mps, the dtype is not supported, the shapes do
not fit, or the mask turns out not to be causal, the original PyTorch computation runs instead. The mask check runs
once per mask (and again if the buffer is modified in place), not on every step.

If nothing in the model matches, or Dynamo cannot trace it, the wrapper removes itself after the first forward pass,
the model is left exactly as it was, and a warning says so. `cudaintosh.report(model)` tells you what was found.
"""

from __future__ import annotations

import itertools
import math
import operator
import warnings
from collections import Counter
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from cudaintosh import ops
from cudaintosh.kernels.flash_attention import flash_attention, why_unsupported
from cudaintosh.kernels.metal import supported
from cudaintosh.kernels.softmax import causal_mask

ATTENTION_SOFTMAX = "scale + causal mask + softmax -> fused Metal kernel"
SDPA = "scaled_dot_product_attention(is_causal=True) -> blocked Metal attention"
GELU = "GELU -> Metal GELU"


@dataclass
class Report:
    """What `optimize` did to a model. Filled in during the first forward pass."""

    status: str = "waiting for the first forward pass"
    replaced: Counter = field(default_factory=Counter)  # (pattern, module path) -> times seen
    skipped: list[str] = field(default_factory=list)  # near misses, with the reason
    notes: list[str] = field(default_factory=list)  # things to know (transformers models)
    fallbacks: Counter = field(default_factory=Counter)  # reason -> calls that ran plain PyTorch at run time
    previous_attn_implementation: str | None = None  # transformers models: what to switch back to

    def __str__(self) -> str:
        lines = [f"cudaintosh: {self.status}"]
        by_pattern = Counter()
        for pattern, where in self.replaced:
            by_pattern[pattern] += 1
        for pattern, n in by_pattern.items():
            wheres = [w for p, w in self.replaced if p == pattern]
            if len(wheres) == 1 and " " in wheres[0]:  # a summary such as "30 layers", not a module path
                lines.append(f"  replaced {pattern} in {wheres[0]}")
            else:
                lines.append(f"  replaced {n} x {pattern}")
        for reason in dict.fromkeys(self.skipped):  # unique, in order
            lines.append(f"  not replaced: {reason}")
        for note in dict.fromkeys(self.notes):
            lines.append(f"  note: {note}")
        for reason, n in self.fallbacks.items():
            lines.append(f"  fell back to PyTorch {n} x: {reason}")
        return "\n".join(lines)


def optimize(model: nn.Module, *, attention: bool | str = "auto", gelu: bool = True, verbose: bool = True,
             **hf_parts: bool) -> nn.Module:
    """Use cudaintosh's Metal kernels inside `model` wherever a supported pattern is found. Returns the same model.

    A Hugging Face transformers model is switched right away (see cudaintosh.hf): the blocked attention kernels,
    the fused linear cross-entropy for the loss, and fused RMSNorm, SwiGLU and RoPE where the architecture has them.
    Extra keyword arguments `loss`, `norm`, `mlp` and `rope` (all True by default) turn those parts off one by one.
    With attention="auto" (the default) models with head dim 128 keep PyTorch's SDPA, which is as fast there; pass
    attention=True to use the kernels anyway. For other models "auto" means True.
    Any other model is handled as below.

    The model is changed in place and its parameters, buffers and state_dict are untouched. Move it to the GPU
    (`model.to("mps")`) before the first forward pass: that is when the patterns are looked for. Set `attention` or
    `gelu` to False to leave that pattern alone; `verbose` prints the report after the first forward pass.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"cudaintosh.optimize expects an nn.Module, got {type(model).__name__}")
    from cudaintosh import hf

    if hf.is_transformers_model(model):
        # Hugging Face models get their attention switched through transformers' own extension point instead.
        return hf.optimize(model, verbose=verbose, attention=attention, **hf_parts)
    if hf_parts:
        raise TypeError(f"{', '.join(hf_parts)}: only for Hugging Face transformers models")
    if "forward" in model.__dict__ and hasattr(model, "_cudaintosh"):
        return model  # already optimized and active

    report = Report()
    original_forward = model.forward
    backend = _make_backend(model, report, attention=attention, gelu=gelu)
    compiled_forward = torch.compile(original_forward, backend=backend)
    state = {"first": True}

    def restore(status: str) -> None:
        report.status = status
        model.__dict__.pop("forward", None)  # the class's own forward is visible again

    def forward(*args, **kwargs):
        if not state["first"]:
            return compiled_forward(*args, **kwargs)
        state["first"] = False
        try:
            out = compiled_forward(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - any tracing failure means: leave the model alone
            first_line = (str(e).strip().splitlines() or [""])[0]
            restore(f"model unchanged, torch.compile could not trace it ({type(e).__name__}: {first_line})")
            warnings.warn(str(report), stacklevel=2)
            return original_forward(*args, **kwargs)
        if report.replaced:
            report.status = "active"
            if verbose:
                print(report)
        else:
            restore("model unchanged, no supported pattern found")
            warnings.warn(str(report), stacklevel=2)
        return out

    model.forward = forward
    model._cudaintosh = report
    return model


def report(model: nn.Module) -> Report | None:
    """The Report of a model passed through `optimize`, or None if it was not."""
    return getattr(model, "_cudaintosh", None)


# ---------------------------------------------------------------------------------------------------------------------
# What the rewritten graph calls. Each function re-checks its inputs and falls back to the exact original PyTorch code.


def fused_attention_softmax(scores, scale_op, scale_value, fill_mask, mask_sources, site):
    """Replaces softmax((scores <scale_op> scale_value).masked_fill(fill_mask, -inf), dim=-1)."""
    if supported(scores) and scores.dim() >= 2 and _is_causal_fill(fill_mask, scores, mask_sources, site):
        scale = 1.0 if scale_op is None else (scale_value if scale_op == "mul" else 1.0 / scale_value)
        return ops.causal_softmax(scores, float(scale))
    if scale_op == "mul":
        scores = scores * scale_value
    elif scale_op == "div":
        scores = scores / scale_value
    return F.softmax(scores.masked_fill(fill_mask, float("-inf")), dim=-1)


def fused_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """Replaces F.scaled_dot_product_attention; only the causal, unmasked, no-dropout, Tq == Tk case is changed.

    That case runs the blocked attention kernels (no T x T matrix, forward or backward) when the head dim is one they
    are compiled for, and the fused softmax between two matmuls otherwise.
    """
    if (is_causal and attn_mask is None and dropout_p == 0.0 and q.dim() == 4 and k.dim() == 4
            and q.size(-2) == k.size(-2) and (enable_gqa or q.size(1) == k.size(1))
            and why_unsupported(q, k, v) is None):
        # PyTorch's is_causal aligns the mask to the top-left corner, cudaintosh's to the bottom-right; with Tq == Tk
        # (checked above) they are the same mask.
        return flash_attention(q, k, v, causal=True, scale=scale)
    if (is_causal and attn_mask is None and dropout_p == 0.0 and not enable_gqa
            and supported(q) and q.dim() >= 2 and q.dtype == k.dtype == v.dtype
            and k.device == q.device and v.device == q.device
            and q.shape[:-1] == k.shape[:-1] and k.shape[:-1] == v.shape[:-1]):
        return ops.causal_attention(q, k, v, scale)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                                          scale=scale, enable_gqa=enable_gqa)


def metal_gelu(x, approximate="none"):
    """Replaces F.gelu."""
    if approximate == "none":
        return ops.gelu(x)
    return F.gelu(x, approximate=approximate)


_mask_checks: dict = {}


def _is_causal_fill(fill_mask, scores, mask_sources, site) -> bool:
    """True if `fill_mask` (True = hidden) is exactly the causal mask for these scores, broadcast over batch and heads.

    The answer is cached per rewrite site, mask shape and the identity and version of the buffers the mask is built
    from, so it costs one comparison per mask, and the comparison runs again if a buffer is modified in place.
    """
    tq, tk = scores.shape[-2], scores.shape[-1]
    key = (site, tuple(fill_mask.shape), tuple((s.data_ptr(), s._version) for s in mask_sources))
    ok = _mask_checks.get(key)
    if ok is None:
        ok = (
            isinstance(fill_mask, torch.Tensor)
            and fill_mask.dtype == torch.bool
            and fill_mask.dim() >= 2
            and tuple(fill_mask.shape[-2:]) == (tq, tk)
            and all(d == 1 for d in fill_mask.shape[:-2])
            and tk >= tq
            and torch.equal(fill_mask.reshape(tq, tk), ~causal_mask(tq, tk, fill_mask.device))
        )
        _mask_checks[key] = ok
    return ok


# ---------------------------------------------------------------------------------------------------------------------
# The graph rewrite.

_sites = itertools.count()
SOFTMAX_FUNCTIONS = {F.softmax, torch.softmax}
MUL_FUNCTIONS = {operator.mul, torch.mul}
DIV_FUNCTIONS = {operator.truediv, torch.div}


def _make_backend(model: nn.Module, report: Report, attention: bool, gelu: bool):
    def backend(gm: torch.fx.GraphModule, example_inputs):
        # Graph inputs that are the model's own buffers (a causal mask is usually one) are safe to build a mask from;
        # anything else that comes in (token ids, a padding mask) is not.
        buffer_ids = {id(b) for b in model.buffers()}
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        buffers = {n for n, t in zip(placeholders, example_inputs) if id(t) in buffer_ids}
        for node in list(gm.graph.nodes):
            if attention and _is_softmax(node):
                _rewrite_attention_softmax(gm, node, buffers, report)
            elif attention and node.op == "call_function" and node.target is F.scaled_dot_product_attention:
                _rewrite_sdpa(node, report)
            elif gelu and node.op == "call_function" and node.target is F.gelu:
                _rewrite_gelu(node, report)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        return gm.forward  # run the rewritten graph eagerly

    return backend


def _is_softmax(node) -> bool:
    return (node.op == "call_function" and node.target in SOFTMAX_FUNCTIONS) or (
        node.op == "call_method" and node.target == "softmax"
    )


def _arg(node, index: int, name: str, default=None):
    """Argument `name` of a call node, whether it was passed by position or by keyword."""
    if name in node.kwargs:
        return node.kwargs[name]
    return node.args[index] if len(node.args) > index else default


def _value(node):
    """The example value Dynamo recorded for a node (a FakeTensor for tensors), or the constant itself."""
    return node.meta.get("example_value") if isinstance(node, torch.fx.Node) else node


def _fits_kernel(node) -> bool:
    t = _value(node)
    return isinstance(t, torch.Tensor) and supported(t)


def _where(node) -> str:
    """Module path of a node, like 'blocks.0.attn', for the report."""
    stack = node.meta.get("nn_module_stack")
    if not stack:
        return "forward"
    path, module_type = list(stack.values())[-1]
    path = path.removeprefix("L['self']").removeprefix(".")
    return path or module_type.__name__


def _rewrite_attention_softmax(gm, softmax, buffers, report: Report) -> None:
    x = softmax.args[0]
    dim = _arg(softmax, 1, "dim")
    out = _value(softmax)
    dtype = _arg(softmax, 3 if softmax.target is F.softmax else 2, "dtype")
    if not isinstance(x, torch.fx.Node) or not isinstance(out, torch.Tensor):
        return
    if dim not in (-1, out.dim() - 1) or dtype is not None:
        return
    # softmax(masked_fill(scores, mask, -inf)), with nothing else using the masked scores.
    if not (_is_call(x, "masked_fill", {torch.masked_fill}) and len(x.users) == 1):
        return
    scaled, mask, fill = x.args[0], x.args[1], x.args[2]
    if not (isinstance(fill, float) and math.isinf(fill) and fill < 0):
        return
    # Optional scale in front: scores * c, c * scores or scores / c, with c a number.
    scores, scale_op, scale_value = scaled, None, None
    if isinstance(scaled, torch.fx.Node) and len(scaled.users) == 1 and len(scaled.args) == 2:
        a, b = scaled.args
        if _is_call(scaled, "mul", MUL_FUNCTIONS):
            if _is_number(b) and isinstance(_value(a), torch.Tensor):
                scores, scale_op, scale_value = a, "mul", b
            elif _is_number(a) and isinstance(_value(b), torch.Tensor):
                scores, scale_op, scale_value = b, "mul", a
        elif _is_call(scaled, "div", DIV_FUNCTIONS) and _is_number(b):
            scores, scale_op, scale_value = a, "div", b
    where = _where(softmax)
    if not _fits_kernel(scores):
        t = _value(scores)
        report.skipped.append(f"{where}: attention softmax on {getattr(t, 'device', '?')} "
                              f"{getattr(t, 'dtype', '')} (needs mps, float32/float16/bfloat16)")
        return
    sources = _mask_sources(mask, buffers)
    if sources is None:
        report.skipped.append(f"{where}: the attention mask depends on a model input (e.g. a padding mask)")
        return

    graph = gm.graph
    site = next(_sites)  # identifies this call site in the mask-check cache
    with graph.inserting_before(softmax):
        fused = graph.call_function(fused_attention_softmax,
                                    (scores, scale_op, scale_value, mask, tuple(sources), site))
    fused.meta.update(softmax.meta)
    softmax.replace_all_uses_with(fused)
    graph.erase_node(softmax)
    report.replaced[(ATTENTION_SOFTMAX, where)] += 1


def _mask_sources(mask, buffers) -> list | None:
    """The buffer placeholders a mask is computed from, or None if it also depends on any other graph input."""
    if not isinstance(mask, torch.fx.Node):
        return None
    sources, seen, todo = [], set(), [mask]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "placeholder":
            if n not in buffers:
                return None
            sources.append(n)
        todo.extend(n.all_input_nodes)
    return sources


def _rewrite_sdpa(node, report: Report) -> None:
    where = _where(node)
    q = node.args[0] if node.args else node.kwargs.get("query")
    causal = _arg(node, 5, "is_causal", False)
    mask = _arg(node, 3, "attn_mask")
    dropout = _arg(node, 4, "dropout_p", 0.0)
    if causal is not True:
        report.skipped.append(f"{where}: scaled_dot_product_attention without is_causal=True")
    elif mask is not None:
        report.skipped.append(f"{where}: scaled_dot_product_attention with an attn_mask")
    elif not (isinstance(dropout, (int, float)) and dropout == 0):
        report.skipped.append(f"{where}: scaled_dot_product_attention with dropout (fused only when dropout_p=0)")
    elif not _fits_kernel(q):
        report.skipped.append(f"{where}: scaled_dot_product_attention not on mps in float32/float16/bfloat16")
    else:
        node.target = fused_sdpa
        report.replaced[(SDPA, where)] += 1


def _rewrite_gelu(node, report: Report) -> None:
    if _arg(node, 1, "approximate", "none") == "none" and _fits_kernel(node.args[0] if node.args else None):
        node.target = metal_gelu
        report.replaced[(GELU, _where(node))] += 1


def _is_call(node, method: str, functions) -> bool:
    if not isinstance(node, torch.fx.Node):
        return False
    return (node.op == "call_method" and node.target == method) or (
        node.op == "call_function" and node.target in functions
    )


def _is_number(x) -> bool:
    """A Python number, or a graph value that is a number (a scale computed from a dynamic shape)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return True
    return isinstance(x, torch.fx.Node) and isinstance(_value(x), (int, float, torch.SymInt, torch.SymFloat))
