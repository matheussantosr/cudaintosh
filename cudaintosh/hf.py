"""Hugging Face transformers models on cudaintosh's kernels.

    import cudaintosh
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").to("mps")
    cudaintosh.optimize(model)   # prints what it switched; train as usual

What `optimize()` changes, each part with its own switch (all on by default):

    attention   every attention layer -> the blocked Metal attention (kernels/flash_attention.py), through
                transformers' attention interface
    loss        lm_head + cross-entropy -> the fused linear cross-entropy (kernels/cross_entropy.py), in calls with
                labels and gradients enabled; the output's `logits` is then None (the logits are never built)
    norm        RMSNorm modules -> one Metal kernel forward, two backward (kernels/rmsnorm.py)
    mlp         silu(gate) * up -> the Metal SwiGLU (kernels/swiglu.py); GPT-2's eight-op tanh GELU -> PyTorch's
                single-kernel gelu(approximate="tanh")
    rope        apply_rotary_pos_emb -> the Metal RoPE (kernels/rope.py), patched in the model's modeling file

The attention: transformers lets other libraries register an attention function under a name (`AttentionInterface`),
together with the function that builds the attention mask for it (`AttentionMaskInterface`); a model then uses it
through `model.set_attn_implementation(name)` or `from_pretrained(..., attn_implementation=name)`. `register()` adds
"cudaintosh" to both, and `optimize()` switches the model to it.

The mask builder keeps the mask small. For plain causal attention it returns None (no padding) or the (batch, Tk)
padding mask itself, which the kernels read directly, instead of the (batch, 1, Tq, Tk) tensor SDPA gets. Anything
else (sliding windows, packed sequences, custom masks) gets SDPA's usual 4-d mask, and the attention function hands
those layers to SDPA.

Every replacement runs its kernel when it can and otherwise the original PyTorch code with the same arguments, so a
call it cannot handle still computes the right thing, just without the saving. The first time a reason to fall back
comes up for the attention it warns, and `cudaintosh.report(model)` lists every reason seen. Attention fallbacks:
tensors not on mps or not float32/float16/bfloat16, head dims other than 32/64/80/96/128, attention dropout while
training (p > 0), sliding-window layers, soft-capping, attention sinks, position biases (ALiBi, T5), non-causal
attention (encoders, cross-attention), custom 4-d masks and packed sequences.

The norm, MLP, loss and RoPE replacements only apply to the architectures listed in RMSNORM_CLASSES,
SWIGLU_MLP_CLASSES, FUSED_LOSS_MODELS and ROPE_ATTENTION_CLASSES (Llama, Qwen2, Qwen3, Mistral, and GPT-2 for the
loss and GELU), whose code they were checked against; other models keep their own code for those parts.
"""

from __future__ import annotations

import sys
import warnings
import torch
import torch.nn as nn

from cudaintosh.kernels.flash_attention import flash_attention, why_unsupported

NAME = "cudaintosh"
REPLACED = "attention -> blocked Metal attention (transformers attention backend)"

# Reports of the models switched by optimize(), by id of their config (shared by all attention layers of a model), so
# the attention function can record fallbacks in the right report.
_reports: dict[int, object] = {}
_warned: set[str] = set()


def is_transformers_model(model) -> bool:
    """True if `model` is a transformers PreTrainedModel (without importing transformers if it is not loaded)."""
    transformers = sys.modules.get("transformers")
    if transformers is None:
        return False
    return isinstance(model, transformers.PreTrainedModel)


def register() -> None:
    """Make attn_implementation="cudaintosh" available to every transformers model in this process."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register(NAME, attention_forward)
    AttentionMaskInterface.register(NAME, attention_mask)


# ---------------------------------------------------------------------------------------------------------------------
# The mask builder, called by the model once per forward pass (not once per layer).


def attention_mask(batch_size, q_length, kv_length, q_offset=0, kv_offset=0, mask_function=None, attention_mask=None,
                   **kwargs):
    """Build the mask for the cudaintosh attention: None, a (batch, kv_length) bool padding mask, or SDPA's mask.

    The first two mean "causal, aligned to the bottom-right corner, plus this padding", which is what the kernels
    implement. That holds when the model asks for the plain causal mask and the queries are the last q_length
    positions of the keys (no cache, or a growing cache); anything else falls back to SDPA's mask builder.
    """
    from transformers.masking_utils import causal_mask_function, prepare_padding_mask, sdpa_mask

    bottom_right = (isinstance(q_offset, int) and isinstance(kv_offset, int)
                    and q_offset + q_length == kv_offset + kv_length)
    if mask_function is causal_mask_function and bottom_right:
        padding = prepare_padding_mask(attention_mask, kv_length, kv_offset)
        if padding is not None:
            padding = padding[:, kv_offset:kv_offset + kv_length].bool()
            if bool(padding.all()):
                padding = None
        if padding is None and (q_length == kv_length or q_length == 1):
            return None
        if padding is None:
            # Queries in the middle of the keys with no padding: say so explicitly, because SDPA, if a layer falls
            # back to it, reads a missing mask as "causal from the top-left corner".
            padding = torch.ones(batch_size, kv_length, dtype=torch.bool, device=kwargs.get("device", "cpu"))
        return padding
    return sdpa_mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, q_offset=q_offset,
                     kv_offset=kv_offset, mask_function=mask_function, attention_mask=attention_mask, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# The attention function, called by every attention layer.


def attention_forward(module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                      attention_mask: torch.Tensor | None, dropout: float = 0.0, scaling: float | None = None,
                      is_causal: bool | None = None, **kwargs):
    """transformers attention function: (B, H, Tq, D) query, (B, Hkv, Tk, D) key/value -> ((B, Tq, H, D), None)."""
    reason = _why_fallback(module, query, key, value, attention_mask, dropout, is_causal, kwargs)
    if reason is not None:
        _note_fallback(module, reason)
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        return sdpa_attention_forward(module, query, key, value, _as_sdpa_mask(attention_mask, query, key),
                                      dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
    out = flash_attention(query, key, value, causal=True, key_mask=attention_mask, scale=scaling)
    # The kernel stores its output as (B, Tq, H, D), so this transpose is already contiguous: no copy.
    return out.transpose(1, 2), None


def _why_fallback(module, query, key, value, attention_mask, dropout, is_causal, kwargs) -> str | None:
    """None if the kernels can run this call, otherwise the reason (short, user-facing)."""
    if kwargs.get("output_attentions"):
        return "output_attentions=True needs the attention weights, which blocked attention never stores"
    if kwargs.get("sliding_window") is not None:
        return "sliding-window attention layers"
    if kwargs.get("softcap") is not None:
        return "attention logit soft-capping"
    if kwargs.get("s_aux") is not None or kwargs.get("sinks") is not None:
        return "attention sinks"
    if kwargs.get("position_bias") is not None:
        return "position bias added to the scores (ALiBi, T5-style relative attention)"
    if dropout and dropout > 0:
        return (f"attention dropout (p={dropout:g}) while training; set the model's attention dropout to 0 "
                "(for GPT-2, attn_pdrop=0.0) to use the kernels")
    causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    if not causal:
        return "non-causal attention (encoder or cross-attention)"
    reason = why_unsupported(query, key, value)
    if reason is not None:
        return reason
    if attention_mask is not None:
        if attention_mask.dim() != 2:
            return "a 4-d attention mask (custom mask or packed sequences)"
        if tuple(attention_mask.shape) != (query.size(0), key.size(2)):
            return "an attention mask whose shape does not match the keys"
    if key.size(2) < query.size(2):
        return "fewer keys than queries"
    return None


def _as_sdpa_mask(attention_mask, query, key):
    """Turn the 2-d padding mask from `attention_mask()` back into the 4-d boolean mask SDPA expects."""
    if attention_mask is None or attention_mask.dim() != 2:
        return attention_mask
    tq, tk = query.size(2), key.size(2)
    causal = torch.ones(tq, tk, dtype=torch.bool, device=query.device).tril(tk - tq)
    return causal.view(1, 1, tq, tk) & attention_mask.bool().view(attention_mask.size(0), 1, 1, tk)


def _note_fallback(module, reason: str) -> None:
    config = getattr(module, "config", None)
    report = _reports.get(id(config)) if config is not None else None
    if report is not None:
        report.fallbacks[reason] += 1
    if reason not in _warned:
        _warned.add(reason)
        warnings.warn(f"cudaintosh: attention falls back to SDPA for {reason}", stacklevel=3)


# ---------------------------------------------------------------------------------------------------------------------
# The fused loss: replaces lm_head + cross-entropy in the model's forward when labels are given.

LOSS = "lm_head + cross-entropy -> fused linear cross-entropy (logits never stored)"
# Causal LM classes whose forward is exactly: base model -> last hidden state -> lm_head -> self.loss_function.
# (Gemma's logit soft-capping or Cohere's logit scale, for example, would change that, so they are not listed.)
FUSED_LOSS_MODELS = {"LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "MistralForCausalLM",
                     "GPT2LMHeadModel"}
_LOSS_ONLY_KWARGS = ("num_items_in_batch", "ignore_index")


def _why_no_fused_loss(model) -> str | None:
    name = type(model).__name__
    if name not in FUSED_LOSS_MODELS:
        return f"{name} is not one of the models the fused loss knows ({', '.join(sorted(FUSED_LOSS_MODELS))})"
    head = model.get_output_embeddings()
    if not isinstance(head, nn.Linear):
        return "the output layer is not an nn.Linear"
    for attr in ("final_logit_softcapping", "logit_scale"):
        if getattr(model.config, attr, None) not in (None, 1.0):
            return f"config.{attr} is set"
    return None


def _install_fused_loss(model, report) -> None:
    """Replace model.forward (on this instance only) with one that computes the loss without the full logits.

    Only training-style calls are changed: labels given, gradients enabled, a supported device and dtype, and no
    positional arguments past input_ids. Everything else (generation, evaluation, return_dict=False, ...) runs the
    original forward. In the changed calls the output's `logits` is None: the logits are never built.
    """
    from cudaintosh.kernels.cross_entropy import linear_cross_entropy
    from cudaintosh.kernels.metal import supported

    original = model.forward
    base = getattr(model, model.base_model_prefix)
    head = model.get_output_embeddings()

    def forward(input_ids=None, *args, labels=None, logits_to_keep=0, **kwargs):
        reason = None
        if labels is None or not torch.is_grad_enabled():
            reason = ""  # not a training call: nothing to report
        elif args or kwargs.get("return_dict") is False or kwargs.get("shift_labels") is not None:
            reason = "positional arguments, return_dict=False or shift_labels in the call"
        elif not supported(head.weight):
            reason = f"lm_head weight on {head.weight.device.type} in {head.weight.dtype}"
        elif not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
            reason = "logits_to_keep is set"
        if reason is not None:
            if reason:
                report.fallbacks[f"loss: {reason}"] += 1
            return original(input_ids, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)

        loss_kwargs = {k: kwargs.pop(k) for k in _LOSS_ONLY_KWARGS if k in kwargs}
        outputs = base(input_ids=input_ids, **kwargs)
        hidden = outputs.last_hidden_state
        # transformers shifts inside the loss: the hidden state at position t predicts labels[t + 1].
        shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].to(hidden.device)
        loss = linear_cross_entropy(hidden, head.weight, shifted, bias=head.bias,
                                    ignore_index=loss_kwargs.get("ignore_index", -100),
                                    num_items=loss_kwargs.get("num_items_in_batch"))
        from transformers.modeling_outputs import CausalLMOutputWithPast

        fields = {"loss": loss, "logits": None, "hidden_states": getattr(outputs, "hidden_states", None),
                  "attentions": getattr(outputs, "attentions", None)}
        for cache_name in ("cache", "past_key_values"):  # renamed in transformers 5.x
            if cache_name in CausalLMOutputWithPast.__dataclass_fields__:
                fields[cache_name] = getattr(outputs, cache_name, None)
        return CausalLMOutputWithPast(**fields)

    forward.__wrapped__ = original
    model.forward = forward


# ---------------------------------------------------------------------------------------------------------------------
# RMSNorm, the MLP activation and RoPE: replaced per module (norms, MLPs) or per model file (RoPE).

NORM = "RMSNorm -> Metal RMSNorm"
SWIGLU = "MLP silu(gate) * up -> Metal SwiGLU"
GELU_TANH = "GELU tanh approximation (gelu_new) -> PyTorch's fused gelu(approximate='tanh')"
ROPE = "rotary embeddings (apply_rotary_pos_emb) -> Metal RoPE"
RMSNORM_CLASSES = {"LlamaRMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm", "MistralRMSNorm"}
SWIGLU_MLP_CLASSES = {"LlamaMLP", "Qwen2MLP", "Qwen3MLP", "MistralMLP"}
ROPE_ATTENTION_CLASSES = {"LlamaAttention", "Qwen2Attention", "Qwen3Attention", "MistralAttention"}


# The norms are switched by changing the module's class to a subclass whose forward runs the kernel, not by setting
# `module.forward` on the instance: transformers 5 marks its RMSNorm classes for Hugging Face "kernels"
# (@use_kernel_forward_from_hub), and every `model.train()` / `model.eval()` then resets those modules' forward by
# deleting the instance attribute, which silently undid an instance-level replacement. A class-level forward stays.
_NORM_SUBCLASSES: dict[type, type] = {}


def _norm_subclass(cls: type) -> type:
    """A subclass of an RMSNorm class with the same name, whose forward runs the Metal RMSNorm when it can."""
    from cudaintosh.kernels.metal import supported
    from cudaintosh.kernels.rmsnorm import rms_norm

    sub = _NORM_SUBCLASSES.get(cls)
    if sub is None:
        def forward(self, hidden_states):
            if supported(hidden_states) and hidden_states.dtype == self.weight.dtype:
                return rms_norm(hidden_states, self.weight, self.variance_epsilon)
            report = self.__dict__.get("_cudaintosh_report")
            if report is not None:
                report.fallbacks[f"RMSNorm: input {hidden_states.dtype} on {hidden_states.device.type}, weight "
                                 f"{self.weight.dtype}"] += 1
            return cls.forward(self, hidden_states)

        sub = type(cls.__name__, (cls,), {"forward": forward, "_cudaintosh": True, "__module__": cls.__module__,
                                          "__doc__": cls.__doc__})
        _NORM_SUBCLASSES[cls] = sub
    return sub


def _install_norms(model, report) -> int:
    count = 0
    for module in model.modules():
        if type(module).__name__ not in RMSNORM_CLASSES or getattr(type(module), "_cudaintosh", False):
            continue
        module.__class__ = _norm_subclass(type(module))
        module._cudaintosh_report = report
        count += 1
    return count


def _install_mlps(model, report) -> tuple[int, int]:
    """SwiGLU MLPs get the fused kernel; GPT-2's gelu_new gets PyTorch's single-kernel tanh GELU."""
    from cudaintosh.kernels.metal import supported
    from cudaintosh.kernels.swiglu import swiglu

    swiglus = gelus = 0
    for module in model.modules():
        name = type(module).__name__
        if name in SWIGLU_MLP_CLASSES and "forward" not in module.__dict__:
            act = getattr(module.config, "hidden_act", None)
            if act != "silu":
                report.skipped.append(f"MLP: activation {act!r}, the SwiGLU kernel is for silu")
                continue
            original = module.forward

            def forward(x, _m=module, _original=original):
                gate, up = _m.gate_proj(x), _m.up_proj(x)
                if supported(gate) and gate.dtype == up.dtype:
                    return _m.down_proj(swiglu(gate, up))
                report.fallbacks[f"SwiGLU: {gate.dtype} on {gate.device.type}"] += 1
                return _m.down_proj(_m.act_fn(gate) * up)

            module.forward = forward
            swiglus += 1
        elif name == "GPT2MLP" and type(getattr(module, "act", None)).__name__ == "NewGELUActivation":
            module.act = TanhGELU()
            gelus += 1
    return swiglus, gelus


class TanhGELU(nn.Module):
    """0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) as one PyTorch kernel instead of eight (GPT-2's gelu_new)."""

    def forward(self, x):
        return torch.nn.functional.gelu(x, approximate="tanh")


def _install_rope(model, report) -> int:
    """Swap apply_rotary_pos_emb in the model's own modeling file (e.g. modeling_llama) for the Metal RoPE.

    This affects every model of that architecture in the process, not only this one; calls the kernel cannot take
    (other devices or dtypes, unsqueeze_dim != 1) run the original function, so other models see the same results.
    """
    from cudaintosh.kernels.rope import apply_rope, why_unsupported

    modules = {sys.modules[type(m).__module__] for m in model.modules()
               if type(m).__name__ in ROPE_ATTENTION_CLASSES}
    for mod in modules:
        current = getattr(mod, "apply_rotary_pos_emb", None)
        if current is None or getattr(current, "_cudaintosh", False):
            continue
        original = current

        def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1, _original=original):
            if unsqueeze_dim == 1 and why_unsupported(q, k, cos, sin) is None:
                return apply_rope(q, k, cos, sin)
            for r in _reports.values():  # the report of whichever optimized model this call belongs to
                r.fallbacks["RoPE: " + (why_unsupported(q, k, cos, sin) or f"unsqueeze_dim={unsqueeze_dim}")] += 1
                break
            return _original(q, k, cos, sin, unsqueeze_dim)

        apply_rotary_pos_emb._cudaintosh = True
        apply_rotary_pos_emb.__wrapped__ = original
        mod.apply_rotary_pos_emb = apply_rotary_pos_emb
    return len(modules)


# ---------------------------------------------------------------------------------------------------------------------
# optimize() for transformers models.


# Head dims where the blocked attention is not faster than PyTorch's SDPA on an M2 (forward + backward, 0.89x to
# 1.02x at T = 512 to 4096 for head dim 128, against 1.8x to 2.2x for head dim 64). With attention="auto" these models
# keep SDPA; attention=True uses the kernels anyway (they never store the T x T matrix).
SDPA_HEAD_DIMS = {128}


def _head_dim(config) -> int | None:
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None and getattr(config, "num_attention_heads", None):
        head_dim = config.hidden_size // config.num_attention_heads
    if head_dim is None and getattr(config, "n_head", None):
        head_dim = config.n_embd // config.n_head
    return head_dim


def optimize(model: nn.Module, verbose: bool = True, attention: bool | str = "auto", loss: bool = True,
             norm: bool = True, mlp: bool = True, rope: bool = True):
    """Switch a transformers model to cudaintosh's kernels. Returns the same model; see cudaintosh.optimize.

    attention: "auto" (default) uses the blocked attention through transformers' attention interface where it is
        faster than SDPA (every supported head dim except 128); True uses it for any supported head dim; False never.
    loss: compute lm_head + cross-entropy with the fused linear cross-entropy when labels are given.
    norm, mlp, rope: RMSNorm, the SwiGLU (or GPT-2 tanh GELU) activation and rotary embeddings as fused kernels.
    """
    from cudaintosh.rewrite import Report

    report = Report()
    model._cudaintosh = report
    config = model.config
    changed = []

    if attention == "auto" and _head_dim(config) in SDPA_HEAD_DIMS:
        report.skipped.append(f"attention: head dim {_head_dim(config)}, where the kernels are not faster than SDPA "
                              "on the Macs measured; optimize(model, attention=True) uses them anyway (less memory)")
        attention = False
    if attention:
        why = _switch_attention(model, report)
        if why is None:
            changed.append(f"attn_implementation {report.previous_attn_implementation!r} -> {NAME!r}")
        else:
            report.skipped.append(f"attention: {why}")
    if loss:
        why = _why_no_fused_loss(model)
        if why is None:
            _install_fused_loss(model, report)
            report.replaced[(LOSS, "the output layer")] += 1
            changed.append("fused loss")
        else:
            report.skipped.append(f"loss: {why}")
    if norm and (n := _install_norms(model, report)):
        report.replaced[(NORM, f"{n} norms")] += 1
        changed.append("RMSNorm")
    if mlp:
        n_swiglu, n_gelu = _install_mlps(model, report)
        if n_swiglu:
            report.replaced[(SWIGLU, f"{n_swiglu} MLPs")] += 1
            changed.append("SwiGLU")
        if n_gelu:
            report.replaced[(GELU_TANH, f"{n_gelu} MLPs")] += 1
            changed.append("GELU")
    if rope and _install_rope(model, report):
        report.replaced[(ROPE, "all layers")] += 1
        changed.append("RoPE")

    if not changed:
        return _unchanged(model, report, "model unchanged")
    report.notes.extend(_static_notes(model) if attention else [])
    report.status = f"active ({', '.join(changed)})"
    for sub in model.modules():  # every config a layer may point to, so fallbacks land in this report
        if getattr(sub, "config", None) is not None:
            _reports[id(sub.config)] = report
    if verbose:
        print(report)
    return model


def _switch_attention(model, report) -> str | None:
    """Set attn_implementation to cudaintosh. Returns None on success, else why it was not possible."""
    try:
        from transformers import AttentionInterface  # noqa: F401
        from transformers.masking_utils import AttentionMaskInterface  # noqa: F401
    except ImportError:
        return "this transformers version has no AttentionMaskInterface (tested with transformers 5.x)"
    if not getattr(model, "_supports_attention_backend", False) or not model._can_set_attn_implementation():
        return f"{type(model).__name__} does not take custom attention functions (no AttentionInterface)"
    config = model.config
    previous = config._attn_implementation
    register()
    model.set_attn_implementation(NAME)
    if config._attn_implementation != NAME:
        return f"transformers kept attn_implementation={previous!r}"
    report.previous_attn_implementation = previous
    layers = getattr(config, "num_hidden_layers", None) or getattr(config, "n_layer", None)
    report.replaced[(REPLACED, f"{layers} layers" if layers else "all layers")] += 1
    return None


def _unchanged(model, report, status: str):
    report.status = status
    warnings.warn(str(report), stacklevel=3)
    return model


def _static_notes(model) -> list[str]:
    """Things visible in the config that will make some layers fall back to SDPA, said up front."""
    config, notes = model.config, []
    param = next(model.parameters(), None)
    if param is not None and param.device.type != "mps":
        notes.append(f"the model is on {param.device.type}; move it to mps, or every layer falls back to SDPA")
    layer_types = getattr(config, "layer_types", None) or []
    sliding = sum(t != "full_attention" for t in layer_types)
    if sliding or (getattr(config, "use_sliding_window", False) and getattr(config, "sliding_window", None)):
        notes.append(f"{sliding or 'some'} sliding-window or local attention layers stay on SDPA")
    if getattr(config, "add_cross_attention", False) or getattr(config, "is_encoder_decoder", False):
        notes.append("cross-attention and encoder layers stay on SDPA")
    if not getattr(config, "is_causal", True):
        notes.append("the model is not causal; its attention stays on SDPA")
    for name in ("attn_pdrop", "attention_dropout", "attention_probs_dropout_prob"):
        p = getattr(config, name, 0.0) or 0.0
        if p > 0:
            notes.append(f"{name}={p:g}: in training mode attention falls back to SDPA (set it to 0.0 to train with "
                         "the kernels; eval mode is not affected)")
    head_dim = _head_dim(config)
    from cudaintosh.kernels.flash_attention import HEAD_DIMS

    if head_dim is not None and head_dim not in HEAD_DIMS:
        notes.append(f"head dim {head_dim} is not one the kernels are compiled for {HEAD_DIMS}; attention stays on SDPA")
    return notes
