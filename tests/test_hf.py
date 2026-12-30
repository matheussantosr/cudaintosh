"""cudaintosh.optimize on Hugging Face transformers models.

The fast tests build tiny, randomly initialised models from a config (no download). The tests on real checkpoints
(GPT-2 small, SmolLM2-135M, Qwen2.5-0.5B, about 1.8 GB of downloads) run only with CUDAINTOSH_HF_MODELS=1:

    CUDAINTOSH_HF_MODELS=1 python -m pytest tests/test_hf.py -v
"""

import os
import warnings

import pytest
import torch

transformers = pytest.importorskip("transformers")

import cudaintosh  # noqa: E402
from cudaintosh import hf  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")


def tiny(kind: str, **overrides):
    """A 2-layer model of the given architecture with head dim 64, on mps, in float32, without dropout."""
    torch.manual_seed(0)
    if kind == "gpt2":
        cfg = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=128, vocab_size=300, n_positions=256,
                                      attn_pdrop=0.0, resid_pdrop=0.0, embd_pdrop=0.0)
    elif kind == "llama":
        cfg = transformers.LlamaConfig(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                       hidden_size=256, intermediate_size=512, vocab_size=300)
    elif kind == "qwen2":
        cfg = transformers.Qwen2Config(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
                                       hidden_size=256, intermediate_size=512, vocab_size=300)
    else:
        raise ValueError(kind)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    cfg._attn_implementation = "sdpa"
    return transformers.AutoModelForCausalLM.from_config(cfg).to("mps")


def batch(vocab: int, B: int = 3, T: int = 70, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, T), generator=g).to("mps")
    mask = torch.ones(B, T, dtype=torch.long, device="mps")
    mask[1, T - 25:] = 0  # right padding
    mask[2, :20] = 0  # left padding
    return ids, mask


def loss_logits_grads(model, ids, mask):
    labels = ids.masked_fill(mask == 0, -100) if mask is not None else ids
    out = model(input_ids=ids, attention_mask=mask, labels=labels)
    grads = torch.autograd.grad(out.loss, [p for p in model.parameters()], allow_unused=True)
    logits = out.logits
    if logits is None:  # the fused loss never builds the logits; get them from a call without labels
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
    return out.loss.detach(), logits.detach(), grads


def assert_same_training_step(model, ids, mask, rtol=1e-4, atol=1e-4):
    """Run the model with SDPA, switch it to cudaintosh, run again: same loss, logits (real tokens) and gradients."""
    ref = loss_logits_grads(model, ids, mask)
    cudaintosh.optimize(model, verbose=False)
    assert model.config._attn_implementation == "cudaintosh"
    got = loss_logits_grads(model, ids, mask)
    torch.testing.assert_close(got[0], ref[0], rtol=rtol, atol=atol)
    keep = (mask if mask is not None else torch.ones_like(ids)).bool()
    torch.testing.assert_close(got[1][keep], ref[1][keep], rtol=rtol, atol=atol)
    for g, r in zip(got[2], ref[2]):
        if r is None:
            continue
        # Compare relative to the size of the whole gradient: some (like a key bias) are exactly 0 in theory and
        # tiny noise in practice, which an elementwise relative tolerance would flag.
        err = (g - r).norm() / r.norm().clamp_min(1e-6)
        assert err < 1e-3 or (g - r).abs().max() < atol, f"gradient differs: relative error {err:.2e}"


@pytest.mark.parametrize("kind", ["gpt2", "llama", "qwen2"])
@pytest.mark.parametrize("padded", [False, True])
def test_tiny_models_match_sdpa(kind, padded):
    model = tiny(kind).train()
    ids, mask = batch(model.config.vocab_size)
    assert_same_training_step(model, ids, mask if padded else None)
    rep = cudaintosh.report(model)
    assert rep.status.startswith("active")
    assert not rep.fallbacks, rep.fallbacks  # every layer ran the kernels


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tiny_llama_low_precision(dtype):
    model = tiny("llama").to(dtype).train()
    ids, mask = batch(model.config.vocab_size)
    ref = loss_logits_grads(model, ids, mask)
    cudaintosh.optimize(model, verbose=False)
    got = loss_logits_grads(model, ids, mask)
    torch.testing.assert_close(got[0].float(), ref[0].float(), rtol=2e-2, atol=2e-2)
    assert not cudaintosh.report(model).fallbacks


def test_generate_with_cache_matches():
    model = tiny("llama").eval()
    ids = torch.randint(0, 300, (2, 12), generator=torch.Generator().manual_seed(2)).to("mps")
    mask = torch.ones_like(ids)
    mask[1, :4] = 0  # left padding, as for batched generation
    kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=0)
    ref = model.generate(input_ids=ids, attention_mask=mask, **kw)
    cudaintosh.optimize(model, verbose=False)
    got = model.generate(input_ids=ids, attention_mask=mask, **kw)
    assert torch.equal(got, ref)
    assert not cudaintosh.report(model).fallbacks


def test_sliding_window_layers_fall_back_and_still_match():
    model = tiny("qwen2", use_sliding_window=True, sliding_window=16, max_window_layers=1,
                 layer_types=["full_attention", "sliding_attention"]).train()
    ids, mask = batch(model.config.vocab_size, T=40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_same_training_step(model, ids, None)
    rep = cudaintosh.report(model)
    assert any("sliding" in reason for reason in rep.fallbacks)
    assert any("sliding" in note for note in rep.notes)


def test_attention_dropout_in_training_falls_back_with_a_reason():
    model = tiny("gpt2", attn_pdrop=0.1).train()
    with pytest.warns(UserWarning, match="dropout"):
        cudaintosh.optimize(model, verbose=False)
        ids, _ = batch(model.config.vocab_size)
        model(input_ids=ids)
    rep = cudaintosh.report(model)
    assert any("dropout" in reason for reason in rep.fallbacks)
    model.eval()  # no dropout in eval mode: the kernels run
    rep.fallbacks.clear()
    model(input_ids=ids)
    assert not rep.fallbacks


def test_model_on_the_cpu_is_switched_but_falls_back():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(num_hidden_layers=1, num_attention_heads=2, hidden_size=128,
                                   intermediate_size=256, vocab_size=100)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    ids = torch.randint(0, 100, (1, 10))
    ref = model(input_ids=ids).logits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cudaintosh.optimize(model, verbose=False)
        out = model(input_ids=ids).logits
    torch.testing.assert_close(out, ref)
    rep = cudaintosh.report(model)
    assert any("cpu" in note for note in rep.notes)
    assert any("mps" in reason for reason in rep.fallbacks)


def test_attn_implementation_by_name():
    hf.register()
    model = tiny("llama")
    model.set_attn_implementation("cudaintosh")
    assert model.config._attn_implementation == "cudaintosh"
    ids, mask = batch(300)
    assert torch.isfinite(model(input_ids=ids, attention_mask=mask).logits).all()


def test_report_mentions_the_switch():
    model = tiny("gpt2")
    cudaintosh.optimize(model, verbose=False)
    text = str(cudaintosh.report(model))
    assert "blocked Metal attention" in text and "2 layers" in text and "'sdpa' -> 'cudaintosh'" in text


@pytest.mark.parametrize("kind", ["gpt2", "llama", "qwen2"])
def test_fused_loss_is_used_in_training_calls_only(kind):
    model = tiny(kind).train()
    ids, mask = batch(model.config.vocab_size)
    cudaintosh.optimize(model, verbose=False)
    assert any(pattern == hf.LOSS for pattern, _ in cudaintosh.report(model).replaced)
    out = model(input_ids=ids, attention_mask=mask, labels=ids)
    assert out.logits is None and torch.isfinite(out.loss)  # the logits were never built
    with torch.no_grad():  # evaluation: the original forward, with logits
        out = model(input_ids=ids, attention_mask=mask, labels=ids)
    assert out.logits is not None and out.logits.shape[:2] == ids.shape


def test_fused_loss_num_items_in_batch():
    model = tiny("llama").train()
    ids, mask = batch(model.config.vocab_size)
    labels = ids.masked_fill(mask == 0, -100)
    n = torch.tensor(97, device="mps")
    ref = model(input_ids=ids, attention_mask=mask, labels=labels, num_items_in_batch=n).loss
    cudaintosh.optimize(model, verbose=False)
    got = model(input_ids=ids, attention_mask=mask, labels=labels, num_items_in_batch=n)
    assert got.logits is None
    torch.testing.assert_close(got.loss, ref, rtol=1e-5, atol=1e-5)


def test_loss_false_keeps_the_logits():
    model = tiny("llama").train()
    ids, _ = batch(model.config.vocab_size)
    cudaintosh.optimize(model, verbose=False, loss=False)
    assert model(input_ids=ids, labels=ids).logits is not None


def test_head_dim_128_keeps_sdpa_unless_asked():
    model = tiny("llama", head_dim=128)
    cudaintosh.optimize(model, verbose=False)
    assert model.config._attn_implementation == "sdpa"
    assert any("head dim 128" in s for s in cudaintosh.report(model).skipped)
    model = tiny("llama", head_dim=128)
    cudaintosh.optimize(model, verbose=False, attention=True)
    assert model.config._attn_implementation == "cudaintosh"


# ---------------------------------------------------------------------------------------------------------------------
# Real checkpoints (downloads), only with CUDAINTOSH_HF_MODELS=1.

REAL = ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"]


@pytest.mark.skipif(os.environ.get("CUDAINTOSH_HF_MODELS") != "1", reason="set CUDAINTOSH_HF_MODELS=1 (downloads ~1.8 GB)")
@pytest.mark.parametrize("name", REAL)
def test_real_models_match_sdpa(name):
    overrides = {"attn_pdrop": 0.0, "resid_pdrop": 0.0, "embd_pdrop": 0.0} if "gpt2" in name else {}
    model = transformers.AutoModelForCausalLM.from_pretrained(name, attn_implementation="sdpa", dtype=torch.float32,
                                                              **overrides).to("mps").train()
    ids, mask = batch(model.config.vocab_size, B=3, T=160)
    assert_same_training_step(model, ids, mask, rtol=1e-3, atol=1e-3)
    assert not cudaintosh.report(model).fallbacks


@pytest.mark.parametrize("kind", ["llama", "qwen2"])
def test_norms_stay_switched_after_train_and_eval(kind):
    """transformers resets the forward of its hub-kernel layers (RMSNorm) on model.train() / model.eval()."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Ops(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.names = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.names.add(func._schema.name)
            return func(*args, **(kwargs or {}))

    model = tiny(kind)
    cudaintosh.optimize(model, verbose=False)
    model.eval()
    model.train()
    norm = model.model.norm
    x = torch.randn(2, 5, norm.weight.numel(), device="mps")
    with Ops() as ops:
        y = norm(x)
    assert "aten::rsqrt" not in ops.names  # the PyTorch RMSNorm would call rsqrt; the kernel launches no aten math
    from cudaintosh.kernels.rmsnorm import rms_norm_reference

    torch.testing.assert_close(y, rms_norm_reference(x, norm.weight, norm.variance_epsilon), rtol=1e-5, atol=1e-5)
    assert type(norm).__name__ == f"{kind.capitalize()}RMSNorm"
    cudaintosh.optimize(model, verbose=False)  # optimizing again does not stack subclasses
    assert type(norm).__mro__[1].__name__ == type(norm).__name__ and not getattr(type(norm).__mro__[1], "_cudaintosh",
                                                                                False)
