import math
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import cudaintosh
from cudaintosh.config import preset
from cudaintosh.models.torch_gpt import GPT

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")


def tiny_gpt(seed=0):
    torch.manual_seed(seed)
    return GPT(preset("tiny", vocab_size=65, block_size=64, n_layer=2)).to("mps")


def tokens(T=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 65, (4, T), generator=g).to("mps")


def loss_and_grads(model, x):
    _, loss = model(x, x)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return loss, grads


def test_gpt_with_handwritten_attention_matches_plain_pytorch():
    plain, fast = tiny_gpt(), cudaintosh.optimize(tiny_gpt(), verbose=False)
    x = tokens()
    loss_ref, grads_ref = loss_and_grads(plain, x)
    loss, grads = loss_and_grads(fast, x)
    torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-5)
    for g, gr in zip(grads, grads_ref):
        torch.testing.assert_close(g, gr, rtol=1e-4, atol=1e-5)
    rep = cudaintosh.report(fast)
    assert rep.status == "active"
    patterns = {p for p, _ in rep.replaced}
    assert patterns == {cudaintosh.rewrite.ATTENTION_SOFTMAX, cudaintosh.rewrite.GELU}
    assert len(rep.replaced) == 4  # 2 layers x (attention softmax + GELU)
    assert "forward" in fast.__dict__


def test_shorter_sequence_after_the_first_call_still_matches():
    plain, fast = tiny_gpt(), cudaintosh.optimize(tiny_gpt(), verbose=False)
    for T in (64, 17, 40):
        x = tokens(T, seed=T)
        torch.testing.assert_close(fast(x)[0], plain(x)[0], rtol=1e-5, atol=1e-5)


def test_state_dict_is_unchanged():
    model = tiny_gpt()
    keys = list(model.state_dict())
    cudaintosh.optimize(model, verbose=False)
    model(tokens())
    assert list(model.state_dict()) == keys


class NanoGPTAttention(nn.Module):
    """The attention of nanoGPT: a 4-d `bias` buffer and the `== 0` mask, or SDPA."""

    def __init__(self, C=64, H=4, T=32, sdpa=False):
        super().__init__()
        self.H, self.sdpa = H, sdpa
        self.c_attn = nn.Linear(C, 3 * C)
        self.c_proj = nn.Linear(C, C)
        self.register_buffer("bias", torch.tril(torch.ones(T, T)).view(1, 1, T, T))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.H, C // self.H).transpose(1, 2) for t in (q, k, v))
        if self.sdpa:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


@pytest.mark.parametrize("sdpa", [False, True])
def test_nanogpt_style_attention(sdpa):
    torch.manual_seed(0)
    plain = NanoGPTAttention(sdpa=sdpa).to("mps")
    fast = cudaintosh.optimize(NanoGPTAttention(sdpa=sdpa).to("mps"), verbose=False)
    fast.load_state_dict(plain.state_dict())
    x = torch.randn(3, 32, 64, device="mps", requires_grad=True)
    out, ref = fast(x), plain(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    g = torch.randn_like(out)
    torch.testing.assert_close(torch.autograd.grad(out, x, g)[0], torch.autograd.grad(ref, x, g)[0],
                               rtol=1e-4, atol=1e-5)
    expected = cudaintosh.rewrite.SDPA if sdpa else cudaintosh.rewrite.ATTENTION_SOFTMAX
    assert [p for p, _ in cudaintosh.report(fast).replaced] == [expected]


def test_mask_that_is_not_causal_falls_back_to_pytorch():
    # Same code shape as causal attention, but the buffer is a sliding window: the rewrite must notice at run time.
    torch.manual_seed(0)
    plain = NanoGPTAttention().to("mps")
    window = torch.tril(torch.ones(32, 32)) - torch.tril(torch.ones(32, 32), diagonal=-4)
    plain.bias.copy_(window.view(1, 1, 32, 32))
    fast = cudaintosh.optimize(NanoGPTAttention().to("mps"), verbose=False)
    fast.load_state_dict(plain.state_dict(), strict=False)
    fast.bias.copy_(plain.bias)
    x = torch.randn(2, 32, 64, device="mps")
    torch.testing.assert_close(fast(x), plain(x), rtol=1e-5, atol=1e-6)


def test_mask_from_an_input_is_not_rewritten():
    class PaddedAttention(nn.Module):
        def forward(self, scores, pad):
            return F.softmax(scores.masked_fill(pad, float("-inf")), dim=-1)

    model = PaddedAttention()
    s = torch.randn(2, 2, 8, 8, device="mps")
    pad = torch.zeros(2, 1, 1, 8, dtype=torch.bool, device="mps")
    pad[..., -2:] = True
    with pytest.warns(UserWarning, match="model unchanged"):
        cudaintosh.optimize(model, verbose=False)(s, pad)
    assert "padding mask" in str(cudaintosh.report(model))


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


def test_model_without_supported_patterns_is_left_unchanged():
    torch.manual_seed(0)
    model = SmallMLP().to("mps")
    x = torch.randn(8, 16, device="mps")
    ref = model(x)
    with pytest.warns(UserWarning, match="no supported pattern"):
        out = cudaintosh.optimize(model)(x)
    torch.testing.assert_close(out, ref)
    assert "forward" not in model.__dict__  # the wrapper removed itself
    assert cudaintosh.report(model).status.startswith("model unchanged")
    torch.testing.assert_close(model(x), ref)


def test_model_on_the_cpu_is_left_unchanged():
    torch.manual_seed(0)
    model = GPT(preset("tiny", vocab_size=65, block_size=16, n_layer=1))
    x = torch.randint(0, 65, (2, 16))
    ref = model(x)[0]
    with pytest.warns(UserWarning, match="model unchanged"):
        out = cudaintosh.optimize(model)(x)[0]
    torch.testing.assert_close(out, ref)
    assert "forward" not in model.__dict__


def test_untraceable_model_is_left_unchanged():
    class Untraceable(nn.Module):
        def forward(self, x):
            return torch.from_numpy(x.cpu().numpy().copy()).to(x.device).softmax(-1)

    model = Untraceable()
    x = torch.randn(4, 4, device="mps")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = cudaintosh.optimize(model, verbose=False)(x)
    torch.testing.assert_close(out, x.softmax(-1))
    assert "forward" not in model.__dict__


def test_options_turn_patterns_off():
    model = cudaintosh.optimize(tiny_gpt(), gelu=False, verbose=False)
    model(tokens())
    assert {p for p, _ in cudaintosh.report(model).replaced} == {cudaintosh.rewrite.ATTENTION_SOFTMAX}
