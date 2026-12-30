import pytest
import torch
import torch.nn.functional as F

import cudaintosh.ops as cops

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")


@needs_mps
@pytest.mark.parametrize("shape", [(2, 3, 16, 8), (4, 6, 256, 64), (1, 2, 33, 16)])
def test_causal_attention_matches_sdpa(shape):
    torch.manual_seed(0)
    q, k, v = (torch.randn(shape, device="mps", requires_grad=True) for _ in range(3))
    g = torch.randn(shape, device="mps")
    ours = cops.causal_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-5)
    for a, b in zip(torch.autograd.grad(ours, (q, k, v), g), torch.autograd.grad(ref, (q, k, v), g)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_cpu_falls_back_to_pytorch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 2, 10, 4, requires_grad=True) for _ in range(3))
    out = cops.causal_attention(q, k, v)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True))
    out.sum().backward()
    x = torch.randn(100)
    torch.testing.assert_close(cops.gelu(x), F.gelu(x))


@needs_mps
def test_float64_falls_back():
    # mps has no float64, but float64 on the CPU must still work through the same call.
    s = torch.randn(1, 1, 8, 8, dtype=torch.float64)
    p = cops.causal_softmax(s, 0.5)
    assert p.dtype == torch.float64
    torch.testing.assert_close(p.sum(-1), torch.ones(1, 1, 8, dtype=torch.float64))


def test_more_queries_than_keys_is_an_error():
    with pytest.raises(ValueError):
        cops.causal_softmax(torch.randn(1, 1, 8, 4))


@needs_mps
def test_gelu_on_mps_uses_the_kernel_and_matches():
    x = torch.randn(1000, device="mps", requires_grad=True)
    out = cops.gelu(x)
    assert out.grad_fn is not None and "GELUFunction" in type(out.grad_fn).__name__
    torch.testing.assert_close(out, F.gelu(x))


def test_new_ops_fall_back_on_the_cpu():
    torch.manual_seed(0)
    x = torch.randn(6, 8, requires_grad=True)
    w = torch.randn(20, 8, requires_grad=True)
    y = torch.randint(0, 20, (6,))
    torch.testing.assert_close(cops.linear_cross_entropy(x, w, y), F.cross_entropy(x @ w.t(), y))
    nw = torch.ones(8)
    torch.testing.assert_close(cops.rms_norm(x, nw, 1e-6), x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
    torch.testing.assert_close(cops.swiglu(x, x), F.silu(x) * x)
    q, k = torch.randn(1, 2, 5, 4), torch.randn(1, 1, 5, 4)
    cos, sin = torch.ones(1, 5, 4), torch.zeros(1, 5, 4)
    qe, ke = cops.apply_rope(q, k, cos, sin)
    torch.testing.assert_close(qe, q)
    torch.testing.assert_close(ke, k)


@needs_mps
def test_new_ops_on_mps_match_the_cpu_fallback():
    torch.manual_seed(1)
    x, w, y = torch.randn(6, 8), torch.randn(20, 8), torch.randint(0, 20, (6,))
    torch.testing.assert_close(cops.linear_cross_entropy(x.to("mps"), w.to("mps"), y.to("mps")).cpu(),
                               cops.linear_cross_entropy(x, w, y), rtol=1e-5, atol=1e-5)
    nw = torch.randn(8)
    torch.testing.assert_close(cops.rms_norm(x.to("mps"), nw.to("mps")).cpu(), cops.rms_norm(x, nw),
                               rtol=1e-5, atol=1e-5)
