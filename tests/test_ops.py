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
