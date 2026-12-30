import math

import pytest
import torch

from cudaintosh.kernels.softmax import causal_softmax, causal_softmax_reference

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")

# (batch, heads, Tq, Tk): the small GPT's shape, odd sizes, rows shorter than a SIMD group, Tk > Tq.
SHAPES = [
    (32, 6, 256, 256), (2, 3, 7, 7), (1, 1, 1, 1), (3, 2, 33, 33), (2, 4, 100, 100), (2, 2, 5, 12), (1, 1, 1000, 1000),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_forward(shape):
    torch.manual_seed(0)
    s = torch.randn(shape, device="mps") * 3
    scale = 1 / math.sqrt(64)
    torch.testing.assert_close(causal_softmax(s, scale), causal_softmax_reference(s, scale), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", SHAPES)
def test_backward(shape):
    torch.manual_seed(1)
    s = (torch.randn(shape, device="mps") * 3).requires_grad_()
    g = torch.randn(shape, device="mps")
    scale = 0.125
    (ours,) = torch.autograd.grad(causal_softmax(s, scale), s, g)
    (ref,) = torch.autograd.grad(causal_softmax_reference(s, scale), s, g)
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-6)


def test_rows_sum_to_one_and_mask_is_zero():
    s = torch.randn(2, 2, 64, 64, device="mps") * 10
    p = causal_softmax(s, 1.0)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 2, 64, device="mps"))
    assert (p.triu(diagonal=1) == 0).all()


def test_large_values_are_stable():
    s = torch.randn(1, 1, 64, 64, device="mps") * 1e4
    p = causal_softmax(s, 1.0)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p, causal_softmax_reference(s, 1.0))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision(dtype):
    torch.manual_seed(2)
    s = (torch.randn(4, 2, 64, 64, device="mps") * 2).to(dtype).requires_grad_()
    g = torch.randn(4, 2, 64, 64, device="mps").to(dtype)
    p = causal_softmax(s, 0.5)
    (ds,) = torch.autograd.grad(p, s, g)
    sr = s.detach().float().requires_grad_()
    pr = causal_softmax_reference(sr, 0.5)
    (dsr,) = torch.autograd.grad(pr, sr, g.float())
    torch.testing.assert_close(p.float(), pr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(ds.float(), dsr, rtol=2e-2, atol=2e-2)
