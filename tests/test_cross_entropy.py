import pytest
import torch

from cudaintosh.kernels.cross_entropy import (linear_cross_entropy, linear_cross_entropy_reference, split_k_mm)

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")


def make(n, d, v, dtype, bias=False, ignore_every=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g).to("mps", dtype).requires_grad_()
    w = (torch.randn(v, d, generator=g) * 0.1).to("mps", dtype).requires_grad_()
    b = torch.randn(v, generator=g).to("mps", dtype).requires_grad_() if bias else None
    y = torch.randint(0, v, (n,), generator=g)
    if ignore_every:
        y[::ignore_every] = -100
    return x, w, b, y.to("mps")


def grads(loss, tensors):
    return torch.autograd.grad(loss, [t for t in tensors if t is not None])


# (tokens, hidden, vocab, rows per chunk): one chunk, several chunks with a ragged last one, a vocabulary that is not
# a multiple of the 256 threads of a row, one longer than SPLIT_K (split matmul), and a single token.
SHAPES = [(64, 32, 300, None), (300, 64, 1000, 128), (257, 48, 5003, 64), (130, 64, 9000, 64), (1, 16, 50, None)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("bias", [False, True])
def test_matches_pytorch_float32(shape, bias):
    n, d, v, rows = shape
    x, w, b, y = make(n, d, v, torch.float32, bias=bias, ignore_every=7 if n > 7 else 0)
    ours = linear_cross_entropy(x, w, y, bias=b, rows_per_chunk=rows)
    # The reference runs on the CPU: on GitHub's virtual Mac runners, mps F.linear(x, w, bias) drops the bias.
    xc, wc, bc = (t.detach().cpu().requires_grad_() if t is not None else None for t in (x, w, b))
    ref = linear_cross_entropy_reference(xc, wc, y.cpu(), bias=bc)
    torch.testing.assert_close(ours.cpu(), ref, rtol=1e-5, atol=1e-5)
    for g, r in zip(grads(ours, (x, w, b)), grads(ref, (xc, wc, bc))):
        torch.testing.assert_close(g.cpu(), r, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision(dtype):
    x, w, _, y = make(200, 64, 3000, dtype, ignore_every=5)
    ours = linear_cross_entropy(x, w, y, rows_per_chunk=64)
    ref = linear_cross_entropy_reference(x, w, y)
    torch.testing.assert_close(ours, ref, rtol=1e-2, atol=1e-2)
    for g, r in zip(grads(ours, (x, w)), grads(ref, (x, w))):
        err = (g.float() - r.float()).norm() / r.float().norm()
        assert err < 2e-2, f"relative gradient error {err:.2e}"


def test_num_items_and_batch_shape():
    """transformers passes (batch, T) labels and, with gradient accumulation, num_items_in_batch."""
    x, w, _, y = make(2 * 40, 32, 500, torch.float32, ignore_every=3)
    x3, y2 = x.view(2, 40, 32), y.view(2, 40)
    ours = linear_cross_entropy(x3, w, y2, num_items=torch.tensor(123))
    ref = linear_cross_entropy_reference(x3, w, y2, num_items=123)
    torch.testing.assert_close(ours, ref)
    for g, r in zip(grads(ours, (x, w)), grads(ref, (x, w))):
        torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-6)


def test_upstream_gradient_is_applied():
    x, w, _, y = make(50, 32, 400, torch.float32)
    (gx,) = torch.autograd.grad(linear_cross_entropy(x, w, y) * 3.0, x)
    (rx,) = torch.autograd.grad(linear_cross_entropy_reference(x, w, y) * 3.0, x)
    torch.testing.assert_close(gx, rx, rtol=1e-4, atol=1e-6)


def test_extreme_logits_are_stable():
    x, w, _, y = make(32, 16, 200, torch.float32)
    with torch.no_grad():
        w.mul_(1e3)
    ours = linear_cross_entropy(x, w, y)
    assert torch.isfinite(ours)
    torch.testing.assert_close(ours, linear_cross_entropy_reference(x, w, y), rtol=1e-5, atol=1e-3)


def test_split_k_mm():
    a = torch.randn(70, 10000, device="mps")
    b = torch.randn(10000, 33, device="mps")
    torch.testing.assert_close(split_k_mm(a, b, split=4096), a @ b, rtol=1e-4, atol=1e-3)
