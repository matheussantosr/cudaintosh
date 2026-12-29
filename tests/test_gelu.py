import pytest
import torch
import torch.nn.functional as F

from cudintosh.kernels import gelu

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")

SHAPES = [(1,), (3,), (7, 5), (32, 256, 1536), (1000003,)]


@pytest.mark.parametrize("shape", SHAPES)
def test_forward_matches_torch_float32(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device="mps") * 4
    torch.testing.assert_close(gelu(x), F.gelu(x), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", SHAPES)
def test_backward_matches_torch_float32(shape):
    torch.manual_seed(1)
    x = (torch.randn(shape, device="mps") * 4).requires_grad_()
    g = torch.randn(shape, device="mps")
    (ours,) = torch.autograd.grad(gelu(x), x, g)
    (ref,) = torch.autograd.grad(F.gelu(x), x, g)
    torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision(dtype):
    torch.manual_seed(2)
    x = (torch.randn(4096, device="mps") * 3).to(dtype).requires_grad_()
    g = torch.randn(4096, device="mps").to(dtype)
    out = gelu(x)
    (dx,) = torch.autograd.grad(out, x, g)
    xr = x.detach().float().requires_grad_()
    ref = F.gelu(xr)
    (dref,) = torch.autograd.grad(ref, xr, g.float())
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dx.float(), dref, rtol=1e-2, atol=1e-2)


def test_extremes():
    x = torch.tensor([-1e4, -50.0, -10.0, -0.0, 0.0, 1e-8, 10.0, 50.0, 1e4], device="mps")
    torch.testing.assert_close(gelu(x), F.gelu(x))


def test_non_contiguous_input():
    x = torch.randn(64, 128, device="mps").t()
    torch.testing.assert_close(gelu(x), F.gelu(x))


def test_gradcheck_float64_style_on_cpu_reference():
    # mps has no float64, so compare a finite-difference estimate in float32 at a few points instead.
    x = torch.linspace(-6, 6, 97, device="mps").requires_grad_()
    (dx,) = torch.autograd.grad(gelu(x).sum(), x)
    eps = 1e-2
    with torch.no_grad():
        fd = (gelu(x + eps) - gelu(x - eps)) / (2 * eps)
    torch.testing.assert_close(dx, fd, rtol=1e-3, atol=1e-3)
