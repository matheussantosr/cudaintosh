"""RMSNorm, SwiGLU and RoPE kernels against the PyTorch code transformers uses, values and gradients."""

import pytest
import torch

from cudaintosh.kernels.rmsnorm import rms_norm, rms_norm_reference
from cudaintosh.kernels.rope import apply_rope, apply_rope_reference
from cudaintosh.kernels.swiglu import swiglu, swiglu_reference

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")

TOL = {torch.float32: dict(rtol=1e-5, atol=1e-5), torch.float16: dict(rtol=2e-2, atol=2e-2),
       torch.bfloat16: dict(rtol=3e-2, atol=3e-2)}
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def close_grads(got, ref, dtype):
    for g, r in zip(got, ref):
        if dtype == torch.float32:
            torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-5)
        else:
            err = (g.float() - r.float()).norm() / r.float().norm().clamp_min(1e-6)
            assert err < 2e-2, f"relative gradient error {err:.2e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(3, 70, 576), (1, 1, 64), (5, 33), (2, 128, 1000)])
def test_rmsnorm(shape, dtype):
    torch.manual_seed(0)
    x = (torch.randn(shape, device="mps") * 2).to(dtype).requires_grad_()
    w = (1 + 0.1 * torch.randn(shape[-1], device="mps")).to(dtype).requires_grad_()
    g = torch.randn(shape, device="mps").to(dtype)
    y, r = rms_norm(x, w, 1e-5), rms_norm_reference(x, w, 1e-5)
    torch.testing.assert_close(y, r, **TOL[dtype])
    close_grads(torch.autograd.grad(y, (x, w), g), torch.autograd.grad(r, (x, w), g), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(3, 70, 1536), (1,), (7, 5), (1000003,)])
def test_swiglu(shape, dtype):
    torch.manual_seed(1)
    gate = (torch.randn(shape, device="mps") * 3).to(dtype).requires_grad_()
    up = torch.randn(shape, device="mps").to(dtype).requires_grad_()
    g = torch.randn(shape, device="mps").to(dtype)
    y, r = swiglu(gate, up), swiglu_reference(gate, up)
    torch.testing.assert_close(y, r, **TOL[dtype])
    close_grads(torch.autograd.grad(y, (gate, up), g), torch.autograd.grad(r, (gate, up), g), dtype)


def rope_inputs(B, H, HKV, T, D, dtype, transposed=True, cos_batch=None):
    torch.manual_seed(2)
    if transposed:  # what attention layers produce: (B, T, H, D) memory seen as (B, H, T, D)
        q = torch.randn(B, T, H, D, device="mps").to(dtype).transpose(1, 2)
        k = torch.randn(B, T, HKV, D, device="mps").to(dtype).transpose(1, 2)
    else:
        q = torch.randn(B, H, T, D, device="mps").to(dtype)
        k = torch.randn(B, HKV, T, D, device="mps").to(dtype)
    q.requires_grad_()
    k.requires_grad_()
    # transformers' cos/sin: the two halves repeat the same frequencies; use different halves too, to test the math.
    angles = torch.randn(cos_batch or B, T, D, device="mps")
    return q, k, angles.cos().to(dtype), angles.sin().to(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", [(2, 4, 2, 37, 64, True, None), (1, 9, 3, 128, 64, True, 1),
                                  (2, 2, 2, 5, 128, False, None), (1, 3, 1, 1, 32, True, None)])
def test_rope(case, dtype):
    B, H, HKV, T, D, transposed, cos_batch = case
    q, k, cos, sin = rope_inputs(B, H, HKV, T, D, dtype, transposed, cos_batch)
    gq, gk = torch.randn_like(q), torch.randn_like(k)
    got, ref = apply_rope(q, k, cos, sin), apply_rope_reference(q, k, cos, sin)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, **TOL[dtype])
    grads = torch.autograd.grad(got, (q, k), (gq, gk))
    rgrads = torch.autograd.grad(ref, (q, k), (gq, gk))
    close_grads(grads, rgrads, dtype)
