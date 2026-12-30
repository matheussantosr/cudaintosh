import pytest
import torch
import torch.nn.functional as F

from cudaintosh.kernels.flash_attention import (
    HEAD_DIMS,
    attention_reference,
    flash_attention,
    fragment_layout_ok,
    why_unsupported,
)

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")


def make_qkv(B, H, HKV, TQ, TK, D, dtype=torch.float32, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(B, H, TQ, D, generator=g) * scale).to("mps", dtype).requires_grad_()
    k = (torch.randn(B, HKV, TK, D, generator=g) * scale).to("mps", dtype).requires_grad_()
    v = torch.randn(B, HKV, TK, D, generator=g).to("mps", dtype).requires_grad_()
    return q, k, v


def sdpa(q, k, v, causal, key_mask):
    """PyTorch's SDPA with the same mask the kernel uses (causal aligned bottom-right, True = attend)."""
    tq, tk = q.size(2), k.size(2)
    mask = None
    if causal:
        mask = torch.ones(tq, tk, dtype=torch.bool, device=q.device).tril(tk - tq).view(1, 1, tq, tk)
    if key_mask is not None:
        km = key_mask.view(key_mask.size(0), 1, 1, tk)
        mask = km if mask is None else mask & km
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1))


def grads(out, inputs, g):
    return torch.autograd.grad(out, inputs, g)


def test_fragment_layout_matches_what_the_kernels_assume():
    assert fragment_layout_ok()


# (B, H, HKV, TQ, TK, D, causal): odd lengths, a single row, Tk > Tq with a causal mask, grouped-query attention, and
# every compiled head dim.
CASES = [
    (2, 4, 4, 100, 100, 64, True),
    (1, 2, 2, 1, 1, 64, True),
    (2, 3, 3, 7, 7, 32, True),
    (1, 2, 2, 33, 33, 128, True),
    (2, 2, 2, 5, 40, 64, True),
    (1, 3, 3, 65, 129, 96, False),
    (2, 6, 2, 129, 129, 64, True),
    (1, 8, 1, 50, 50, 80, True),
    (1, 2, 2, 257, 257, 128, False),
    (1, 9, 3, 300, 300, 64, True),
]


@pytest.mark.parametrize("B,H,HKV,TQ,TK,D,causal", CASES)
def test_matches_sdpa_forward_and_backward_float32(B, H, HKV, TQ, TK, D, causal):
    q, k, v = make_qkv(B, H, HKV, TQ, TK, D)
    out = flash_attention(q, k, v, causal=causal)
    ref = sdpa(q, k, v, causal, None)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    g = torch.randn_like(out)
    for a, b in zip(grads(out, (q, k, v), g), grads(ref, (q, k, v), g)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("padding", ["right", "left", "random"])
def test_key_padding_mask(causal, padding):
    B, H, T, D = 3, 4, 77, 64
    q, k, v = make_qkv(B, H, H, T, T, D, seed=3)
    lengths = [77, 50, 9]
    key_mask = torch.zeros(B, T, dtype=torch.bool)
    for i, n in enumerate(lengths):
        if padding == "right":
            key_mask[i, :n] = True
        elif padding == "left":
            key_mask[i, T - n:] = True
        else:
            key_mask[i] = torch.rand(T, generator=torch.Generator().manual_seed(i)) < 0.6
            key_mask[i, 0] = True  # so every row sees at least one key (with a causal mask, key 0)
    key_mask = key_mask.to("mps")

    out = flash_attention(q, k, v, causal=causal, key_mask=key_mask)
    ref = attention_reference(q, k, v, causal=causal, key_mask=key_mask)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    g = torch.randn_like(out)
    for a, b in zip(grads(out, (q, k, v), g), grads(ref, (q, k, v), g)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)

    # Against SDPA too, on the rows that see at least one key (SDPA's output for a fully masked row is not defined).
    visible = torch.ones(T, T, dtype=torch.bool, device="mps").tril() if causal else torch.ones(T, T, device="mps")
    rows_ok = ((visible.bool().view(1, T, T) & key_mask.view(B, 1, T)).any(-1)).view(B, 1, T, 1)
    ref_sdpa = sdpa(q, k, v, causal, key_mask)
    torch.testing.assert_close(out * rows_ok, ref_sdpa.nan_to_num(0.0) * rows_ok, rtol=1e-4, atol=1e-5)


def test_rows_that_see_no_key_give_zero_and_finite_gradients():
    # Left padding with a causal mask: the padded queries at the start cannot see any real key.
    B, H, T, D = 2, 2, 40, 64
    q, k, v = make_qkv(B, H, H, T, T, D, seed=4)
    key_mask = torch.ones(B, T, dtype=torch.bool, device="mps")
    key_mask[1, :15] = False
    out = flash_attention(q, k, v, causal=True, key_mask=key_mask)
    assert (out[1, :, :15] == 0).all()
    q_grad, k_grad, v_grad = grads(out, (q, k, v), torch.randn_like(out))
    assert all(torch.isfinite(t).all() for t in (q_grad, k_grad, v_grad))
    assert (q_grad[1, :, :15] == 0).all() and (k_grad[1, :, :15] == 0).all() and (v_grad[1, :, :15] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("D", [64, 128])
def test_low_precision(dtype, D):
    q, k, v = make_qkv(2, 4, 2, 150, 150, D, dtype=dtype, seed=5)
    key_mask = torch.ones(2, 150, dtype=torch.bool, device="mps")
    key_mask[0, 120:] = False
    out = flash_attention(q, k, v, causal=True, key_mask=key_mask)
    assert out.dtype == dtype
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    ref = attention_reference(qf, kf, vf, causal=True, key_mask=key_mask)
    tol = {"rtol": 2e-2, "atol": 2e-2} if dtype == torch.float16 else {"rtol": 5e-2, "atol": 5e-2}
    torch.testing.assert_close(out.float(), ref, **tol)
    g = torch.randn_like(out)
    for a, b in zip(grads(out, (q, k, v), g), grads(ref, (qf, kf, vf), g.float())):
        assert a.dtype == dtype
        torch.testing.assert_close(a.float(), b, **tol)


def test_strided_views_from_a_model_are_read_in_place():
    # The layout models produce: (B, T, 3, H, D) projections, transposed to (B, H, T, D) views.
    B, T, H, D = 2, 45, 3, 64
    qkv = torch.randn(B, T, 3, H, D, device="mps", requires_grad=True)
    q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
    out = flash_attention(q, k, v, causal=True)
    ref = sdpa(q, k, v, True, None)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    g = torch.randn_like(out)
    (a,) = torch.autograd.grad(out, qkv, g)
    (b,) = torch.autograd.grad(ref, qkv, g)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)
    # The output is a transposed view of a (B, T, H, D) tensor, so the usual transpose back is free.
    assert out.transpose(1, 2).is_contiguous()


def test_unaligned_views_are_copied_first():
    base = torch.randn(1 + 2 * 3 * 20 * 64, device="mps")
    q = base[1:].view(2, 3, 20, 64).requires_grad_()  # storage offset 1: not a multiple of 4 elements
    k, v = torch.randn(2, 3, 20, 64, device="mps"), torch.randn(2, 3, 20, 64, device="mps")
    torch.testing.assert_close(flash_attention(q, k, v, causal=True), sdpa(q, k, v, True, None),
                               rtol=1e-4, atol=1e-5)


def test_large_scores_are_stable():
    q, k, v = make_qkv(1, 2, 2, 64, 64, 64, seed=6, scale=30.0)
    out = flash_attention(q, k, v, causal=True)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, attention_reference(q, k, v, causal=True), rtol=1e-4, atol=1e-4)


def test_custom_scale():
    q, k, v = make_qkv(1, 2, 2, 30, 30, 64, seed=7)
    out = flash_attention(q, k, v, causal=False, scale=0.3)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, scale=0.3), rtol=1e-4, atol=1e-5)


def test_unsupported_inputs_are_explained():
    q = torch.randn(1, 2, 8, 64)
    assert "mps" in why_unsupported(q, q, q)
    q = torch.randn(1, 2, 8, 48, device="mps")
    assert "head dim" in why_unsupported(q, q, q)
    assert 48 not in HEAD_DIMS
    with pytest.raises(ValueError):
        flash_attention(q, q, q)
