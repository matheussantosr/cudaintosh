import pytest
import torch

import cudaintosh

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU")


def run(opt_cls, params, grads, **kw):
    params = [p.detach().clone().requires_grad_() for p in params]
    opt = opt_cls(params, **kw)
    for step_grads in grads:
        for p, g in zip(params, step_grads):
            p.grad = g.clone()
        opt.step()
    return params, opt


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_matches_torch_adamw(dtype):
    torch.manual_seed(0)
    params = [torch.randn(s, device="mps").to(dtype) for s in [(100, 37), (5,), (1,), (4097,)]]
    grads = [[torch.randn_like(p) for p in params] for _ in range(6)]
    kw = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    ours, _ = run(cudaintosh.AdamW, params, grads, **kw)
    # The reference runs in float32: torch's own float16 AdamW does the update in float16, where eps = 1e-8 rounds to
    # 0 and a zero second moment gives inf. The kernel does the math in float32 and only stores in float16.
    ref, _ = run(torch.optim.AdamW, [p.float() for p in params], [[g.float() for g in gs] for gs in grads], **kw)
    tol = dict(rtol=1e-5, atol=1e-6) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    for a, b in zip(ours, ref):
        torch.testing.assert_close(a.float(), b, **tol)


def test_cpu_params_use_the_pytorch_path_and_state_dict_is_compatible():
    torch.manual_seed(1)
    params = [torch.randn(10, 3), torch.randn(4, device="mps")]
    grads = [[torch.randn_like(p) for p in params] for _ in range(3)]
    ours, opt = run(cudaintosh.AdamW, params, grads, lr=1e-2)
    ref, _ = run(torch.optim.AdamW, params, grads, lr=1e-2)
    for a, b in zip(ours, ref):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    torch.optim.AdamW(ref, lr=1e-2).load_state_dict(opt.state_dict())  # same state layout as torch's AdamW


def test_params_without_grad_are_skipped():
    p = torch.zeros(3, device="mps", requires_grad=True)
    cudaintosh.AdamW([p]).step()
    assert torch.equal(p, torch.zeros(3, device="mps"))
