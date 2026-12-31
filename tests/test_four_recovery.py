"""Numerical checks for the isolated norm recovery."""

import pytest
import torch

from ssl_research.four_recovery import clip


def test_preserve_normal_clipping():
    weights = torch.nn.Parameter(torch.ones(2))
    weights.grad = torch.tensor([10.0, 20.0])
    ref = torch.nn.Parameter(torch.ones(2))
    ref.grad = weights.grad.clone()
    torch.nn.utils.clip_grad_norm_([ref], 3.0, error_if_nonfinite=True)
    assert clip([weights], 3.0) is None
    assert torch.equal(ref.grad, weights.grad)


def test_overflow_recovery_preserves_direction():
    a, b = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    a.grad = torch.tensor([1e19, -1e19])
    b.grad = torch.tensor([-1e19, 1e19])
    assert clip([a, b], 3.0) == pytest.approx(2e19)
    torch.testing.assert_close(a.grad, torch.tensor([1.5, -1.5]))
    torch.testing.assert_close(b.grad, -a.grad)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_reject_real_nonfinite_gradient(bad):
    a = torch.nn.Parameter(torch.ones(2))
    a.grad = torch.tensor([1.0, bad])
    with pytest.raises(RuntimeError, match="non-finite"):
        clip([a], 3.0)
    assert a.grad[0].item() == 1.0
