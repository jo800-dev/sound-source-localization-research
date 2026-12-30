"""Synthetic tensor checks only. These do not measure localization accuracy."""

from copy import deepcopy

import pytest
import torch

from ssl_research.learning import DiagnosticCNN, combined_loss, mean_position_error_m


def test_identical_initial_weights_and_independent_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        control = DiagnosticCNN(3)
        signals = torch.randn(2, 3, 37, requires_grad=True)
        delays = torch.randn(2, 3).mul(0.001).requires_grad_()
    experimental = deepcopy(control)
    for left, right in zip(control.parameters(), experimental.parameters(), strict=True):
        assert left.data_ptr() != right.data_ptr()
        assert torch.equal(left, right)

    xy = experimental(signals, delays)
    assert xy.shape == (2, 2)
    assert torch.equal(xy, control(signals, delays))
    combined_loss(xy.square().mean()).backward()
    assert all(p.grad is None for p in control.parameters())
    for tensor in (signals, delays, *experimental.parameters()):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all() and torch.any(tensor.grad != 0)


def test_network_rejects_incorrect_shapes():
    with pytest.raises(ValueError, match="microphones"):
        DiagnosticCNN(1)
    model = DiagnosticCNN(4)
    with pytest.raises(ValueError, match="signals"):
        model(torch.zeros(2, 64, 4), torch.zeros(2, 6))
    with pytest.raises(ValueError, match="delays"):
        model(torch.zeros(2, 4, 64), torch.zeros(2, 4))


def test_mean_distance_across_recordings():
    predicted = torch.tensor([[4.0, 2.0], [3.0, 2.0]])
    target = torch.tensor([[1.0, 6.0], [3.0, 2.0]])
    assert mean_position_error_m(predicted, target).item() == 2.5


def test_metric_rejects_broadcasting_empty_or_nonfinite_data():
    for a, b in [
        (torch.zeros(2, 2), torch.zeros(1, 2)),
        (torch.zeros(0, 2), torch.zeros(0, 2)),
        (torch.zeros(2, 3), torch.zeros(2, 3)),
        (torch.zeros(1, 2), torch.tensor([[float("nan"), 1.0]])),
    ]:
        with pytest.raises(ValueError, match="Coordinates"):
            mean_position_error_m(a, b)


def test_weighting_ablation_and_gradient():
    x = torch.tensor(2.0, requires_grad=True)
    position = x.square()
    disabled = torch.tensor(float("nan"), requires_grad=True)
    assert combined_loss(position) is position
    assert combined_loss(position, {"off": (0.0, disabled)}) is position
    loss = combined_loss(position, {"a": (0.5, x), "b": (2.0, x**3)})
    assert loss.item() == 21.0
    loss.backward()
    assert x.grad.item() == 28.5


@pytest.mark.parametrize("weight", [-0.1, float("inf"), float("nan")])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        combined_loss(torch.tensor(1.0), {"example": (weight, torch.tensor(0.0))})


@pytest.mark.parametrize("bad_loss", [torch.ones(2), torch.tensor(float("inf"))])
def test_invalid_active_losses(bad_loss):
    with pytest.raises(ValueError, match="position"):
        combined_loss(bad_loss)
    with pytest.raises(ValueError, match="example"):
        combined_loss(torch.tensor(0.0), {"example": (1.0, bad_loss)})


def test_overflow_after_weighting():
    with pytest.raises(ValueError, match="combined"):
        combined_loss(torch.tensor(1.0), {"large": (2.0, torch.tensor(3.0e38))})
