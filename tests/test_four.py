"""Synthetic allocation and no-update checks. There is no training loop."""

from collections import Counter
from dataclasses import fields

import numpy as np
import pytest
import torch

from ssl_research.four.catalog import partition
from ssl_research.four.data import (
    Development,
    Labeled,
    Signals,
    Unlabeled,
    Validation,
    grouped_prefix,
)
from ssl_research.four.groups import TERMS, ViewCNN, Weights, objective, subset_loss, temporal_loss
from ssl_research.four.plan import assign, check
from ssl_research.four.render import encode, features
from ssl_research.rooms import sample_position


@pytest.fixture(scope="module")
def allocation():
    jobs = [
        dict(
            block=1 + i // 400,
            parent=f"c{i}",
            upload=f"u{i // 2}",
            original_xyz=list(sample_position(2 * i)),
            xyz=list(sample_position(2 * i + 1)),
            room_spec={"target_rt60_s": (0.2, 0.4, 0.6)[i % 3]},
            snr_db=(None, 20, 5)[i // 3 % 3],
        )
        for i in range(1200)
    ]
    rows = assign(jobs)
    assert rows == assign(jobs[::-1])
    return rows


def test_no_overlap(allocation):
    for f in (1, 2, 3):
        roles = partition(allocation, f)
        assert Counter(roles.values()) == dict(fit=3200, validation=1600, unlabeled=5000)
        held = {r["upload"] for r in allocation if r["block"] == f}
        assert not any(
            r["upload"] in held and roles.get(r["id"]) in ("fit", "unlabeled") for r in allocation
        )
    with pytest.raises(ValueError):
        partition(allocation, 4)
    with pytest.raises(ValueError):
        Development(4, seed=100)


def test_prefix_and_unique_placements(allocation):
    labeled = [r for r in allocation if r["pool"] == "labeled"]
    a = grouped_prefix(labeled, 331, 120)
    b = grouped_prefix(labeled, 331, 240)
    assert a < b and len(a) == 120
    assert set(Counter(r["clip"] for r in labeled if r["id"] in a).values()) == {4}
    with pytest.raises(ValueError, match="multiple"):
        grouped_prefix(labeled, 331, 30)
    bad = allocation.copy()
    bad[-1] = dict(bad[-1], xyz=bad[0]["xyz"])
    with pytest.raises(ValueError, match="Repeated XYZ"):
        check(bad)
    bad[-1] = dict(allocation[-1], upload=bad[0]["upload"])
    with pytest.raises(ValueError, match="Upload"):
        check(bad)


def test_wire_format():
    signal = np.random.default_rng(4).normal(0, 0.1, (8, 91199))
    flac, x, _, snr = encode(signal, 20, 7)
    assert flac.startswith(b"fLaC") and snr == pytest.approx(20, abs=0.01)
    data = features(x)
    assert set(data) == {f.name for f in fields(Unlabeled)}
    assert data["windows"].shape == (5, 8, 28)
    assert data["frames"].shape == (8, 160)
    assert data["valid"].shape == (5,)
    assert data["window_delays"].shape == (5, 28)


def test_term_definitions_and_empty_window_cases():
    x = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [100.0, 0.0, 0.0]]])
    assert temporal_loss(x, torch.tensor([[True, True, False]])).item() == 1
    assert temporal_loss(x, torch.tensor([[True, False, False]])).item() == 0
    assert temporal_loss(x, torch.zeros((1, 3), dtype=torch.bool)).item() == 0
    assert subset_loss(torch.zeros(1, 3), torch.ones(1, 8, 3)).item() == 3
    with pytest.raises(ValueError):
        Weights(1, 0, 1)


@pytest.fixture
def model():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(414)
            yield ViewCNN().eval()
    finally:
        torch.set_num_threads(before)


@torch.no_grad()
def test_dropped_channel_cannot_affect_output(model):
    x = torch.rand(2, 8, 160)
    d = torch.rand(2, 28) * 0.001
    for k in range(8):
        mask = torch.ones(2, 8, dtype=torch.bool)
        mask[:, k] = False
        hidden = (model.left == k) | (model.right == k)
        assert hidden.sum() == 7
        before = model.from_frames(x, d, mask)
        a = x.clone()
        b = d.clone()
        a[:, k] = 1e9
        b[:, hidden] = 100
        assert torch.equal(before, model.from_frames(a, b, mask))
    with pytest.raises(ValueError, match="seven"):
        model.from_frames(x, d, torch.zeros((2, 8), dtype=torch.bool))


@torch.no_grad()
def test_group_matching_no_updates(model):
    def inputs(kind):
        return kind(
            torch.rand(2, 8, 160),
            torch.rand(2, 28) * 0.001,
            torch.rand(2, 5, 8, 28),
            torch.rand(2, 5, 28) * 0.001,
            torch.tensor([[True] * 5, [False] * 5]),
        )

    labeled = Labeled(inputs(Signals), torch.rand(2, 3))
    extra = inputs(Unlabeled)
    weights = Weights(0.3, 0.4, 0.5)  # arithmetic fixture only

    def score(group, batch=labeled, other=extra):
        return objective(model, group, batch, other, weights, rng=torch.Generator().manual_seed(4))

    before = {k: v.clone() for k, v in model.state_dict().items()}
    base, parts = score("C")
    assert set(TERMS) == {"C", "E1", "E2", "E3"}
    assert parts["temporal"] > 0 and parts["subset"] > 0
    for group, terms in TERMS.items():
        total, values = score(group)
        assert all(torch.equal(parts[k], values[k]) for k in parts)
        expected = base + sum(getattr(weights, k) * parts[k] for k in terms)
        torch.testing.assert_close(total, expected)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert not any(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match="roles"):
        score("C", Validation(labeled.signals, labeled.xyz))
    with pytest.raises(ValueError, match="roles"):
        score("E3", other=labeled.signals)
    with pytest.raises(ValueError):
        score("E4")
