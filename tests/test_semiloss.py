"""Synthetic development-only checks. No access to real recordings or test blocks."""

import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ssl_research.generation import reference_delays
from ssl_research.stage3 import semiloss
from ssl_research.stage3.protocol import Samples, read_config, split_for
from ssl_research.stage3.semi_run import anchor, jobs
from ssl_research.stage3.train import trial


def config():
    cfg = read_config(Path("configs/stage3-paired.toml"))
    semi = tomllib.loads(Path("configs/semisupervised.toml").read_text())
    cfg["design"]["budgets"] = semi.pop("budgets")
    cfg["training"].update(epochs=3, min_epochs=2)
    cfg["semi"] = semi
    return cfg


def paired():
    return [
        dict(
            id=str(i) + suffix, clip=str(i), upload=str(i // 2), room=str(i % 3), block=i // 400 + 1
        )
        for i in range(1200)
        for suffix in ("", "-p2")
    ]


def test_geometric_sign_and_backward():
    x = torch.tensor([[1.1, 0.5, -0.3]], dtype=torch.double)
    delays = torch.from_numpy(reference_delays(x[0].numpy()))[None]
    assert semiloss.range_loss(x, delays, 0.02) < 1e-12
    assert semiloss.range_loss(x, -delays, 0.02) > 0.01
    displaced = (x + 0.14).requires_grad_()
    assert torch.autograd.gradcheck(lambda a: semiloss.range_loss(a, delays, 0.02), (displaced,))
    loss = semiloss.range_loss(displaced, delays, 0.02)
    loss.backward()
    assert torch.isfinite(displaced.grad).all() and displaced.grad.norm() > 0


def test_grid_and_omitted_comparisons():
    grid = jobs(config())
    assert len(grid) == len(set(grid)) == 990
    assert sum(anchor(n, group) for _, n, _, group, _ in grid) == 105
    assert {g for _, n, _, g, _ in grid if n == 2400} == {"C", "T"}
    with pytest.raises(ValueError):
        split_for(paired(), 331, 30, 0)


def test_masked_pool_covers_fit_blocks_only():
    rows = paired()
    previous = set()
    for n in config()["design"]["budgets"]:
        split = split_for(rows, 331, n, 1)
        ids = semiloss.pool(rows, split)
        assert previous < set(split.fit)
        previous = set(split.fit)
        assert set(ids).isdisjoint(split.fit + split.valid)
        masked = set(ids)
        assert all(rows[i]["block"] != 1 and (i ^ 1) in masked for i in ids)
        if ids:
            count = len(ids) // len(split.fit) + 1
            draws = torch.cat([semiloss.stream(split, len(ids), e + 1) for e in range(count)])
            assert sorted(draws[: len(ids)].tolist()) == list(range(len(ids)))
    assert not ids
    # Accessing labels or simulator-only attributes would raise.
    source = SimpleNamespace(frames=torch.rand(3, 8, 160), delays=torch.rand(3, 28))
    x, d = semiloss.observations(source, [2])
    assert torch.equal(source.frames[2:], x) and torch.equal(source.delays[2:], d)


@pytest.mark.parametrize("group", ["ST", "U"])
def test_hidden_coordinates_do_not_affect_optimization(tmp_path, group):
    gen = torch.Generator().manual_seed(9)

    def rand(*dims):
        return torch.rand(*dims, generator=gen)

    rows = paired()
    data = Samples(
        rows,
        rand(2400, 8, 160),
        rand(2400, 28) * 0.001,
        rand(2400, 3),
        rand(2400, 8),
        rand(2400, 8),
        rand(2400),
    )
    cfg = config()
    args = (cfg, 331, 30, 2, group)
    previous_threads = torch.get_num_threads()
    previous_mode = torch.are_deterministic_algorithms_enabled()
    try:
        whole = trial(data, tmp_path / "original", *args)
        ids = semiloss.pool(rows, split_for(rows, 331, 30, 2))
        data.labels[list(ids)] = float("nan")
        assert trial(data, tmp_path / "restart", *args, pause=1) is None
        resumed = trial(data, tmp_path / "restart", *args)
        assert whole["final_sha256"] == resumed["final_sha256"]
        assert whole["mean_m"] == resumed["mean_m"]
        with pytest.raises(ValueError, match="No unlabeled"):
            trial(data, tmp_path / "invalid", cfg, 331, 2400, 2, group)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_mode)


def test_crossings_use_unrounded_errors_and_fixed_panel():
    from ssl_research.stage3.semi_report import summarize

    cfg = config()
    cfg["design"]["budgets"] = [480, 960]
    errors = {}
    for seed in cfg["design"]["formal_seeds"]:
        for group in semiloss.ARMS:
            errors[seed, 480, group] = [0.200001] * 480
            errors[seed, 960, group] = (
                ([0.21] * 160 + [0.15] * 160) * 3 if group == "ST" else [0.23] * 960
            )
    tables = summarize(cfg, {480: range(480), 960: range(960)}, errors)
    assert {r["group"]: r["first_budget"] for r in tables["crossings"] if r["seed"] == "mean"} == {
        "C": "unreached",
        "T": "unreached",
        "U": "unreached",
        "ST": 960,
    }
    assert tables["common_480"][-1]["mean_m"] == pytest.approx(0.21)
