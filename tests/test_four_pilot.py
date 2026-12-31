"""Development-only pilot controls with synthetic features, no acoustic data."""

import csv

import numpy as np
import pytest
import torch

from ssl_research.four import pilot
from ssl_research.four.data import Labeled, Signals, Unlabeled, Validation
from ssl_research.four.groups import TERMS


def test_scope_and_streams():
    jobs = pilot.jobs(pilot.config())
    assert len(set(jobs)) == len(jobs) == 72
    assert {d.fold for d, _ in jobs} == {1, 2, 3}
    draw = pilot.Draw(32029, 480, 1)
    first = torch.cat([draw.orders(i, 5000)[1] for i in range(1, 17)])
    assert torch.equal(first[:5000].sort().values, torch.arange(5000))
    assert torch.equal(first[:320], draw.orders(1, 5000)[1])
    with pytest.raises(ValueError, match="Development"):
        pilot.trial({}, pilot.Draw(32029, 480, 4), "E1")


class Fixture:
    def __init__(self, fold, *, seed, budget):
        self.counts = dict(fit=budget * 2 // 3, validation=budget // 3, unlabeled=13)
        self.signals = {}
        self.xyz = {}
        generator = torch.Generator().manual_seed(seed)
        for role, n in self.counts.items():
            kind = Unlabeled if role == "unlabeled" else Signals
            self.signals[role] = kind(
                torch.rand(n, 8, 160, generator=generator),
                torch.rand(n, 28, generator=generator) / 1000,
                torch.rand(n, 5, 8, 28, generator=generator),
                torch.rand(n, 5, 28, generator=generator) / 1000,
                torch.ones(n, 5, dtype=torch.bool),
            )
            if kind is Signals:
                self.xyz[role] = torch.rand(n, 3, generator=generator)

    def recording_ids(self, role):
        return [f"{role}-{i}" for i in range(self.counts[role])]

    def batch(self, role, indices):
        x = self.signals[role]
        batch = type(x)(*(v[indices] for v in vars(x).values()))
        if role == "unlabeled":
            return batch
        return (Validation if role == "validation" else Labeled)(batch, self.xyz[role][indices])


def test_training_isolated_and_resumable(tmp_path, monkeypatch):
    spec = pilot.config()
    spec.update(budgets=[12])
    spec["training"].update(epochs=12, min_epochs=1)
    run = dict(config=spec)
    monkeypatch.setattr(pilot, "Development", Fixture)
    monkeypatch.setattr(pilot, "identity", lambda _: run)
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    monkeypatch.setattr(pilot, "config", lambda: spec)
    draw = pilot.Draw(32029, 12, 1)
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    try:
        records = [pilot.trial(run, draw, g) for g in TERMS]
        assert len({r["initial"] for r in records}) == 1
        assert len({r["final"] for r in records}) == 4
        assert all(r["initial"] != r["final"] for r in records)
        histories = []
        for g in TERMS:
            with (draw.folder(g) / "history.csv").open() as f:
                histories.append(list(csv.DictReader(f)))
        for rows in zip(*histories, strict=True):
            assert len({(r["order"], r["perturb_state"]) for r in rows}) == 1
            for g, r in zip(TERMS, rows, strict=True):
                terms = ("conventional", *TERMS[g])
                total = float(r["position"]) + sum(spec["weights"][k] * float(r[k]) for k in terms)
                np.testing.assert_allclose(float(r["total"]), total, rtol=1e-6)
        monkeypatch.setattr(pilot, "OUT", tmp_path / "resumed")
        original = pilot.save

        def interrupt(path, state):
            original(path, state)
            raise InterruptedError

        monkeypatch.setattr(pilot, "save", interrupt)
        with pytest.raises(InterruptedError):
            pilot.trial(run, draw, "E3")
        monkeypatch.setattr(pilot, "save", original)
        resumed = pilot.trial(run, draw, "E3")
        assert resumed["final"] == records[-1]["final"]
        assert resumed["files"]["history.csv"] == records[-1]["files"]["history.csv"]
        assert resumed == pilot.trial(run, draw, "E3")
        (draw.folder("E3") / "history.csv").write_text("changed")
        with pytest.raises(ValueError, match="Altered"):
            pilot.trial(run, draw, "E3")
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
