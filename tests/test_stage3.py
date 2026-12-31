"""No external audio or project run directory is required."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ssl_research.acoustics import estimate_tdoas
from ssl_research.generation import reference_delays
from ssl_research.rooms import MICROPHONES_M
from ssl_research.stage3.accounting import label_counts
from ssl_research.stage3.model import CubeCNN, distances
from ssl_research.stage3.physics import (
    YAW,
    cube_rotations,
    drr_loss,
    energy_loss,
    make_rotation,
    objective,
    observed_energy_db,
    rotation_loss,
)
from ssl_research.stage3.protocol import (
    ARMS,
    BUDGETS,
    FOLDS,
    PAIRED_BUDGETS,
    PAIRED_CACHE,
    Samples,
    Settings,
    cache_for,
    check_index,
    read_config,
    split_for,
)
from ssl_research.stage3.runner import matrix
from ssl_research.stage3.signals import acoustic_levels, arrival_offsets, direct_fraction, envelope
from ssl_research.stage3.train import checkpoint, epoch_order, fresh, state_hash, trial


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    old = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.use_deterministic_algorithms(old)
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def samples():
    g = torch.Generator().manual_seed(3498)

    def rand(*dims):
        return torch.rand(dims, generator=g)

    rows = [
        dict(id=str(i), upload=str(i // 2), room=str(i % 6), block=i // 400 + 1)
        for i in range(1200)
    ]
    return Samples(
        rows,
        rand(1200, 8, 160),
        rand(1200, 28) * 0.003,
        rand(1200, 3),
        rand(1200, 8) * 5 - 2,
        rand(1200, 8) * 6 - 3,
        rand(1200),
    )


def test_counts_include_validation_repeats_and_tuning(samples):
    rows = samples.rows
    full = label_counts(rows, [17, 33], {r["id"] for r in rows})
    single = label_counts(rows, [17], set())
    for a, b in zip(full, single, strict=True):
        n = a["budget"]
        assert a["fit_per_fold"] + a["validation_per_fold"] == n
        assert n <= a["distinct_across_seeds"] <= min(1200, 2 * n)
        assert a["distinct_including_development_tuning"] == 1200
        assert b["distinct_across_seeds"] == b["distinct_including_development_tuning"] == n
    with pytest.raises(ValueError, match="tuning"):
        label_counts(rows, [17], {"foreign"})


def test_actual_clock_and_geometry_rotation():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(8, 500))
    delays = estimate_tdoas(x, 16000, MICROPHONES_M, interpolation=4)[1]
    p = torch.tensor([[1.32, -0.54, 1.98]], dtype=torch.double)
    t = torch.tensor(reference_delays(p[0].numpy()))[None]
    rotations = list(cube_rotations())
    assert len({tuple(r.channels.tolist()) for r in rotations}) == 24
    assert len(YAW) == 3
    for r in rotations:
        assert sorted(r.pairs.tolist()) == list(range(28))
        rotated, lag = r.inputs(torch.tensor(x)[None], torch.tensor(delays)[None])
        from_wave = estimate_tdoas(rotated[0].numpy(), 16000, MICROPHONES_M, interpolation=4)[1]
        np.testing.assert_allclose(from_wave, lag[0], atol=1e-12)
        _, from_lags = r.inputs(torch.tensor(x)[None], t)
        np.testing.assert_allclose(reference_delays(r.xyz(p)[0].numpy()), from_lags[0], atol=1e-12)
        inv = make_rotation(r.matrix.T.numpy())
        torch.testing.assert_close(inv.xyz(r.xyz(p)), p)
        back = inv.inputs(rotated, lag)
        assert torch.equal(back[1], torch.tensor(delays)[None])
        assert torch.equal(back[0], torch.tensor(x)[None])
        assert rotation_loss(r.xyz(p), p, r).item() == 0
    for r in YAW:
        assert r.xyz(p)[0, 2] == p[0, 2]
    with pytest.raises(ValueError):
        make_rotation(np.diag([-1, 1, 1]))


def test_front_end_and_both_gradients():
    x = np.random.default_rng(8).normal(size=(8, 91199)).astype(np.float32)
    m = CubeCNN()
    t = torch.zeros(1, 28, requires_grad=True)
    f = torch.tensor(envelope(x))[None].requires_grad_()
    out = m.from_frames(f, t)
    torch.testing.assert_close(out, m(torch.tensor(x)[None], t))
    assert out.shape == (1, 3)
    assert sum(v.numel() for v in m.parameters()) == 8675
    out.sum().backward()
    for p in (t, f, *m.parameters()):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        m(torch.ones(1, 8, 400), t)
    with pytest.raises(ValueError):
        m.from_frames(f, t[:, :27])
    with pytest.raises(ValueError):
        distances(out, out[:, 0])
    assert (
        distances(torch.zeros(2, 3), torch.tensor([[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]])).mean() == 1.5
    )


def test_coherence_power_and_gain():
    a = np.linspace(0.25, 0.9, 8)
    cov = np.outer(a, a) + np.diag(1 - a * a)
    frac, quality = direct_fraction(cov)
    np.testing.assert_allclose(frac, a * a, atol=0.003)
    assert quality > 0.95
    t = np.arange(8) * 2 / 16000
    left, right = np.triu_indices(8, 1)
    dt = t[right] - t[left]
    np.testing.assert_allclose(arrival_offsets(dt), t - t.mean(), atol=1e-12)
    rng = np.random.default_rng(211)
    signal = rng.normal(size=64000)
    x = np.array([np.roll(signal, i * 2) * v for i, v in enumerate(a)])
    x += rng.normal(size=x.shape) * 0.55
    x = np.pad(x, ((0, 0), (0, 2000)))
    e, d, q = acoustic_levels(x, dt)
    assert np.corrcoef(d, 20 * np.log10(a))[0, 1] > 0.99 and q > 0.9
    e2, d2, q2 = acoustic_levels(0.03 * x, dt)
    np.testing.assert_allclose(e, e2, atol=1e-6)
    np.testing.assert_allclose(d, d2, atol=1e-6)
    assert q == pytest.approx(q2)
    with pytest.raises(ValueError):
        acoustic_levels(x * 0, dt)


def test_physics_known_solution_and_gradcheck():
    p = torch.tensor([[1.2, 0.3, 0.9], [-1.5, -0.6, 1.75]], dtype=torch.float64)
    power = (p[:, None] - torch.tensor(MICROPHONES_M)).square().sum(-1).reciprocal()
    drr = 10 * power.log10()
    energy = 10 * (power + 0.9).log10()
    q = torch.tensor([1.0, 0.8])
    assert energy_loss(p, energy) < 1e-12 and drr_loss(p, drr, q) < 1e-12
    assert energy_loss(p, drr) < 1e-12
    assert torch.isfinite(observed_energy_db(p, energy)).all()
    test = (p + 0.15).requires_grad_()
    for fn in (
        lambda x: energy_loss(x, energy),
        lambda x: drr_loss(x, drr, q),
        lambda x: rotation_loss(p, x, YAW[0]),
    ):
        assert torch.autograd.gradcheck(fn, (test,))
        grad = torch.autograd.grad(fn(test), test)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
    assert drr_loss(test, drr, q * 0) == 0
    for pos in [torch.tensor(MICROPHONES_M[:2].copy()), torch.tensor([[0.0, 0.0, 1.5]] * 2)]:
        pos.requires_grad_()
        (drr_loss(pos, drr, q) + energy_loss(pos, energy)).backward()
        assert torch.isfinite(pos.grad).all()


def test_full_matrix_and_leakage(samples):
    cfg = read_config()
    jobs = matrix(cfg, "formal")
    assert len(jobs) == len(set(jobs)) == 525
    for seed in cfg["design"]["formal_seeds"]:
        prev = set()
        for b in BUDGETS:
            validated = set()
            for fold in FOLDS:
                split = split_for(samples.rows, seed, b, fold)
                assert len(split.fit) == 2 * b // 3 and len(split.valid) == b // 3
                fit = {samples.rows[i]["upload"] for i in split.fit}
                assert not fit.intersection(samples.rows[i]["upload"] for i in split.valid)
                assert not validated.intersection(split.valid)
                validated.update(split.valid)
                assert torch.equal(epoch_order(split, 4), epoch_order(split, 4))
            assert prev < validated and len(validated) == b
            prev = validated
    broken = [*samples.rows]
    broken[0] = {**broken[0], "upload": broken[-1]["upload"]}
    with pytest.raises(ValueError, match="crosses"):
        split_for(broken, 0, 60, 1)


def test_two_placements_are_indivisible_at_every_budget(samples):
    cfg = read_config(Path("configs/stage3-paired.toml"))
    assert cache_for(cfg) == PAIRED_CACHE
    jobs = matrix(cfg, "formal")
    assert len(jobs) == len(set(jobs)) == 525
    assert {n for _, n, *_ in jobs} == set(PAIRED_BUDGETS)
    assert set(PAIRED_BUDGETS) == {2 * b for b in BUDGETS}
    rows = [
        dict(r, clip=r["id"], id=r["id"] + suffix) for r in samples.rows for suffix in ("", "-p2")
    ]
    for seed in cfg["design"]["formal_seeds"]:
        for budget in PAIRED_BUDGETS:
            for fold in FOLDS:
                s = split_for(rows, seed, budget, fold)
                base = split_for(samples.rows, seed, budget // 2, fold)
                for indices, original in ((s.fit, base.fit), (s.valid, base.valid)):
                    assert indices == tuple(j for i in original for j in (2 * i, 2 * i + 1))
                for key in ("clip", "upload"):
                    assert not {rows[i][key] for i in s.fit} & {rows[i][key] for i in s.valid}
    for changed in ({"block": 2}, {"upload": "other"}, {"clip": "other"}):
        bad = rows.copy()
        bad[1] = {**bad[1], **changed}
        with pytest.raises(ValueError, match="placement pair"):
            check_index(bad)
    with pytest.raises(ValueError):
        split_for(rows, 331, 61, 1)
    with pytest.raises(ValueError):
        split_for(samples.rows, 331, 2400, 1)


def test_isolated_arms_and_bitwise_zero(samples):
    cfg = read_config()
    split = split_for(samples.rows, 7, 60, 3)
    batch = samples.batch(torch.tensor(split.fit))
    runs = [fresh(split.rng("initial"), Settings(**cfg["training"])) for _ in ARMS]
    assert len({state_hash(net) for net, _, _ in runs}) == 1
    assert len({id(s) for _, _, s in runs}) == 5 and all(not o.state for _, o, _ in runs)
    for params in zip(*(m.parameters() for m, _, _ in runs), strict=True):
        assert len({p.data_ptr() for p in params}) == 5
    zero = dict.fromkeys(cfg["physics"], 0.0)
    losses = []
    for arm, (model, optimizer, _) in zip(ARMS, runs, strict=True):
        loss, _ = objective(model, batch, arm, zero, YAW[0])
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    assert len(set(losses)) == 1 and len({state_hash(net) for net, _, _ in runs}) == 1
    for params in zip(*(m.parameters() for m, _, _ in runs), strict=True):
        assert len({p.grad.data_ptr() for p in params}) == 5
        assert all(torch.equal(p.grad, params[0].grad) for p in params)
        for key in ("exp_avg", "exp_avg_sq"):
            buffers = [o.state[p][key] for p, (_, o, _) in zip(params, runs, strict=True)]
            assert len({t.data_ptr() for t in buffers}) == 5
            assert all(torch.equal(buf, buffers[0]) for buf in buffers)


def test_checkpoint_and_resume(tmp_path, samples):
    cfg = read_config()
    cfg["training"].update(epochs=4, min_epochs=4)
    args = (cfg, 41, 60, 1, "E4")
    a = tmp_path / "a"
    b = tmp_path / "b"
    assert trial(samples, a, *args, pause=2) is None
    with pytest.raises(ValueError, match="identity"):
        trial(samples, a, cfg, 41, 60, 1, "C")
    with pytest.raises(ValueError, match="another"):
        checkpoint(a / "epoch.pt", "other")
    resumed = trial(samples, a, *args)
    uninterrupted = trial(samples, b, *args)
    assert resumed["final_sha256"] == uninterrupted["final_sha256"]
    assert (a / "history.csv").read_bytes() == (b / "history.csv").read_bytes()
    assert resumed == trial(samples, a, *args)
    control = tmp_path / "control"
    trial(samples, control, cfg, 41, 60, 1, "C")
    for key in ("fit_ids", "valid_ids", "initial_sha256"):
        assert (
            json.loads((a / "spec.json").read_text())[key]
            == json.loads((control / "spec.json").read_text())[key]
        )
    refit = trial(samples, tmp_path / "refit", cfg, 41, 60, 0, "E4", refit_epochs=3)
    assert refit["epochs"] == 3 and "mean_m" not in refit
    (a / "history.csv").write_text("changed")
    with pytest.raises(ValueError, match="artifacts"):
        trial(samples, a, *args)
