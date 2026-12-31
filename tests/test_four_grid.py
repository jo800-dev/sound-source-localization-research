"""The refinement cannot schedule a repeat of the endpoints or split a source clip."""

import pytest

from ssl_research.four_grid import grid, pending_trials, schedule


@pytest.mark.parametrize(("step", "fits"), [(96, 96), (48, 216)])
def test_refinement(step, fits):
    rows = schedule(step)
    assert sum(r["new_fits"] for r in rows) == fits
    assert [r["labels"] for r in rows if not r["new_fits"]] == [480, 960]
    assert [r["labels"] for r in rows if r["new_fits"]] == list(range(480 + step, 960, step))
    for r in rows:
        assert r["clips"] * 4 == r["labels"] == r["fit"] + r["validation"]
        assert r["fit"] == r["validation"] * 2 == r["batches_per_epoch"] * 32
        assert r["validation"] % 4 == 0
        assert r["unlabeled"] == 5000


def test_grid_scope():
    assert grid() == [480, 576, 672, 768, 864, 960]
    for step in [0, 60, 96.0, 120, -48]:
        with pytest.raises(ValueError):
            grid(step)


def test_plan_pairs_all_groups_and_skips_measured_endpoints():
    plan = dict(
        schedule=schedule(),
        allocations=[
            dict(seed=seed, budget=n, fold=fold, ids_sha256=f"{seed}/{n}/{fold}")
            for seed in (32029, 32031)
            for n in grid()
            for fold in (1, 2, 3)
        ],
        new_fits=96,
    )
    trials = pending_trials(plan)
    assert {r["budget"] for r in trials} == {576, 672, 768, 864}
    for i in range(0, 96, 4):
        group = trials[i : i + 4]
        assert {r["group"] for r in group} == {"C", "E1", "E2", "E3"}
        assert len({r["ids_sha256"] for r in group}) == 1
    duplicate = next(row for row in plan["allocations"] if row["budget"] == 576)
    plan["allocations"].append(duplicate)
    with pytest.raises(ValueError, match="Duplicate"):
        pending_trials(plan)
