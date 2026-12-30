from collections import Counter

import pytest

from ssl_research.comparison import paired_schedule
from ssl_research.design import assign_blocks


def test_assigned_uploads_stay_together_even_across_published_folds():
    rows = [
        dict(filename=name, source_clip_id=src, category=cat, fold=f)
        for name, src, cat, f in [
            ("a", "original", "clock", 2),
            ("b", "original", "tick", 3),
            ("c", "another", "tick", 2),
            ("d", "else", "clock", 3),
        ]
    ]
    assigned = assign_blocks(rows)
    assert assigned[0]["block"] == assigned[1]["block"]
    assert Counter((r["block"], r["category"]) for r in assigned) == Counter(
        (r["fold"], r["category"]) for r in rows
    )
    rows[1]["fold"] = 4
    with pytest.raises(ValueError, match="leakage"):
        assign_blocks(rows)


def test_comparison_shares_exact_ids_and_excludes_all_test_data():
    rows = [
        dict(
            recording_id=f"{b}-{n}-{i}",
            source_clip_id=f"{b}-{n}",
            block=b,
            split="train" if b <= 3 else "test",
        )
        for b in range(1, 6)
        for n in range(10)
        for i in range(2)
    ]
    plan = paired_schedule(rows, [15, 30, 60], [71])
    expected = set(r["recording_id"] for r in rows if r["split"] == "train")
    assert len(plan["matched_trials"]) == 9
    prev = {}
    for trial in plan["matched_trials"]:
        assert set(trial["arms"]) == {"control", "spreading", "travel_time", "combined"}
        fit, valid = map(set, (trial["fit_ids"], trial["validation_ids"]))
        ids = fit | valid
        assert ids <= expected and len(ids) == trial["unique_label_budget"]
        assert not {x.rsplit("-", 1)[0] for x in fit} & {x.rsplit("-", 1)[0] for x in valid}
        holdout = trial["validation_block"]
        assert prev.get(holdout, set()) < ids
        prev[holdout] = ids
    assert prev[3] == expected
    with pytest.raises(ValueError):
        paired_schedule(rows, [61])
    rows[-1]["source_clip_id"] = rows[0]["source_clip_id"]
    with pytest.raises(ValueError, match="source"):
        paired_schedule(rows)
