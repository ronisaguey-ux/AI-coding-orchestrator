"""loc_shard: partitioning by lines of code, not by filename.

The two properties that make the stages safe are here: every item lands in
exactly one shard (no coverage lost, no double billing), and the split is
deterministic (a resume must re-derive the same chunks it checkpointed).
"""
from __future__ import annotations

import pytest

from engine import loc_shard


def test_count_loc_counts_a_trailing_line():
    assert loc_shard.count_loc("") == 0
    assert loc_shard.count_loc("a") == 1
    assert loc_shard.count_loc("a\n") == 1
    assert loc_shard.count_loc("a\nb") == 2
    assert loc_shard.count_loc("a\nb\n") == 2


def test_file_loc_is_a_guess_not_zero_when_unreadable(tmp_path):
    good = tmp_path / "a.py"
    good.write_text("x = 1\ny = 2\n")
    assert loc_shard.file_loc(good) == 2
    assert loc_shard.file_loc(tmp_path / "missing.py") == loc_shard.UNKNOWN_LOC


def test_batches_respect_the_line_budget():
    sizes = [400, 400, 400, 100]
    items = list(range(len(sizes)))
    out = loc_shard.batches(items, 800, lambda i: sizes[i])
    assert [sum(sizes[i] for i in b) for b in out] == [800, 500]


def test_batches_keep_the_callers_order():
    out = loc_shard.batches(["c", "a", "b"], 10, lambda _: 1)
    assert out == [["c", "a", "b"]]


def test_batches_keep_the_file_cap():
    out = loc_shard.batches(list(range(10)), 10_000, lambda _: 1, max_items=5)
    assert [len(b) for b in out] == [5, 5]


def test_an_oversized_item_gets_its_own_batch():
    sizes = {0: 3000, 1: 10}
    out = loc_shard.batches([0, 1], 1000, lambda i: sizes[i])
    assert out == [[0], [1]]


def test_batches_refuse_a_zero_budget():
    with pytest.raises(ValueError):
        loc_shard.batches([1], 0, lambda _: 1)


def test_balance_evens_out_the_weight():
    sizes = [1000, 900, 800, 100, 100, 100]
    buckets = loc_shard.balance(list(range(len(sizes))), 3, lambda i: sizes[i])
    loads = [sum(sizes[i] for i in b) for b in buckets]
    assert max(loads) - min(loads) <= 1000      # the heaviest item's own weight


def test_balance_never_loses_or_duplicates_an_item():
    items = list(range(57))
    buckets = loc_shard.balance(items, 7, lambda i: (i * 37) % 500 + 1)
    flat = sorted(x for b in buckets for x in b)
    assert flat == items


def test_balance_is_deterministic():
    items = list(range(40))
    a = loc_shard.balance(items, 5, lambda i: (i * 13) % 90 + 1)
    b = loc_shard.balance(items, 5, lambda i: (i * 13) % 90 + 1)
    assert a == b


def test_balance_rejects_zero_parts():
    with pytest.raises(ValueError):
        loc_shard.balance([1, 2], 0, lambda _: 1)


def test_group_by_file_keeps_a_file_together_and_in_first_seen_order():
    findings = [
        {"file": "b.py", "n": 1},
        {"file": "a.py", "n": 2},
        {"file": "b.py", "n": 3},
    ]
    groups = loc_shard.group_by_file(findings, lambda f: f["file"])
    assert [[f["n"] for f in g] for g in groups] == [[1, 3], [2]]
