"""The audit stage's batching, measured in lines.

The old unit was `BATCH_SIZE` files, which made a five-file batch of generated
constants and a five-file batch of parser identical work. These tests pin the new
contract: the line budget fills a batch, the file count stays a cap, and the
graph-community order is preserved rather than reshuffled.
"""
from __future__ import annotations

import pytest

from engine import audit


@pytest.fixture(autouse=True)
def no_disk(monkeypatch):
    """Sizes come from the fixture, not from the OCULUS checkout."""
    bodies: dict[str, str] = {}

    def fake_read(rel_path: str) -> str:
        return bodies.get(rel_path, "x\n")

    monkeypatch.setattr(audit, "read_file_content", fake_read)
    monkeypatch.setattr(audit, "BATCH_LOC", 100)
    return bodies


def test_a_small_budget_fills_batches_by_lines(no_disk):
    no_disk.update({"a.py": "x\n" * 60, "b.py": "x\n" * 60, "c.py": "x\n" * 60})
    batches = audit._batch_files(["a.py", "b.py", "c.py"], batch_size=5, max_loc=100)
    assert [len(b) for b in batches] == [1, 1, 1]


def test_files_are_packed_until_the_line_budget_is_spent(no_disk):
    no_disk.update({"a.py": "x\n" * 40, "b.py": "x\n" * 40, "c.py": "x\n" * 40})
    batches = audit._batch_files(["a.py", "b.py", "c.py"], batch_size=5, max_loc=100)
    assert [[p for p, _ in b] for b in batches] == [["a.py", "b.py"], ["c.py"]]


def test_the_file_cap_still_applies(no_disk):
    names = [f"f{i}.py" for i in range(7)]
    no_disk.update({n: "x\n" for n in names})
    batches = audit._batch_files(names, batch_size=5, max_loc=10_000)
    assert [len(b) for b in batches] == [5, 2]


def test_a_file_over_the_budget_gets_its_own_batch(no_disk):
    no_disk.update({"big.py": "x\n" * 500, "small.py": "x\n"})
    batches = audit._batch_files(["big.py", "small.py"], batch_size=5, max_loc=100)
    assert [[p for p, _ in b] for b in batches] == [["big.py"], ["small.py"]]


def test_graph_communities_are_kept_in_order(no_disk):
    class FakeGraph:
        def has_data(self):
            return True

        def get_file_nodes(self, rel_path):
            return [{"community": {"a.py": 2, "b.py": 1, "c.py": 1}[rel_path]}]

    no_disk.update({"a.py": "x\n", "b.py": "x\n", "c.py": "x\n"})
    batches = audit._batch_files_with_graph(["a.py", "b.py", "c.py"], 5, FakeGraph(), 10_000)
    # community 1 first (b, c in the order they arrived), then community 2.
    assert [p for batch in batches for p, _ in batch] == ["b.py", "c.py", "a.py"]


def test_no_graph_falls_back_to_plain_loc_batches(no_disk):
    no_disk.update({"a.py": "x\n", "b.py": "x\n"})
    batches = audit._batch_files_with_graph(["a.py", "b.py"], 5, None, 10_000)
    assert [[p for p, _ in b] for b in batches] == [["a.py", "b.py"]]
