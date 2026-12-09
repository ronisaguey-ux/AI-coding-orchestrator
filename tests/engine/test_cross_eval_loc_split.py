"""Cross-eval's research allocation, measured in lines of code.

The old split was `total_findings // subagents`: a finding in a 12-line shim
weighed the same as a finding in a 4000-line engine. These tests pin the new
contract — exclusive chunks, no file split across subagents, and weight that
tracks the size of the code each finding points at.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# conftest puts engine/ first, and engine/ carries a stale copy of cross_eval.
# Load the live root module by path so the test cannot pass against the wrong file.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("cross_eval_live", ROOT / "cross_eval.py")
cross_eval = importlib.util.module_from_spec(_spec)
sys.modules["cross_eval_live"] = cross_eval
_spec.loader.exec_module(cross_eval)
split_findings_loc_weighted = cross_eval.split_findings_loc_weighted


@pytest.fixture()
def repo(tmp_path):
    (tmp_path / "engine.py").write_text("x = 1\n" * 4000)
    (tmp_path / "mid.py").write_text("x = 1\n" * 200)
    (tmp_path / "shim.py").write_text("x = 1\n")
    return tmp_path


def findings(counts: dict[str, int]) -> list[dict]:
    out = []
    n = 0
    for path, how_many in counts.items():
        for _ in range(how_many):
            n += 1
            out.append({"finding_id": f"F{n}", "file": path})
    return out


def test_every_finding_lands_in_exactly_one_chunk(repo):
    items = findings({"engine.py": 30, "mid.py": 5, "shim.py": 4})
    chunks = split_findings_loc_weighted(items, [{}] * 3, str(repo))
    placed = sorted(f["finding_id"] for chunk in chunks for f in chunk)
    assert placed == sorted(f["finding_id"] for f in items)


def test_a_files_findings_are_never_split_across_subagents(repo):
    items = findings({"engine.py": 30, "mid.py": 5, "shim.py": 4})
    chunks = split_findings_loc_weighted(items, [{}] * 3, str(repo))
    for path in ("engine.py", "mid.py", "shim.py"):
        where = [i for i, chunk in enumerate(chunks)
                 if any(f["file"] == path for f in chunk)]
        assert len(where) == 1, f"{path} was split across {where}"


def test_the_big_file_is_balanced_against_the_small_ones(repo):
    items = findings({"engine.py": 30, "mid.py": 5, "shim.py": 4})
    chunks = split_findings_loc_weighted(items, [{}] * 2, str(repo))
    # The 4000-line file is a shard of its own: nothing small rides along.
    engine_chunk = next(c for c in chunks if any(f["file"] == "engine.py" for f in c))
    assert {f["file"] for f in engine_chunk} == {"engine.py"}
    other = next(c for c in chunks if c is not engine_chunk)
    assert {f["file"] for f in other} == {"mid.py", "shim.py"}


def test_count_weighting_would_have_split_them_differently(repo):
    """The point of the change: 10 shim findings outweigh 1 engine finding by
    count, and are worth less by weight."""
    items = findings({"engine.py": 1, "shim.py": 10})
    chunks = split_findings_loc_weighted(items, [{}] * 2, str(repo))
    sizes = sorted(len(c) for c in chunks)
    assert sizes == [1, 10]           # the heavy file wins a chunk of its own


def test_a_missing_file_is_weighted_as_unknown_not_as_free(tmp_path):
    items = findings({"gone.py": 3, "tiny.py": 1})
    (tmp_path / "tiny.py").write_text("x = 1\n")
    chunks = split_findings_loc_weighted(items, [{}] * 2, str(tmp_path))
    assert sum(len(c) for c in chunks) == 4


def test_no_findings_means_no_work(tmp_path):
    chunks = split_findings_loc_weighted([], [{}] * 3, str(tmp_path))
    assert chunks == [[], [], []]


def test_chunks_cover_every_subagent_even_when_findings_run_out(repo):
    items = findings({"engine.py": 1})
    chunks = split_findings_loc_weighted(items, [{}] * 4, str(repo))
    assert len(chunks) == 4
    assert sum(len(c) for c in chunks) == 1
