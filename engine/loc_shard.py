#!/usr/bin/env python3
"""loc_shard.py — partition work by lines of code, not by file count.

Counting files is the wrong unit and it shows in the queue: five files can be
forty lines of generated constants or four thousand lines of parser, and a
batcher that treats them alike hands one agent a coffee break and the next a
marathon. Every partition here is measured in lines, so a shard is a quantity of
work rather than a quantity of filenames.

Two shapes, because the two stages disagree about what they hold:

    batches(items, max_loc, loc_of)         audit stage — greedy, order kept
    balance(items, parts, weight_of)        cross-eval — least-loaded first

`batches` preserves the caller's order because the audit flattens graph
communities through it and adjacency is what keeps a module's files together.
`balance` reorders, because the findings arrive grouped by file and the only
thing that matters is how much code each subagent has to read.

A file whose size cannot be read weighs `UNKNOWN_LOC` — never zero: an unreadable
file is not free, and a zero would let a batch absorb all of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")

#: A file that cannot be measured still costs a read. One screenful is the
#: cheapest honest guess; anything lower lets a batch swallow unlimited files.
UNKNOWN_LOC = 40

#: Below this, packing by LOC and packing by files are the same answer, and the
#: extra bookkeeping only makes the batch boundaries surprising.
MIN_BATCH_LOC = 1


def count_loc(text: str) -> int:
    """Lines in `text`, counting a trailing line without a newline."""
    if not text:
        return 0
    n = text.count("\n")
    return n if text.endswith("\n") else n + 1


def file_loc(path: str | Path) -> int:
    """Lines in `path`; `UNKNOWN_LOC` when it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return count_loc(fh.read())
    except OSError:
        return UNKNOWN_LOC


def batches(items: Sequence[T], max_loc: int, loc_of: Callable[[T], int],
            max_items: int | None = None) -> list[list[T]]:
    """Greedy sequential batches of at most `max_loc` lines.

    Order is the caller's. A single item over the budget still gets a batch of
    its own rather than being silently dropped or merged into a neighbour that
    would then be twice the budget.
    """
    if max_loc < MIN_BATCH_LOC:
        raise ValueError(f"max_loc must be >= {MIN_BATCH_LOC}, got {max_loc}")
    out: list[list[T]] = []
    current: list[T] = []
    total = 0
    for item in items:
        weight = max(1, int(loc_of(item)))
        if current and (total + weight > max_loc or (max_items and len(current) >= max_items)):
            out.append(current)
            current, total = [], 0
        current.append(item)
        total += weight
    if current:
        out.append(current)
    return out


def balance(items: Sequence[T], parts: int, weight_of: Callable[[T], int]) -> list[list[T]]:
    """`parts` buckets, each as close to total_weight / parts as greedy gets.

    Heaviest first into the lightest bucket. Ties break on the item's index so a
    re-run produces the same partition — a resume that reshuffles its chunks
    would re-evaluate work that was already paid for.
    """
    if parts <= 0:
        raise ValueError("parts must be positive")
    weighted = sorted(((max(1, int(weight_of(it))), i, it) for i, it in enumerate(items)),
                      key=lambda w: (-w[0], w[1]))
    out: list[list[T]] = [[] for _ in range(parts)]
    loads = [0] * parts
    for weight, _, item in weighted:
        target = min(range(parts), key=lambda b: (loads[b], b))
        out[target].append(item)
        loads[target] += weight
    return out


def group_by_file(items: Iterable[T], file_of: Callable[[T], str]) -> list[list[T]]:
    """Findings grouped by the file they point at, groups in first-seen order.

    Splitting a file's findings across subagents is how the same function gets
    two half-diagnoses; keeping them together costs nothing and makes the
    LOC weight of a group meaningful.
    """
    order: list[str] = []
    groups: dict[str, list[T]] = {}
    for item in items:
        key = file_of(item) or ""
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)
    return [groups[k] for k in order]
