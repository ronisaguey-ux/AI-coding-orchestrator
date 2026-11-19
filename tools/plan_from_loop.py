#!/usr/bin/env python3
"""plan_from_loop.py — the existing rust-graph plan, in the orchestrator's shape.

The plan already exists: `unsolved.md` carries one table per language, and every
row is a construct with a file count and a smallest example. This converts those
rows into the `steps` the orchestrator executes, so the audit and cross-eval
stages never run — the plan is not being discovered, it is being executed.

What is deliberately NOT converted: the file's final "not solved" section. Those
rows are the ones earlier lanes could not crack with evidence; handing them to a
cheaper agent is how you pay twice for the same wall. They are emitted only with
`--include-hard`.

Usage:
    python3 tools/plan_from_loop.py --unsolved unsolved.md --out .orch/plan.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LANG_HEAD = re.compile(r"^###\s+(JS|TS|PYTHON|RUST)\b[^\n]*?(\d+)\s+fallbacks?", re.I)
ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|")
HARD_HEAD = re.compile(r"^##\s+.*(not solved|unsolved)", re.I)
SECTION_HEAD = re.compile(r"^##\s+")


def slug(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return out[:48] or "item"


def parse(unsolved: Path) -> tuple[list[dict], list[dict]]:
    lang = None
    solvable: list[dict] = []
    hard: list[dict] = []
    in_hard = False

    for raw in unsolved.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if SECTION_HEAD.match(line) and not line.startswith("###"):
            in_hard = bool(HARD_HEAD.match(line))
            lang = None
            continue
        head = LANG_HEAD.match(line)
        if head:
            lang = head.group(1).lower()
            in_hard = False
            continue
        row = ROW.match(line)
        if not row or not lang:
            continue
        count, construct, example = row.group(1), row.group(2).strip(), row.group(3).strip()
        if construct.lower() in ("construct", "---") or set(construct) <= {"-", ":"}:
            continue
        files = []
        for token in re.findall(r"[A-Za-z0-9_./-]+\.(?:js|ts|py|rs)", example):
            if token not in files:
                files.append(token)
        step = {
            "finding_id": f"{lang}-{slug(construct)}",
            "cluster": f"{lang}:{slug(construct)}",
            "title": f"{lang.upper()}: {construct}",
            "files": files or [example] if example else [],
            "finding": (
                f"{count} file(s) in the local {lang} corpus disagree between the one-pass "
                f"reader and the CST reader on this construct. Example given in the plan: {example or 'n/a'}."
            ),
            "fix": (
                "Reduce to the smallest reproduction, decide which reader is wrong from the "
                "language's semantics, patch that reader, and re-measure all four corpora."
            ),
            "priority": min(int(count), 99),
        }
        (hard if in_hard else solvable).append(step)
    return solvable, hard


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unsolved", default="unsolved.md")
    ap.add_argument("--out", default=".orch/plan.json")
    ap.add_argument("--include-hard", action="store_true",
                    help="also emit the rows the file marks as not solved")
    args = ap.parse_args(argv)

    src = Path(args.unsolved)
    if not src.exists():
        print(f"no such plan: {src}", file=sys.stderr)
        return 2
    solvable, hard = parse(src)
    steps = solvable + (hard if args.include_hard else [])
    # Big clusters first: a lane's first step is the one that pays for the lane.
    steps.sort(key=lambda s: -s["priority"])
    seen = set()
    for step in steps:
        base = step["finding_id"]
        n = 2
        while step["finding_id"] in seen:
            step["finding_id"] = f"{base}-{n}"
            n += 1
        seen.add(step["finding_id"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"steps": steps}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(steps)} steps ({len(solvable)} solvable, {len(hard)} hard"
          f"{'' if args.include_hard else ' skipped'})")
    for step in steps[:8]:
        print(f"  {step['finding_id']:<46} {step['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
