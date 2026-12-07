#!/usr/bin/env python3
"""plan_from_losses.py — build the lane plan from the loss dump, not from a table.

`plan_from_loop.py` converts `unsolved.md`, which is written by hand and goes
stale the moment a wave lands. This reads the guard's own loss lines for the
corpora that exist *right now* (`RG_LOSSES=1`), clusters them by the shape the
missing value has and by the source line the event sits on, and writes the same
`steps` schema the orchestrator executes. Every step then names the losing
files and lines, so a lane starts from evidence instead of from a construct name.

    python3 tools/plan_from_losses.py --repo /tmp/rg-wt2 \
        --binary .../rust-graph --root /tmp/opencode/sweep-local --out /tmp/opencode/orch/plan.json

A cluster of one is still a real loss, so singles are kept when `--min` allows
it; the priority is the row count, which is what the lanes are ordered by.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
from pathlib import Path

CORPORA = ("js", "ts", "python", "rust", "kotlin", "scala", "swift", "csharp", "java", "go")
LOSS = re.compile(r"^loss\t(?P<path>[^\t]+)\t(?P<kind>\w+)\t(?P<detail>.*)$")
LINE = re.compile(r"line (?P<line>\d+)")
VALUE = re.compile(r"value (?P<value>.*?); found")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:56] or "item"


def atoms(value: str, take: int = 3) -> str:
    parts = [part.strip() for part in re.split(r"[\[\],]", value) if part.strip()][:take]
    return " ".join(parts) if parts else "(empty)"


def head(source: str, line: int) -> str:
    lines = source.splitlines()
    if not (0 < line <= len(lines)):
        return "(no line)"
    text = lines[line - 1].strip()
    out = []
    for char in text:
        if char.isalnum() or char in "_$.:()[]{}<>=|&?":
            out.append(char)
        elif out and char.isspace():
            break
        elif char.isspace():
            continue
        else:
            break
    return "".join(out)[:18] or "(punctuation)"


def rows(binary: str, corpus: Path) -> list[dict]:
    result = subprocess.run([binary, "build", str(corpus), "--no-cache"],
                            capture_output=True, text=True,
                            env={**os.environ, "RG_LOSSES": "1", "RG_AUDIT": "1"})
    out = []
    for line in result.stderr.splitlines():
        match = LOSS.match(line)
        if not match:
            continue
        detail = match.group("detail")
        found_line = LINE.search(detail)
        value = VALUE.search(detail)
        out.append({
            "path": match.group("path"),
            "kind": match.group("kind"),
            "line": int(found_line.group("line")) if found_line else 0,
            "value": value.group("value") if value else "",
            "detail": detail,
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--root", default="/tmp/opencode/sweep-local")
    parser.add_argument("--out", required=True)
    parser.add_argument("--corpus", action="append", choices=CORPORA)
    parser.add_argument("--min", type=int, default=1, help="smallest cluster to emit")
    parser.add_argument("--gate", default="", help="the numbers a fix must not raise")
    args = parser.parse_args()

    steps: list[dict] = []
    for corpus in args.corpus or list(CORPORA):
        root = Path(args.root) / corpus
        if not root.is_dir():
            print(f"skip {corpus}: no corpus at {root}", flush=True)
            continue
        grouped: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
        for row in rows(args.binary, root):
            shape = f"{atoms(row['value'])} @ {head((root / row['path']).read_text(errors='replace'), row['line'])}"
            grouped[(row["kind"], shape, corpus)].append(row)
        for (kind, shape, lang), items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            if len(items) < args.min:
                continue
            where = ", ".join(f"`{row['path']}:{row['line']}`" for row in items[:4])
            wanted = items[0]["value"] or "(a check with no value: symbol/import/call/var)"
            steps.append({
                "finding_id": slug(f"{lang}-{kind}-{shape}"),
                "cluster": slug(f"{lang}:{kind}-{shape}"),
                "title": f"{lang.upper()}: {kind} {shape}",
                "files": [f"{row['path']}:{row['line']}" for row in items[:5]],
                "finding": (
                    f"{len(items)} row(s) in the {lang} corpus want `{wanted}`. "
                    f"Smallest examples: {where}. The detail line for the first is: {items[0]['detail'][:400]}"
                ),
                "fix": (
                    "Reduce the smallest example to a file that still loses on its own, read both readers for the "
                    "exact line, decide from the language's semantics which reader is wrong, patch that reader, then "
                    "re-measure all four corpora. A fix that raises any corpus is reverted."
                    + (f" Gate: {args.gate}." if args.gate else "")
                ),
                "priority": len(items),
            })
    payload = {"steps": steps}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1))
    print(f"wrote {len(steps)} steps to {args.out}")
    for step in steps[:10]:
        print(f"  {step['priority']:3d}  {step['title'][:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
