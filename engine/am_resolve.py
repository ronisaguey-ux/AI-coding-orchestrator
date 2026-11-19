"""am_resolve.py — finish a wave patch whose hunks the trunk has partly landed.

A wave runs on the box against the trunk as it was when the wave started. By the
time the wave is integrated, other work may already have landed the same fix —
especially in a loop where every wave touches the same readers. Stopping on that
conflict throws away the rest of the wave; forcing it duplicates code.

So each conflict is decided on evidence: a hunk whose non-comment lines are all
already in the file is a duplicate and HEAD wins; anything else keeps both sides,
because a real fix silently dropped is worse than a merge that needs a look.
"""
from __future__ import annotations

import os
import re
import subprocess

CONFLICT = re.compile(r"<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)


def _git(cwd: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def _conflicted(cwd: str) -> list[str]:
    return _git(cwd, "diff", "--name-only", "--diff-filter=U").stdout.split()


def _resolve(path: str) -> str:
    text = open(path, encoding="utf-8").read()
    verdicts: list[str] = []

    def repl(match: re.Match) -> str:
        head, incoming = match.group(1), match.group(2)
        code = [line for line in incoming.splitlines() if line.strip() and not line.strip().startswith("//")]
        if code and all(line in text for line in code):
            verdicts.append("duplicate")
            return head
        verdicts.append("combined")
        return head + incoming

    open(path, "w", encoding="utf-8").write(CONFLICT.sub(repl, text))
    return ",".join(verdicts) or "none"


def finish_am(cwd: str, limit: int = 400) -> tuple[bool, list[str]]:
    """Drive the in-progress `git am` in `cwd` to its end; returns (completed, notes)."""
    notes: list[str] = []
    for _ in range(limit):
        for path in _conflicted(cwd):
            notes.append(f"{path}: {_resolve(os.path.join(cwd, path))}")
            _git(cwd, "add", path)
        cont = _git(cwd, "am", "--continue")
        if cont.returncode == 0:
            continue
        text = cont.stdout + cont.stderr
        if "No changes" in text:
            notes.append("skipped: nothing left to apply")
            _git(cwd, "am", "--skip")
            continue
        if "Patch failed" in text or "CONFLICT" in text:
            continue
        notes.append(text.strip()[-200:])
        return False, notes
    return True, notes
