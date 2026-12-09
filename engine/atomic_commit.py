#!/usr/bin/env python3
"""atomic_commit.py — the commit-condom's limits, applied where the commit is made.

commit-condom already refuses a fat commit at the push proxy: too many files, too
many changed lines, a subject that is not conventional. That check is late — an
agent that commits nine files in one go discovers the rule only after the work is
done and the branch is dirty, and the fix for it is manual splitting.

This module moves the same rule to the moment of the commit, in the terms the
proxy already uses (`max_files_per_commit`, `max_diff_lines` from the policy
file), and splits what it can:

    install_hook(worktree)      pre-commit hook that refuses a fat staged set
    commit_atomic(worktree, …)  stage nothing, commit the dirty tree in atomic
                                batches with conventional subjects
    check_staged(worktree, …)   the hook's actual test, callable directly

The fallback limits are commit-condom's own defaults. When a policy file is
present its numbers win — one source of truth, checked twice.

The splitter can cut between files, not through one. A single file bigger than
the line budget is therefore refused by the gate like any other oversized commit:
the operator splits the change by hand, or overrides the policy explicitly. The
refusal is raised with the gate's own reason, never swallowed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX_FILES = 2
DEFAULT_MAX_LINES = 400

CONVENTIONAL = re.compile(
    r"^(feat|fix|refactor|test|docs|chore|perf|build|ci|style|revert)"
    r"(\([\w./\-]+\))?: \S")

#: What must never ride into a commit. Deliberately conservative patterns: a
#: false positive costs one message, a false negative publishes a credential.
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\boc_sk_[A-Za-z0-9]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bsk-(?:live|test)-[A-Za-z0-9]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
)


def _git(worktree: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(worktree), capture_output=True,
                          text=True, timeout=300)


def find_policy(start: Path | None = None) -> Path | None:
    """The nearest commit-condom policy file, if any is configured."""
    explicit = os.environ.get("CC_POLICY")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    for candidate in (Path(start or Path.cwd()) / "policy.json",
                      Path.home() / ".config/commit-condom/policy.json",
                      Path.home() / "Roni_workspace/commit-condom/policy.json"):
        if candidate.is_file():
            return candidate
    return None


def limits(policy_path: Path | None = None) -> tuple[int, int]:
    """(max files, max changed lines) from the policy, or the proxy's defaults."""
    path = policy_path if policy_path is not None else find_policy()
    if path is None:
        return DEFAULT_MAX_FILES, DEFAULT_MAX_LINES
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return DEFAULT_MAX_FILES, DEFAULT_MAX_LINES
    files = int(data.get("max_files_per_commit") or DEFAULT_MAX_FILES)
    lines = int(data.get("max_diff_lines") or DEFAULT_MAX_LINES)
    return files, lines


def _numstat(worktree: Path, cached: bool) -> list[tuple[str, int]]:
    args = ["diff", "--numstat"]
    if cached:
        args.insert(1, "--cached")
    done = _git(worktree, *args)
    if done.returncode != 0:
        return []
    out: list[tuple[str, int]] = []
    for line in done.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        added, deleted, path = parts
        # `-` is a binary file: it has no line count, and a binary in an atomic
        # batch is a decision the operator should make, so weigh it as the budget.
        weight = (int(added) + int(deleted)) if added.isdigit() and deleted.isdigit() else 1_000_000
        out.append((path, weight))
    return out


def staged_changes(worktree: Path) -> list[tuple[str, int]]:
    return _numstat(worktree, cached=True)


def working_changes(worktree: Path) -> list[tuple[str, int]]:
    """Every path the tree disagrees with HEAD about, staged or not."""
    seen: dict[str, int] = {}
    for path, weight in _numstat(worktree, cached=False):
        seen[path] = weight
    for path, weight in _numstat(worktree, cached=True):
        seen[path] = max(seen.get(path, 0), weight)
    untracked = _git(worktree, "ls-files", "--others", "--exclude-standard")
    for path in untracked.stdout.splitlines():
        seen.setdefault(path.strip(), 1)
    return sorted(seen.items())


def scan_secrets(worktree: Path, paths: list[str]) -> list[str]:
    """Paths whose added lines match a credential pattern."""
    hits: list[str] = []
    for path in paths:
        try:
            text = (worktree / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if any(p.search(text) for p in SECRET_PATTERNS):
            hits.append(path)
    return hits


def subject_of(message: str) -> str:
    return (message.strip().splitlines() or [""])[0]


def violation(files: int, lines: int, subject: str,
              max_files: int, max_lines: int) -> str | None:
    if files > max_files:
        return f"{files} files staged (commit-condom allows {max_files})"
    if lines > max_lines:
        return f"{lines} changed lines staged (commit-condom allows {max_lines})"
    if subject and not CONVENTIONAL.match(subject):
        return (f"subject {subject!r} is not conventional "
                "(`type(scope): what`, type in feat/fix/refactor/test/docs/chore/"
                "perf/build/ci/style/revert)")
    return None


def check_staged(worktree: Path, subject: str = "",
                 policy_path: Path | None = None) -> str | None:
    """The hook's test: the reason a commit must not happen, or None."""
    max_files, max_lines = limits(policy_path)
    changes = staged_changes(worktree)
    reason = violation(len(changes), sum(w for _, w in changes), subject,
                       max_files, max_lines)
    if reason:
        return reason
    secrets = scan_secrets(worktree, [p for p, _ in changes])
    if secrets:
        return f"credential-looking content in {', '.join(secrets[:3])}"
    return None


def _chunk(changes: list[tuple[str, int]], max_files: int, max_lines: int) -> list[list[str]]:
    """Group paths so each group is inside both budgets."""
    out: list[list[str]] = []
    group: list[str] = []
    total = 0
    for path, weight in changes:
        alone = weight > max_lines
        if group and (len(group) >= max_files or total + weight > max_lines or alone):
            out.append(group)
            group, total = [], 0
        group.append(path)
        total += weight
    if group:
        out.append(group)
    return out


def commit_atomic(worktree: Path, message: str, policy_path: Path | None = None,
                  dry_run: bool = False) -> list[str]:
    """Commit the dirty tree in atomic batches; returns the commit subjects.

    The caller's message seeds the subject. Every batch after the first gains a
    ` (n/N)` suffix so the series reads as one change and still satisfies the
    conventional-subject rule.
    """
    max_files, max_lines = limits(policy_path)
    changes = working_changes(worktree)
    if not changes:
        return []
    base = subject_of(message) or "chore: apply step"
    if not CONVENTIONAL.match(base):
        base = f"chore: {base}" if not base.startswith("chore") else base
    groups = _chunk(changes, max_files, max_lines)
    subjects: list[str] = []
    for index, group in enumerate(groups, start=1):
        subject = base if len(groups) == 1 else f"{base} ({index}/{len(groups)})"
        subjects.append(subject)
        if dry_run:
            continue
        add = _git(worktree, "add", "--", *group)
        if add.returncode != 0:
            raise RuntimeError(f"git add failed: {add.stderr.strip()[:200]}")
        secrets = scan_secrets(worktree, group)
        if secrets:
            _git(worktree, "reset", "--", *group)
            raise RuntimeError(f"refusing to commit credential-looking content: {secrets[:3]}")
        commit = _git(worktree, "commit", "-m", subject, "--", *group)
        if commit.returncode != 0:
            raise RuntimeError(f"git commit failed: "
                               f"{(commit.stderr or commit.stdout).strip()[:300]}")
    return subjects


HOOK = """#!/bin/sh
# commit-condom limits, applied at commit time (engine/atomic_commit.py).
exec {python} {module} --check-staged --worktree .
"""

#: Used when the repository already has hooks somewhere else (`core.hooksPath`
#: is how agents on this box wire commit-condom globally). Our gate runs first,
#: then the hook that was already in force — chaining, because overwriting the
#: operator's gate to install ours would trade one blind spot for another, and
#: setting `core.hooksPath` over it would silently disable their policy.
HOOK_CHAIN = """#!/bin/sh
# commit-condom limits, applied at commit time (engine/atomic_commit.py),
# then handed to the hook this repository already used.
{python} {module} --check-staged --worktree . || exit $?
if [ -x {previous} ]; then
    exec {previous} "$@"
fi
exit 0
"""


def _git_out(worktree: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(worktree), *args],
                          capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def effective_hooks_dir(worktree: Path) -> Path:
    """Where git will really look for hooks — `core.hooksPath` wins."""
    path = _git_out(worktree, "rev-parse", "--git-path", "hooks")
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (worktree / candidate)
    return candidate.resolve()


def install_hook(worktree: Path) -> Path:
    """Write a pre-commit hook that enforces the same budgets as the proxy.

    If the repository already points `core.hooksPath` somewhere (a global
    commit-condom gate does exactly that), writing into `.git/hooks` produces a
    hook git never runs. In that case a chained hook goes into a repository-local
    hooks dir and the existing hook is exec'd after it.
    """
    worktree = Path(worktree).resolve()
    module = Path(__file__).resolve()
    shared = _git_out(worktree, "config", "--get", "core.hooksPath")
    if shared:
        previous = Path(shared).expanduser()
        if not previous.is_absolute():
            previous = (worktree / previous)
        previous = (previous / "pre-commit").resolve()
        hooks = Path(_git_out(worktree, "rev-parse", "--absolute-git-dir")) / "orch-hooks"
        hooks.mkdir(parents=True, exist_ok=True)
        hook = hooks / "pre-commit"
        hook.write_text(HOOK_CHAIN.format(python=sys.executable, module=module,
                                          previous=previous), encoding="utf-8")
        hook.chmod(0o755)
        subprocess.run(["git", "-C", str(worktree), "config", "--local",
                        "core.hooksPath", str(hooks)], capture_output=True, text=True)
        return hook

    hooks = effective_hooks_dir(worktree)
    hooks.mkdir(parents=True, exist_ok=True)
    hook = hooks / "pre-commit"
    hook.write_text(HOOK.format(python=sys.executable, module=module), encoding="utf-8")
    hook.chmod(0o755)
    return hook


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="atomic commit enforcement")
    ap.add_argument("--check-staged", action="store_true")
    ap.add_argument("--worktree", default=".")
    ap.add_argument("--message", default="")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--commit", action="store_true", help="split the dirty tree into commits")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--install-hook", action="store_true")
    args = ap.parse_args(argv)

    worktree = Path(args.worktree).resolve()
    policy = Path(args.policy) if args.policy else None

    if args.install_hook:
        print(install_hook(worktree))
        return 0
    if args.commit:
        print("\n".join(commit_atomic(worktree, args.message, policy, args.dry_run)))
        return 0
    reason = check_staged(worktree, subject_of(args.message), policy)
    if reason:
        print(f"commit-condom: refused — {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
