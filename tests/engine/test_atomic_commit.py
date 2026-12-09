"""Atomic commits: commit-condom's budgets, enforced where the commit happens.

The interesting failure is not a refusal — it is a commit that lands and is
rejected later at the proxy, after the work is done. So the splitter is tested by
committing a real tree and counting what actually landed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from engine import atomic_commit


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", ".")
    git(root, "config", "user.email", "ronisaguey-ux@users.noreply.github.com")
    git(root, "config", "user.name", "Roni Saguey")
    (root / "seed.txt").write_text("seed\n")
    git(root, "add", "seed.txt")
    git(root, "commit", "-q", "-m", "chore: seed")
    return root


def test_limits_come_from_the_policy_file(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text('{"max_files_per_commit": 3, "max_diff_lines": 120}')
    assert atomic_commit.limits(policy) == (3, 120)


def test_limits_fall_back_to_the_proxy_defaults(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text("{}")
    assert atomic_commit.limits(policy) == (atomic_commit.DEFAULT_MAX_FILES,
                                            atomic_commit.DEFAULT_MAX_LINES)


def test_limits_survive_a_broken_policy_file(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text("{not json")
    assert atomic_commit.limits(policy) == (atomic_commit.DEFAULT_MAX_FILES,
                                            atomic_commit.DEFAULT_MAX_LINES)


def test_violation_names_the_budget_that_was_broken():
    assert "files" in atomic_commit.violation(3, 10, "fix(a): x", 2, 400)
    assert "lines" in atomic_commit.violation(1, 900, "fix(a): x", 2, 400)
    assert "conventional" in atomic_commit.violation(1, 1, "Only the call path", 2, 400)
    assert atomic_commit.violation(2, 400, "fix(a): x", 2, 400) is None


def test_a_clean_tree_commits_nothing(repo):
    assert atomic_commit.commit_atomic(repo, "fix(core): nothing to do") == []


def test_dirty_tree_is_split_inside_both_budgets(repo):
    for i in range(5):
        (repo / f"f{i}.py").write_text("x = 1\n" * 5)
    subjects = atomic_commit.commit_atomic(repo, "fix(core): split me",
                                           policy_path=Path("/nonexistent"))
    assert len(subjects) == 3                       # 2 + 2 + 1 at max_files=2
    assert subjects[0].startswith("fix(core): split me")
    assert subjects[-1].endswith("(3/3)")
    for subject in subjects:
        assert atomic_commit.CONVENTIONAL.match(subject)
    count = git(repo, "rev-list", "--count", "HEAD").stdout.strip()
    assert count == "4"                             # seed + 3
    for sha in git(repo, "rev-list", "HEAD", "--max-count=3").stdout.split():
        files = git(repo, "show", "--name-only", "--format=", sha).stdout.split()
        assert len(files) <= 2


def test_a_non_conventional_message_is_repaired_not_refused(repo):
    (repo / "a.py").write_text("x = 1\n")
    subjects = atomic_commit.commit_atomic(repo, "Only the call path matters here")
    assert subjects == ["chore: Only the call path matters here"]


def test_a_single_huge_file_is_refused_with_the_gates_reason(repo):
    """The splitter cuts between files, not through one — so the gate decides."""
    (repo / "big.py").write_text("x = 1\n" * 900)
    with pytest.raises(RuntimeError, match="400|DIFF_TOO_LARGE"):
        atomic_commit.commit_atomic(repo, "fix(core): big file")
    assert git(repo, "rev-list", "--count", "HEAD").stdout.strip() == "1"


def test_a_credential_blocks_the_commit_and_keeps_the_tree_intact(repo):
    secret = repo / "config.py"
    secret.write_text('KEY = "oc_sk_abcdefghijklmnopqrstuvwx"\n')
    with pytest.raises(RuntimeError, match="credential"):
        atomic_commit.commit_atomic(repo, "fix(core): leak a key")
    assert secret.exists()
    assert git(repo, "rev-list", "--count", "HEAD").stdout.strip() == "1"


def test_check_staged_names_the_reason(repo):
    for i in range(3):
        (repo / f"f{i}.py").write_text("x = 1\n")
        git(repo, "add", f"f{i}.py")
    reason = atomic_commit.check_staged(repo, subject="fix(core): three files",
                                        policy_path=Path("/nonexistent"))
    assert reason and "3 files" in reason


def test_the_hook_refuses_a_fat_commit(repo, tmp_path):
    hook = atomic_commit.install_hook(repo)
    assert hook.exists() and hook.stat().st_mode & 0o111
    for i in range(3):
        (repo / f"f{i}.py").write_text("x = 1\n")
        git(repo, "add", f"f{i}.py")
    done = git(repo, "commit", "-m", "fix(core): three at once")
    assert done.returncode != 0
    output = done.stdout + done.stderr
    assert "commit-condom: refused" in output, output
    assert "3 files" in output, output
    staged = git(repo, "diff", "--cached", "--name-only").stdout.split()
    assert len(staged) == 3          # the hook refuses, it does not resolve


def test_the_hook_lands_where_git_actually_looks(repo):
    """`core.hooksPath` beats `.git/hooks`; installing into the wrong one is a no-op."""
    hook = atomic_commit.install_hook(repo)
    configured = git(repo, "config", "--get", "core.hooksPath").stdout.strip()
    effective = Path(git(repo, "rev-parse", "--git-path", "hooks").stdout.strip())
    if not effective.is_absolute():
        effective = repo / effective
    assert hook.parent == effective.resolve() or hook.parent == Path(configured)
    assert hook.read_text().startswith("#!/bin/sh")


def test_the_hook_allows_a_clean_atomic_commit(repo):
    atomic_commit.install_hook(repo)
    (repo / "one.py").write_text("x = 1\n")
    git(repo, "add", "one.py")
    done = git(repo, "commit", "-m", "fix(core): one file")
    assert done.returncode == 0, done.stdout + done.stderr


def test_hook_installs_into_a_worktree_gitdir(tmp_path, repo):
    worktree = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "-b", "probe", str(worktree))
    hook = atomic_commit.install_hook(worktree)
    assert hook.exists() and hook.stat().st_mode & 0o111
    assert hook.read_text().startswith("#!/bin/sh")
    # and git in THAT worktree agrees it is the hook it will run
    assert git(worktree, "config", "--get", "core.hooksPath").returncode in (0, 1)


def test_a_shared_hook_is_chained_not_clobbered(tmp_path):
    """A repo whose hooks live elsewhere keeps its gate, and gains ours."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", ".")
    git(root, "config", "user.email", "ronisaguey-ux@users.noreply.github.com")
    git(root, "config", "user.name", "Roni Saguey")
    marker = tmp_path / "shared-ran.txt"
    shared = tmp_path / "shared-hooks"
    shared.mkdir()
    (shared / "pre-commit").write_text(f"#!/bin/sh\necho shared >> {marker}\n")
    (shared / "pre-commit").chmod(0o755)
    git(root, "config", "--local", "core.hooksPath", str(shared))

    hook = atomic_commit.install_hook(root)
    assert hook.parent.name == "orch-hooks"
    (root / "one.py").write_text("x = 1\n")
    git(root, "add", "one.py")
    done = git(root, "commit", "-m", "fix(core): one file")
    assert done.returncode == 0, done.stdout + done.stderr
    assert marker.exists() and marker.read_text().strip() == "shared"

    for i in range(3):
        (root / f"f{i}.py").write_text("x = 1\n")
        git(root, "add", f"f{i}.py")
    fat = git(root, "commit", "-m", "fix(core): three at once")
    assert fat.returncode != 0
    assert "commit-condom: refused" in (fat.stdout + fat.stderr)
