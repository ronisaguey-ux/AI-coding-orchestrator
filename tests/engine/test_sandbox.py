"""The sandbox: what this host can contain, and what the wrapper actually does.

Two claims need evidence. One is that a tier is only reported after it has run
something. The other is that the cage really holds — a bwrap command that merely
looks right in a string is a sandbox in the same way a lock icon is a lock.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from engine import sandbox


def test_check_reports_only_probed_tiers():
    status = sandbox.check()
    assert status.tier in sandbox.TIERS
    for tier, ok in status.available.items():
        if ok:
            assert tier in sandbox.TIERS
            assert tier != "none"
    if status.tier == "none":
        assert all(not v for v in status.available.values())


def test_wrap_with_none_returns_the_argv_untouched(tmp_path):
    argv = ["echo", "hi"]
    assert sandbox.wrap(argv, tmp_path, tier="none") == argv


def test_auto_with_no_tier_raises_instead_of_running_bare(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "check",
                        lambda: sandbox.Status(tier="none", available={}, reasons={}))
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox.wrap(["echo", "hi"], tmp_path)


def test_required_tier_that_is_missing_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox.shutil, "which",
                        lambda name: None if name == "bwrap" else "/usr/bin/unshare")
    monkeypatch.setattr(sandbox, "check",
                        lambda: sandbox.Status(tier="none",
                                               available={"bwrap": False, "unshare": False},
                                               reasons={}))
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox.wrap(["echo", "hi"], tmp_path, tier="bwrap")


def test_unknown_tier_is_a_programming_error(tmp_path):
    with pytest.raises(ValueError):
        sandbox.wrap(["echo"], tmp_path, tier="chroot")


def test_bwrap_command_keeps_the_worktree_writable_and_the_root_read_only(tmp_path):
    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap is not installed here")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    command = sandbox.wrap(["true"], worktree, tier="bwrap")
    text = " ".join(command)
    assert "--ro-bind / /" in text
    assert f"--bind {worktree} {worktree}" in text
    # the worktree bind must come after any /tmp bind, or the board is hidden
    assert command.index(str(worktree)) > command.index("/tmp")


def test_bwrap_severs_the_network_on_request(tmp_path):
    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap is not installed here")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    command = sandbox.wrap(["true"], worktree, tier="bwrap", allow_network=False)
    assert "--unshare-net" in command


@pytest.mark.skipif(not shutil.which("bwrap"), reason="bubblewrap is not installed here")
def test_the_cage_holds_where_it_matters(tmp_path):
    """Drive it: write inside the worktree, refuse a write outside it."""
    worktree = tmp_path / "wt"
    worktree.mkdir()

    inside = subprocess.run(
        sandbox.wrap(["sh", "-c", f"echo ok > {worktree}/inside.txt"], worktree, tier="bwrap"),
        capture_output=True, text=True, timeout=60)
    assert inside.returncode == 0, inside.stderr
    assert (worktree / "inside.txt").read_text().strip() == "ok"

    # HOME is under the read-only root: this is the write that matters.
    protected = Path.home() / ".cage-escape-probe.txt"
    escape = subprocess.run(
        sandbox.wrap(["sh", "-c", f"echo nope > {protected}"], worktree, tier="bwrap"),
        capture_output=True, text=True, timeout=60)
    assert escape.returncode != 0, "the cage let a write through to the host"
    assert not protected.exists()

    # And a path in the host's /tmp is not the host's /tmp: nothing lands.
    outside = tmp_path / "outside.txt"
    subprocess.run(
        sandbox.wrap(["sh", "-c", f"echo nope > {outside}"], worktree, tier="bwrap"),
        capture_output=True, text=True, timeout=60)
    assert not outside.exists(), "a write escaped the private /tmp onto the host"


@pytest.mark.skipif(not shutil.which("bwrap"), reason="bubblewrap is not installed here")
def test_status_reports_a_usable_tier_on_this_host():
    status = sandbox.check()
    if not status.caged:
        pytest.skip(f"no tier on this host: {status.reasons}")
    assert status.as_dict()["caged"] is True
