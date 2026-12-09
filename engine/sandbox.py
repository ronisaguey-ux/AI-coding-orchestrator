#!/usr/bin/env python3
"""sandbox.py — run an agent process inside the strongest cage this host has.

A CLI agent is an unattended process with write access to a checkout, a shell,
and a model telling it what to do. The checkout is the only thing it should be
able to touch. This module is the same question shengcun asks of a scan, ported
to a different subject: what can actually contain this process, right now?

Tiers, strongest first, each one *probed* rather than assumed:

    bwrap    bubblewrap — user namespace, read-only root, only the worktree
             writable, no host devices beyond a minimal /dev.
    unshare  `unshare -m -p` — mount and PID namespace; the worktree stays
             writable and the rest of the filesystem is still visible, so it
             hides processes and mounts but not files.
    none     no cage. Honest, and only acceptable when the caller says so.

`required=True` (or `ORCH_SANDBOX=required`) turns "no tier" into an exception
instead of a silently bare run: a sandbox that degrades to nothing while the
operator believes it is on is worse than no sandbox at all.

Network stays on by default because an agent that cannot reach its model is not
an agent. `allow_network=False` produces the fully severed tier and is what a
step that only reads and edits files should use.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ("bwrap", "unshare", "none")

#: Probe command per tier. It must be cheap, side-effect free, and it must fail
#: loudly on a host that forbids user namespaces — which is exactly the host
#: where a "sandbox" flag would otherwise do nothing.
PROBES = {
    "bwrap": lambda bwrap: [bwrap, "--ro-bind", "/", "/", "--dev", "/dev",
                            "--proc", "/proc", "--tmpfs", "/tmp", "--die-with-parent",
                            "true"],
    "unshare": lambda unshare: [unshare, "-m", "-p", "-f", "--mount-proc", "true"],
}


class SandboxUnavailable(RuntimeError):
    """No tier can contain the process and the caller demanded one."""


@dataclass
class Status:
    tier: str
    available: dict[str, bool] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def caged(self) -> bool:
        return self.tier != "none"

    def as_dict(self) -> dict:
        return {"tier": self.tier, "caged": self.caged,
                "available": dict(self.available), "reasons": dict(self.reasons)}


def _probe(command: list[str]) -> tuple[bool, str]:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)[:200]
    if done.returncode == 0:
        return True, "ok"
    return False, (done.stderr.strip() or f"exit {done.returncode}")[:200]


def check() -> Status:
    """Probe every tier. Never reports a tier that has not just run something."""
    status = Status(tier="none")
    for tier in TIERS[:-1]:
        binary = shutil.which(tier)
        if not binary:
            status.available[tier] = False
            status.reasons[tier] = "binary not installed"
            continue
        ok, reason = _probe(PROBES[tier](binary))
        status.available[tier] = ok
        status.reasons[tier] = reason
    for tier in TIERS:
        if status.available.get(tier):
            status.tier = tier
            break
    return status


def wrap(argv: list[str], worktree: Path, tier: str | None = None,
         allow_network: bool = True, extra_rw: tuple[str, ...] = ()) -> list[str]:
    """Return `argv` wrapped in the strongest available cage.

    Raises SandboxUnavailable when the resolved tier is `none` — callers that
    accept a bare run pass `tier="none"` explicitly rather than relying on a
    failure to install bubblewrap.
    """
    status = check()
    chosen = tier or status.tier
    if chosen not in TIERS:
        raise ValueError(f"unknown sandbox tier {chosen!r}; expected one of {TIERS}")
    if chosen == "none":
        if tier == "none":
            return list(argv)
        raise SandboxUnavailable(
            "no sandbox tier is available (bwrap/unshare both failed); "
            f"reasons: {status.reasons}")

    worktree = Path(worktree).resolve()
    scratch = worktree.parent / f".scratch-{worktree.name}"

    if chosen == "bwrap":
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise SandboxUnavailable("bwrap selected but not installed")
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / "tmp").mkdir(parents=True, exist_ok=True)
        command = [
            bwrap, "--die-with-parent",
            "--unshare-user", "--unshare-pid", "--unshare-uts", "--unshare-ipc",
            "--ro-bind", "/", "/",
            "--dev", "/dev", "--proc", "/proc",
            # /tmp is a fresh tmpfs, and the two writable trees are bound INTO
            # it afterwards. Order matters: binding the worktree first and then
            # covering /tmp with a tmpfs hides the board, and binding /tmp from
            # the host instead would leave every path under it writable — the
            # cage would hold everywhere except where the tests live.
            "--tmpfs", "/tmp",
            "--bind", str(worktree), str(worktree),
            "--bind", str(scratch), str(scratch),
            "--setenv", "TMPDIR", str(scratch / "tmp"),
        ]
        # An agent CLI keeps its credentials and its session state in HOME. Those
        # few trees stay writable — a cage the agent cannot authenticate inside
        # is a cage whose only outcome is a failed run — and nothing else in HOME
        # is, because `--ro-bind / /` already made it read-only.
        for path in (Path.home() / ".config", Path.home() / ".cache",
                     Path.home() / ".local/state", Path.home() / ".local/share"):
            if path.exists():
                command += ["--bind", str(path), str(path)]
        for path in extra_rw:
            # A bind source that does not exist yet is not an error, it is the
            # lane's build directory before the first build. bwrap refuses a
            # missing source outright, which would fail the agent before it ran.
            Path(path).mkdir(parents=True, exist_ok=True)
            command += ["--bind", str(path), str(path)]
        command += ["--setenv", "HOME", str(Path.home()), "--"]
        if not allow_network:
            command.insert(1, "--unshare-net")
        return command + list(argv)

    unshare = shutil.which("unshare")
    if not unshare:
        raise SandboxUnavailable("unshare selected but not installed")
    command = [unshare, "--mount", "--pid", "--fork", "--mount-proc"]
    if not allow_network:
        command.insert(1, "--net")
    return command + list(argv)


__all__ = ["check", "wrap", "Status", "SandboxUnavailable", "TIERS"]
