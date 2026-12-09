#!/usr/bin/env python3
"""orch_agents.py — CLI agent lanes, each in its own git worktree.

The HTTP `LanePool` in `orch_lanes.py` drives chat models that answer with edits
the engine applies to one tree. A CLI agent is a different animal: it reads the
repository, edits files, runs commands and can commit on its own. Ten of those
against a single tree is a lost-index fight, so every lane here gets its own
`git worktree` and its own branch, and the only shared object is the state file,
which is written under one lock.

The merge is deliberately not automatic. A lane commits its own step and pushes
its branch; `integrate()` rebases one branch at a time onto the trunk and pushes,
and a conflicted branch is left standing for a human rather than force-resolved —
concurrent writers that silently overwrite each other are worse than slow ones.

Usage:
    python3 run_agents.py --plan .orch/plan.json --lanes 10 \\
        --repo /tmp/rg-wt2 --trunk main

Nothing in this module talks HTTP, so a dead network cannot park a lane: a lane
is `agy -p` in a worktree, and its failure mode is an exit code.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

try:                                    # `engine.orch_agents` (package import)
    from . import atomic_commit, sandbox
except ImportError:                     # top-level (tests put engine/ on sys.path)
    import atomic_commit                  # type: ignore[no-redef]
    import sandbox                        # type: ignore[no-redef]

AGY = os.environ.get("ORCH_AGY", str(Path.home() / ".local/bin/agy"))
DEFAULT_MODEL = os.environ.get("ORCH_AGENT_MODEL", "gemini-4-hydrogen-medium")

#: How many agent PROCESSES may run at once, across every lane. Lanes exist to
#: isolate work, not to bound the box: `--lanes 0` gives every step its own lane.
#: This cap is the one thing that must stay finite — each agent is a browser, a
#: node runtime and a model call, and forty at once on 14 GB is an OOM, not a win.
MAX_PARALLEL = int(os.environ.get("ORCH_MAX_PARALLEL", "8"))

#: auto = use the strongest cage this host actually has; required = refuse to run
#: an agent without one; off = bare (only for a trusted plan on a trusted box).
SANDBOX_MODE = os.environ.get("ORCH_SANDBOX", "auto")

#: Lanes commit through the same budgets the push proxy enforces.
COMMIT_GATE = os.environ.get("ORCH_COMMIT_GATE", "strict")

# A step is "done" when the lane says it is, and the claim is checked against the
# worktree rather than trusted: a commit must exist on the lane's branch that was
# not on the trunk when the step started. That is the only evidence a CLI agent
# cannot fake by talking.
STEP_TIMEOUT = int(os.environ.get("ORCH_STEP_TIMEOUT", "5400"))


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)


def _git(worktree: Path, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return _run(["git", *args], cwd=worktree, timeout=timeout)


@dataclass
class AgentLane:
    name: str
    worktree: Path
    branch: str
    model: str = DEFAULT_MODEL
    steps: list[dict] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    log: Path | None = None
    sandbox_tier: str = "none"
    network: bool = True
    commit_gate: str = COMMIT_GATE

    def record(self, msg: str) -> None:
        line = f"[{self.name} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.log:
            with self.log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def make_worktrees(repo: Path, count: int, trunk: str, root: Path,
                   gate: str = COMMIT_GATE) -> list[tuple[Path, str]]:
    """One detached worktree + branch per lane, reusing whatever already exists.

    The branch name carries the run id so a second run never inherits the first
    run's commits — a lane that resumed someone else's half-finished branch would
    push work nobody measured.
    """
    root.mkdir(parents=True, exist_ok=True)
    run_id = os.environ.get("ORCH_RUN_ID") or time.strftime("%Y%m%d-%H%M%S")
    out: list[tuple[Path, str]] = []
    for i in range(count):
        name = f"lane{i + 1}"
        path = root / name
        branch = f"orch/{run_id}/{name}"
        if not path.exists():
            # Always branch from what the shared remote has, never from a local
            # `main` that this checkout last saw hours ago: a lane built on a
            # stale trunk measures code nobody else is running.
            _run(["git", "fetch", "github"], cwd=repo, timeout=600)
            base = _run(["git", "rev-parse", f"github/{trunk}"], cwd=repo)
            if base.returncode != 0:
                raise SystemExit(f"cannot resolve {trunk} in {repo}: {base.stderr.strip()[:200]}")
            _run(["git", "worktree", "add", "-b", branch, str(path), base.stdout.strip()], cwd=repo)
            if not path.exists():
                raise SystemExit(f"worktree add failed for {path}")
        else:
            _git(path, "checkout", "-B", branch, trunk)
        if gate == "strict":
            atomic_commit.install_hook(path)
        out.append((path, branch))
    return out


def shard(steps: list[dict], lanes: int) -> list[list[dict]]:
    """Even shards, but never two steps of the same cluster in different lanes.

    `files` is the only grounds the plan gives for conflict avoidance, so steps
    sharing a file go to one lane; the rest are dealt round-robin. Density beats
    theory here: an empty shard is a wasted lane, so the round-robin runs over
    the remaining clusters first.
    """
    by_key: dict[str, list[dict]] = {}
    order: list[str] = []
    for step in steps:
        key = step.get("cluster") or (step.get("files") or ["?"])[0]
        if key not in by_key:
            by_key[key] = []
            order.append(key)
        by_key[key].append(step)
    shards: list[list[dict]] = [[] for _ in range(lanes)]
    for i, key in enumerate(order):
        shards[i % lanes].extend(by_key[key])
    return shards


def prompt_for(step: dict, lane: AgentLane, trunk: str) -> str:
    files = ", ".join(step.get("files") or []) or "(unscoped)"
    return (
        f"You are working in {lane.worktree} on branch {lane.branch}. This worktree is yours alone; "
        f"other lanes are working in other worktrees of the same repository at the same time.\n\n"
        f"Task: {step.get('title', '')}\n"
        f"Cluster/files: {files}\n\n"
        f"Finding: {step.get('finding', '')}\n"
        f"Intended fix: {step.get('fix', '')}\n\n"
        "Your worktree has its own build directory, so your build never fights another lane's:\n"
        f"  CARGO_TARGET_DIR={lane.worktree.parent}/target-{lane.name} ~/.cargo/bin/cargo build --release --features \"deep parser\"\n"
        f"  RG_BIN={lane.worktree.parent}/target-{lane.name}/x86_64-unknown-linux-musl/release/rust-graph "
        "python3 tools/loss_count.py   # the four-corpus table, the only accepted metric\n"
        "  RG_BIN=$RG_BIN rust-graph build <dir> --no-cache --stdout --lexer   # one-pass reader\n"
        "  RG_BIN=$RG_BIN rust-graph build <dir> --no-cache --stdout --deep    # CST reader\n"
        "  RG_LOSSES=1 RG_BIN=$RG_BIN rust-graph build <dir> --no-cache --stdout  # the disagreement lines\n"
        "  corpora: /tmp/opencode/sweep-local/{js,ts,python,rust}\n\n"
        "Rules for this step, in order:\n"
        "1. Reproduce the disagreement in the smallest file that still shows it.\n"
        "2. Decide which side is wrong from the language's semantics, and say so in one line.\n"
        "3. Fix it in place. Small, local patch; match the surrounding style.\n"
        "4. Prove it on the reproduction: the loss line for it must be gone.\n"
        "5. Re-measure the corpora and write the numbers into your final message.\n"
        "6. If the numbers get worse and you cannot fix it properly, revert your patch "
        "(`git checkout -- <files>`) instead of leaving it in.\n\n"
        "Then commit only what this step changed: at most two files, subject "
        "`fix(<lang>): <what>` under 72 characters, and push with "
        f"`git push github HEAD:refs/heads/{lane.branch}` so the integrator can pick it up "
        f"without racing the trunk. Do not merge or rebase onto {trunk} yourself.\n\n"
        "When the step is finished or abandoned, stop and say which."
    )


async def run_lane(lane: AgentLane, state_path: Path, state_lock: asyncio.Lock,
                   sem: asyncio.Semaphore | None = None) -> None:
    lane.log = lane.worktree.parent / f"{lane.name}.log"
    for step in lane.steps:
        if sem is not None:
            async with sem:
                await _run_step(lane, step, state_path, state_lock)
        else:
            await _run_step(lane, step, state_path, state_lock)


async def _run_step(lane: AgentLane, step: dict, state_path: Path,
                    state_lock: asyncio.Lock) -> None:
    fid = step.get("finding_id") or step.get("title", "")
    lane.record(f"start {fid}")
    before = _git(lane.worktree, "rev-parse", "HEAD").stdout.strip()
    # Ten lanes on an eight-core box: without a job cap each build claims every
    # core and the ten together finish slower than two serial ones.
    env = dict(os.environ, ORCH_LANE=lane.name, ORCH_STEP=fid,
               CARGO_BUILD_JOBS=os.environ.get("ORCH_CARGO_JOBS", "2"))
    argv = [AGY, "-p", prompt_for(step, lane, os.environ.get("ORCH_TRUNK", "main")),
            "--model", lane.model, "--dangerously-skip-permissions"]
    try:
        argv = sandbox.wrap(
            argv, lane.worktree, tier=lane.sandbox_tier, allow_network=lane.network,
            extra_rw=(str(lane.worktree.parent / f"target-{lane.name}"),))
    except sandbox.SandboxUnavailable as error:
        # Fail closed, loudly: the step does not run bare just because the box
        # could not build a cage.
        lane.record(f"sandbox refused {fid}: {error}")
        lane.failed.append(fid)
        await _mark(state_path, state_lock, fid, "sandbox-unavailable")
        return
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(lane.worktree),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=STEP_TIMEOUT)
    except asyncio.TimeoutError:
        proc.kill()
        lane.record(f"timeout {fid} after {STEP_TIMEOUT}s")
        lane.failed.append(fid)
        await _mark(state_path, state_lock, fid, "timeout")
        return
    text = out.decode("utf-8", "replace")
    head = _git(lane.worktree, "rev-parse", "HEAD").stdout.strip()
    committed = head != before
    if not committed and lane.commit_gate == "strict":
        # The plan asked for the commit-condom to *force* atomic commits, and an
        # agent that edits without committing leaves the whole rule unenforced.
        # Split the dirty tree here, in the same batches the proxy would demand.
        try:
            subjects = atomic_commit.commit_atomic(
                lane.worktree, f"fix: {step.get('title') or fid}")
        except RuntimeError as error:
            lane.record(f"atomic-commit refused {fid}: {error}")
            lane.failed.append(fid)
            await _mark(state_path, state_lock, fid, "commit-refused")
            return
        if subjects:
            head = _git(lane.worktree, "rev-parse", "HEAD").stdout.strip()
            committed = True
            lane.record(f"atomic {fid}: {len(subjects)} commit(s)")
    # Push whatever the lane committed, from the engine, so a lane that
    # cannot push (no credentials in its sandbox) still lands its work.
    if committed and os.environ.get("ORCH_NO_PUSH"):
        # A box with no credentials still does the work: the commit is the
        # evidence, and the integrator collects branches from the worktree
        # instead of from a remote.
        lane.record(f"green-local {fid} ({head[:8]})")
        lane.done.append(fid)
        await _mark(state_path, state_lock, fid, "green-local")
        with (lane.worktree.parent / f"{lane.name}.out").open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {fid} ===\n{text[-8000:]}\n")
        return
    if committed:
        # Each lane publishes its OWN branch. A single shared inbox ref made the
        # second lane's push a non-fast-forward against the first lane's commit,
        # so lanes raced for one name and all but one lost their work.
        pushed = _git(lane.worktree, "push", "github",
                      f"{lane.branch}:refs/heads/{lane.branch}", timeout=600)
        ok_push = pushed.returncode == 0
        if not ok_push:
            lane.record(f"push retry {fid}: {pushed.stderr.strip()[:120]}")
            pushed = _git(lane.worktree, "push", "github",
                          f"{lane.branch}:refs/heads/{lane.branch}", timeout=600)
            ok_push = pushed.returncode == 0
        lane.record(f"{'green' if ok_push else 'local-only'} {fid} ({head[:8]})")
        # A commit that could not reach the remote is still a finished step: the
        # integrator rebases from the lane's worktree, not from a remote ref. It
        # is called green-local so the report says which it was, not so the work
        # gets thrown away.
        lane.done.append(fid)
        await _mark(state_path, state_lock, fid, "green" if ok_push else "green-local")
    else:
        lane.record(f"no commit {fid}")
        lane.failed.append(fid)
        await _mark(state_path, state_lock, fid, "failed")
    with (lane.worktree.parent / f"{lane.name}.out").open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {fid} ===\n{text[-8000:]}\n")


async def _mark(state_path: Path, lock: asyncio.Lock, fid: str, status: str) -> None:
    async with lock:
        state = {"steps": {}}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text())
            except Exception:
                state = {"steps": {}}
        prev = (state.setdefault("steps", {}) or {}).get(fid) or {}
        state["steps"][fid] = {"status": status, "at": time.time(),
                               "attempts": int(prev.get("attempts") or 0) + 1}
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_path)


async def run(plan: dict, repo: Path, trunks: str, lanes: int, model: str,
              root: Path, state_path: Path, max_parallel: int | None = None,
              sandbox_mode: str | None = None, network: bool = True,
              gate: str | None = None) -> list[AgentLane]:
    """Run the plan across lanes.

    `lanes=0` means one lane per step — the worktree is the isolation, so the
    number of lanes is a merge-conflict question, never a throughput cap. What
    stays capped is the number of agent PROCESSES in flight (`max_parallel`):
    each one is a browser-scale footprint and forty at once is an OOM, not a win.
    """
    steps = plan.get("steps") or []
    if not steps:
        raise SystemExit("plan has no steps")
    if lanes and lanes < 0:
        raise SystemExit("--lanes must be >= 0 (0 = one lane per step)")
    count = lanes or len(steps)
    limit = max_parallel if max_parallel is not None else MAX_PARALLEL
    mode = sandbox_mode if sandbox_mode is not None else SANDBOX_MODE
    gate = gate if gate is not None else COMMIT_GATE

    status = sandbox.check()
    if mode == "required" and not status.caged:
        raise SystemExit(f"ORCH_SANDBOX=required but no tier is available: {status.reasons}")
    tier = status.tier if mode != "off" else "none"

    trees = make_worktrees(repo, count, trunks, root, gate=gate)
    shards = shard(steps, count)
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, limit))
    runners = [AgentLane(f"lane{i + 1}", path, branch, model, shards[i],
                         sandbox_tier=tier, network=network, commit_gate=gate)
               for i, (path, branch) in enumerate(trees)]
    print(f"[agents] {len(steps)} steps over {count} lanes | model={model} | "
          f"sandbox={tier} | max_parallel={limit} | gate={gate}", flush=True)
    if not status.caged and mode != "off":
        print(f"[agents] WARNING: no cage available — {status.reasons}", flush=True)
    await asyncio.gather(*(run_lane(r, state_path, lock, sem) for r in runners))
    return runners


def integrate(repo: Path, lanes: list[AgentLane], trunk: str) -> list[tuple[str, str]]:
    """Rebase each lane branch onto the trunk and push, one at a time.

    A branch that will not rebase is reported, not forced: the lane's work stays
    on its own branch and the trunk keeps whatever it already had.
    """
    results: list[tuple[str, str]] = []
    for lane in lanes:
        if not lane.done:
            results.append((lane.branch, "skipped: nothing green"))
            continue
        fetch = _git(repo, "fetch", "github", timeout=600)
        if fetch.returncode != 0:
            results.append((lane.branch, f"fetch failed: {fetch.stderr.strip()[:80]}"))
            continue
        rebase = _git(lane.worktree, "rebase", f"github/{trunk}", timeout=600)
        if rebase.returncode != 0:
            _git(lane.worktree, "rebase", "--abort")
            results.append((lane.branch, "conflict: left standing"))
            continue
        push = _git(lane.worktree, "push", "github", f"HEAD:{trunk}", timeout=600)
        results.append((lane.branch, "pushed" if push.returncode == 0 else f"push failed: {push.stderr.strip()[:80]}"))
    return results


def cleanup(repo: Path, lanes: list[AgentLane], keep: bool = True) -> None:
    for lane in lanes:
        if keep and lane.done:
            continue
        _git(repo, "worktree", "remove", "--force", str(lane.worktree), timeout=300)
        shutil.rmtree(lane.worktree, ignore_errors=True)
