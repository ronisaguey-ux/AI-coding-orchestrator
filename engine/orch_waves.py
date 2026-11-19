"""orch_waves.py — checkpointed wave runner: N lanes take one change each, then integrate.

Why waves instead of a per-lane queue: with a queue per lane, every lane drifts
further from the trunk and every integration rebases a branch that has been
building on stale code for hours — so the rebase churn and the conflicts both
grow with the length of the run. A wave gives every lane exactly one item, stops
them all, integrates the whole wave at one checkpoint, and hands out fresh
worktrees off the new trunk before the next wave starts. Each lane therefore
rebases one commit, and a conflict belongs to one wave instead of to the run.

The trunk here is local to the box (`--trunk`, default `main`). Nothing in this
file pushes anywhere: a box with no credentials still does the work, and the
machine that owns the credentials collects the trunk at each checkpoint.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.orch_agents import AGY, STEP_TIMEOUT, AgentLane, _git, _run, prompt_for  # noqa: E402


def fresh_trunk(repo: Path, trunk: str) -> str:
    """Resolve the trunk commit a wave must start from.

    A missing trunk is an abort, not a fallback to HEAD: a lane built on the
    wrong base measures code nobody else is running, and the checkpoint then
    integrates a diff whose parent does not exist.
    """
    head = _run(["git", "rev-parse", "--verify", f"{trunk}^{{commit}}"], cwd=repo)
    if head.returncode != 0:
        raise SystemExit(f"no trunk {trunk!r} in {repo}: {head.stderr.strip()[:200]}")
    return head.stdout.strip()


def wave_worktrees(repo: Path, lanes_dir: Path, wave: int, count: int, trunk: str, base: str) -> list[tuple[Path, str]]:
    """New worktrees, new branches, both named for this wave only.

    Reusing last wave's worktree would carry its build artifacts and a branch
    already merged into the trunk — the lane would "fix" the same bug twice and
    the second commit would be an empty one.
    """
    lanes_dir.mkdir(parents=True, exist_ok=True)
    # Branch names carry the run id so a restart cannot collide with the branches
    # the previous run left behind — and the branch a conflicted wave left
    # standing stays where it is, evidence included.
    run_id = os.environ.get("ORCH_RUN_ID") or time.strftime("%Y%m%d-%H%M%S")
    out: list[tuple[Path, str]] = []
    for i in range(count):
        name = f"w{wave}-lane{i + 1}"
        path = lanes_dir / name
        branch = f"orch/{run_id}/w{wave}/{name}"
        if path.exists():
            _git(repo, "worktree", "remove", "--force", str(path), timeout=300)
            shutil.rmtree(path, ignore_errors=True)
        added = _run(["git", "worktree", "add", "-b", branch, str(path), base], cwd=repo)
        if added.returncode != 0 or not path.exists():
            raise SystemExit(f"worktree add failed for {path}: {added.stderr.strip()[:200]}")
        out.append((path, branch))
    return out


def integrate_wave(repo: Path, trunk: str, lanes: list[AgentLane]) -> list[dict]:
    """Rebase each lane onto the trunk and fast-forward the trunk to it.

    A branch that will not rebase is reported and left standing: forcing it would
    put code on the trunk that nobody measured, and the trunk is the only thing
    the next wave trusts.
    """
    results: list[dict] = []
    for lane in lanes:
        if not lane.done:
            results.append({"lane": lane.name, "branch": lane.branch, "result": "skipped: nothing green"})
            continue
        rebase = _git(lane.worktree, "rebase", trunk, timeout=600)
        if rebase.returncode != 0:
            _git(lane.worktree, "rebase", "--abort")
            conflicts = _git(lane.worktree, "diff", "--name-only", "--diff-filter=U").stdout.split()
            results.append({"lane": lane.name, "branch": lane.branch,
                            "result": "conflict", "files": conflicts[:6]})
            continue
        head = _git(lane.worktree, "rev-parse", "HEAD").stdout.strip()
        # The merge happens in the main checkout and is fast-forward only: if the
        # trunk moved under us, that is a bug in this loop, not a merge to invent.
        ff = _run(["git", "merge", "--ff-only", head], cwd=repo)
        if ff.returncode != 0:
            results.append({"lane": lane.name, "branch": lane.branch,
                            "result": f"ff failed: {ff.stderr.strip()[:120]}"})
            continue
        results.append({"lane": lane.name, "branch": lane.branch, "result": "merged", "head": head[:10],
                        "steps": list(lane.done)})
    return results


async def run_wave(repo: Path, lane_pairs: list[tuple[Path, str]], steps: list[dict], model: str,
                   state_path: Path) -> list[AgentLane]:
    lock = asyncio.Lock()
    runners = [AgentLane(f"lane{i + 1}", path, branch, model, [steps[i]])
               for i, (path, branch) in enumerate(lane_pairs)]
    print(f"[wave] {len(runners)} lanes, {len(steps)} steps, model={model}", flush=True)
    await asyncio.gather(*(_one_step(r, state_path, lock) for r in runners))
    return runners


async def _one_step(lane: AgentLane, state_path: Path, lock: asyncio.Lock) -> None:
    """Same contract as orch_agents.run_lane, with one step and no push."""
    from engine import orch_agents as oa

    lane.log = lane.worktree.parent / f"{lane.name}.log"
    step = lane.steps[0]
    fid = step.get("finding_id") or step.get("title", "")
    lane.record(f"start {fid}")
    before = _git(lane.worktree, "rev-parse", "HEAD").stdout.strip()
    env = dict(os.environ, ORCH_LANE=lane.name, ORCH_STEP=fid, ORCH_NO_PUSH="1",
               CARGO_BUILD_JOBS=os.environ.get("ORCH_CARGO_JOBS", "2"))
    proc = await asyncio.create_subprocess_exec(
        AGY, "-p", prompt_for(step, lane, os.environ.get("ORCH_TRUNK", "main")),
        "--model", lane.model, "--dangerously-skip-permissions",
        cwd=str(lane.worktree),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=STEP_TIMEOUT)
        text = out.decode("utf-8", "replace")
    except asyncio.TimeoutError:
        proc.kill()
        lane.record(f"timeout {fid} after {STEP_TIMEOUT}s")
        lane.failed.append(fid)
        await oa._mark(state_path, lock, fid, "timeout")
        return
    head = _git(lane.worktree, "rev-parse", "HEAD").stdout.strip()
    if head != before:
        lane.record(f"committed {fid} ({head[:8]})")
        lane.done.append(fid)
        await oa._mark(state_path, lock, fid, "committed")
    else:
        lane.record(f"no commit {fid}")
        lane.failed.append(fid)
        await oa._mark(state_path, lock, fid, "failed")
    with (lane.worktree.parent / f"{lane.name}.out").open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {fid} ===\n{text[-8000:]}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--lanes", type=int, default=10)
    ap.add_argument("--model", default="gemini-4-hydrogen-medium")
    ap.add_argument("--trunk", default="main")
    ap.add_argument("--start-wave", type=int, default=0, help="resume after this many waves")
    ap.add_argument("--max-waves", type=int, default=99)
    ap.add_argument("--state", type=Path, default=None)
    args = ap.parse_args()

    plan = json.loads(args.plan.read_text())
    steps = [s for s in plan.get("steps") or [] if s.get("title")]
    if not steps:
        raise SystemExit("plan has no steps")
    os.environ["ORCH_TRUNK"] = args.trunk
    state_path = args.state or (args.repo.parent / "orch-state.json")
    lanes_dir = args.repo.parent / "lanes"
    results_path = args.repo.parent / "waves.json"
    all_results: list[dict] = []
    if results_path.exists():
        try:
            all_results = json.loads(results_path.read_text())
        except Exception:
            all_results = []

    # Resumable by state, not by index: a run that stopped after two steps must
    # not hand the next wave the same two, and a different lane count must not
    # shift the queue and drop the steps in between.
    done: set[str] = set()
    tries: dict[str, int] = {}
    if state_path.exists():
        try:
            recs = json.loads(state_path.read_text()).get("steps") or {}
        except Exception:
            recs = {}
        done = {fid for fid, rec in recs.items()
                if rec.get("status") in ("committed", "green", "green-local")}
        tries = {fid: int(rec.get("attempts") or 0) for fid, rec in recs.items()}
    max_tries = int(os.environ.get("ORCH_MAX_ATTEMPTS", "2"))
    pending = [s for s in steps
               if (s.get("finding_id") or s.get("title", "")) not in done]
    # A cluster two lanes already failed to reproduce is not a lane problem: it
    # is a hard case that needs a human-shaped decision, and handing it to a
    # third lane spends a box-hour to learn the same thing again.
    parked = [s for s in pending
              if tries.get(s.get("finding_id") or s.get("title", ""), 0) >= max_tries]
    if parked:
        pending = [s for s in pending if s not in parked]
        print(f"[waves] parked after {max_tries} attempts: "
              + ", ".join(s.get("finding_id") or s.get("title", "") for s in parked[:12]),
              flush=True)
    print(f"[waves] {len(pending)} of {len(steps)} steps still open", flush=True)
    for wave in range(args.start_wave, args.start_wave + args.max_waves):
        chunk = pending[:args.lanes]
        if not chunk:
            print("[waves] nothing left", flush=True)
            break
        pending = pending[args.lanes:]
        base = fresh_trunk(args.repo, args.trunk)
        pairs = wave_worktrees(args.repo, lanes_dir, wave, len(chunk), args.trunk, base)
        print(f"[wave {wave}] trunk {base[:10]}, {len(chunk)} steps", flush=True)
        lanes = asyncio.run(run_wave(args.repo, pairs, chunk, args.model, state_path))
        integrated = integrate_wave(args.repo, args.trunk, lanes)
        head = fresh_trunk(args.repo, args.trunk)
        record = {"wave": wave, "base": base[:10], "trunk_after": head[:10], "integrated": integrated}
        all_results.append(record)
        results_path.write_text(json.dumps(all_results, indent=1))
        for r in integrated:
            print(f"[wave {wave}] {r['lane']}: {r['result']}", flush=True)
        # Worktrees are disposable once the wave is integrated; the branches stay
        # so a conflict can be inspected instead of guessed at.
        for path, _branch in pairs:
            _git(args.repo, "worktree", "remove", "--force", str(path), timeout=300)
            shutil.rmtree(path, ignore_errors=True)
    print(json.dumps({"trunk": fresh_trunk(args.repo, args.trunk)[:10], "waves": len(all_results)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
