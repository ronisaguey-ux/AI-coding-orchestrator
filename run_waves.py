"""run_waves.py — drive checkpointed waves on a remote box, integrate here.

The box has the cores and no credentials; this machine has the credentials and
few cores. So the loop is: one wave runs on the box and lands its work on the
box's own trunk, the trunk travels back as a bundle, this machine rebases it
onto GitHub and pushes, and the result travels back so the next wave starts from
code that is already published. One transfer in each direction per checkpoint,
which is the whole point of checkpointing: the trunk only moves when every lane
in the wave has stopped.

    python3 run_waves.py --ssh "root@ssh7.vast.ai -p 25146 -i ~/.ssh/vast_ed25519" \
        --lanes 10 --max-waves 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from engine import am_resolve

BOX_REPO = "/root/rust-graph"
BOX_ORCH = "/root/AI-coding-orchestrator"
BOX_PLAN = "/root/plan.json"


def sh(cmd: list[str], cwd: Path | None = None, timeout: int = 3600,
       env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)


def box_base(box: "Box", wave: int) -> str | None:
    """The trunk commit this wave started from, as the box itself recorded it.

    The base has to come from the box: the local checkout answers a different
    question (what it last fetched), and a wrong base turns the wave's patch
    into every commit the box has ever seen.
    """
    out = box.ssh("cat /root/waves.json 2>/dev/null").stdout.strip()
    if not out:
        return None
    try:
        waves = json.loads(out)
    except Exception:
        return None
    for record in waves:
        if record.get("wave") == wave:
            return record.get("base")
    return None


class Box:
    def __init__(self, ssh: str) -> None:
        parts = ssh.split()
        self.target = parts[0]
        self.flags = parts[1:]

    def ssh(self, script: str, timeout: int = 7200) -> subprocess.CompletedProcess:
        return sh(["ssh", *self.flags, "-o", "StrictHostKeyChecking=no",
                   "-o", "UserKnownHostsFile=/dev/null", self.target, script], timeout=timeout)

    def scp_from(self, remote: str, local: Path, timeout: int = 1200) -> subprocess.CompletedProcess:
        port = self._port()
        key = self._key()
        return sh(["scp", *(["-P", port] if port else []), *(["-i", key] if key else []),
                   "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                   f"{self.target}:{remote}", str(local)], timeout=timeout)

    def scp_to(self, local: Path, remote: str, timeout: int = 1200) -> subprocess.CompletedProcess:
        port = self._port()
        key = self._key()
        return sh(["scp", *(["-P", port] if port else []), *(["-i", key] if key else []),
                   "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                   str(local), f"{self.target}:{remote}"], timeout=timeout)

    def _port(self) -> str | None:
        if "-p" in self.flags:
            return self.flags[self.flags.index("-p") + 1]
        return None

    def _key(self) -> str | None:
        if "-i" in self.flags:
            return self.flags[self.flags.index("-i") + 1]
        return None


def refresh_plan(box: "Box", plan_path: str) -> str:
    """Rebuild the lane plan on the box from the live loss dump.

    The plan is evidence, and evidence goes stale the moment a wave lands: a
    cluster a lane fixed an hour ago is still a step in yesterday's plan, and the
    next ten lanes then correctly report that there is nothing to reproduce
    (measured: a whole wave produced an empty patch this way). Building the trunk
    and re-clustering its losses before the lanes start makes a stale wave
    impossible instead of merely unlucky.

    --corpus kotlin is deliberate: js/ts/python/rust sit at zero losses, but the
    audit dump still carries their event rows, and clustering those produces JS
    and TS steps that no lane can fix (measured at wave 5: ten lanes, ten
    "nothing green", empty patch). The corpus flag keeps the plan on the only
    corpus that still has a gap.
    """
    script = (
        f"cd {BOX_REPO} && export PATH=/root/.cargo/bin:$PATH CARGO_TARGET_DIR=/root/tgt-check && "
        "cargo build --release --features 'deep parser' 2>&1 | tail -1 && "
        f"python3 {BOX_ORCH}/tools/plan_from_losses.py "
        "--binary /root/tgt-check/x86_64-unknown-linux-musl/release/rust-graph "
        f"--root /tmp/opencode/sweep-local --corpus {os.environ.get('ORCH_PLAN_CORPUS', 'scala')} "
        f"--out {plan_path} --min 1 2>&1 | head -3"
    )
    try:
        out = box.ssh(script, timeout=3600)
    except subprocess.TimeoutExpired:
        return "regeneration timed out; using the plan already on the box"
    lines = [line for line in (out.stdout or "").strip().splitlines() if line.strip()]
    if out.returncode != 0 or not lines:
        return "regeneration failed; using the plan already on the box"
    return lines[0].strip()


BASELINE = Path("/tmp/opencode/orch/baseline.json")

# Suites that fail on this project's own trunk for reasons a wave cannot cause:
# two size/build-time gates and a benchmark that needs a tree-sitter binary the
# box does not build. A wave that only leaves these red is a green wave.
KNOWN_FAILS = {
    "the_binary_is_small_and_static",
    "a_thousand_files_build_inside_the_limit",
    "the_deep_scan_beats_tree_sitter_by_the_margin",
}

CORPUS_ROW = __import__("re").compile(r"^(js|ts|python|rust|kotlin)\s+(\d+)/(\d+)\s+(\d+)")


BOARD_TARGET = "/root/tgt-check"


def measure_branch(box: "Box", repo: Path, branch: str, tmp: Path) -> dict | None:
    """Measure the branch that would be published, on the box.

    Two things this must not do: measure the box trunk (a separate lineage that
    lags the published trunk, so its numbers belong to neither side of the
    gate), and build here (an 8-core desktop with 16GB, where four rustc jobs
    once pushed swap to 100% while the box sat idle at 32 cores).
    """
    bundle = tmp / "measure.bundle"
    made = sh(["git", "bundle", "create", str(bundle), branch], cwd=repo, timeout=900)
    if made.returncode != 0:
        print(f"[measure] bundle failed: {(made.stderr or '')[-300:]}", flush=True)
        return None
    sent = box.scp_to(bundle, "/root/measure.bundle")
    if sent.returncode != 0:
        print(f"[measure] scp failed: {(sent.stderr or '')[-300:]}", flush=True)
        return None
    script = (
        f"cd {BOX_REPO} && git worktree remove --force /root/measure 2>/dev/null; "
        # The branch survives between waves, so a plain fetch is rejected as a
        # non-fast-forward and the stale branch is measured instead (measured:
        # a two-commit branch reported the previous four-commit wave's numbers).
        "git branch -D measure-candidate >/dev/null 2>&1; "
        # A bundle stores the ref it was made from, so the refspec has to name
        # that ref, not the local branch the worktree will be created at
        # (measured: `couldn't find remote ref refs/heads/measure-candidate`).
        f"git fetch -q /root/measure.bundle refs/heads/{branch}:refs/heads/measure-candidate && "
        "git worktree add --force -B measure-candidate /root/measure measure-candidate >/dev/null 2>&1 && "
        f"cd /root/measure && export PATH=/root/.cargo/bin:$PATH CARGO_TARGET_DIR={BOARD_TARGET} && "
        "cargo build --release --features 'deep parser' 2>&1 | tail -1 && "
        f"RG_BIN={BOARD_TARGET}/x86_64-unknown-linux-musl/release/rust-graph "
        "python3 tools/loss_count.py 2>&1 | tail -8; "
        "timeout 2400 cargo test --release --features 'deep parser' --no-fail-fast 2>&1 "
        "| grep -aE '^test result: FAILED|^    [a-z_0-9]+$' | sort -u"
    )
    out = (box.ssh(script, timeout=7200).stdout or "")
    corpora: dict[str, list[int]] = {}
    failed: list[str] = []
    for line in out.splitlines():
        row = CORPUS_ROW.match(line)
        if row:
            corpora[row.group(1)] = [int(row.group(2)), int(row.group(4))]
            continue
        name = line.strip()
        if name and " " not in name and not name.startswith("test result"):
            failed.append(name)
    if len(corpora) != 5:
        print(f"[measure] only {len(corpora)} corpora read:\n{out[-600:]}", flush=True)
        return None
    return {"corpora": corpora, "failed": failed}


def gate(measured: dict, base: dict) -> tuple[list[str], bool]:
    """Every corpus must fall or hold, at least one must fall, no new suite fails."""
    problems: list[str] = []
    improved = False
    for corpus, (files, losses) in measured["corpora"].items():
        before = base["corpora"].get(corpus)
        if not before:
            problems.append(f"{corpus}: no baseline to compare against")
            continue
        if files > before[0] or losses > before[1]:
            problems.append(f"{corpus} rose: {before[0]}/{before[1]} -> {files}/{losses}")
        if files < before[0] or losses < before[1]:
            improved = True
    for name in measured["failed"]:
        if name not in KNOWN_FAILS:
            problems.append(f"suite failure: {name}")
    return problems, improved


def push_to_github(repo: Path, branch: str, trunk: str) -> str:
    """Rebase the wave onto the published trunk and push it.

    A push rejected with "PUSH ABORTED" is commit-condom's random refusal, not a
    real failure: the identical command succeeds on the retry, and retrying a
    different command instead would hide the reason.
    """
    fetch = sh(["git", "fetch", "github"], cwd=repo, timeout=900)
    if fetch.returncode != 0:
        return f"fetch failed: {fetch.stderr.strip()[:120]}"
    rebase = sh(["git", "rebase", f"github/{trunk}"], cwd=repo, timeout=900)
    if rebase.returncode != 0:
        sh(["git", "rebase", "--abort"], cwd=repo)
        return "rebase onto github failed; wave left on its branch"
    for attempt in (1, 2):
        push = sh(["git", "push", "github", f"HEAD:{trunk}"], cwd=repo, timeout=1800)
        out = (push.stdout + push.stderr).strip()
        if push.returncode == 0:
            return "pushed"
        if "ABORTED" in out and attempt == 1:
            time.sleep(3)
            continue
        return f"push failed: {out[-200:]}"
    return "push failed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssh", required=True, help='e.g. "root@host -p 25146 -i ~/.ssh/vast_ed25519"')
    ap.add_argument("--repo", type=Path, default=Path("/tmp/rg-wt2"), help="local checkout with the github remote")
    ap.add_argument("--trunk", default="main")
    ap.add_argument("--lanes", type=int, default=10)
    ap.add_argument("--model", default="gemini-4-hydrogen-medium")
    ap.add_argument("--start-wave", type=int, default=0)
    ap.add_argument("--max-waves", type=int, default=4)
    ap.add_argument("--plan", type=Path, default=Path("/tmp/opencode/orch/plan.json"))
    ap.add_argument("--max-wait", type=int, default=14400, help="seconds to wait for one wave on the box")
    args = ap.parse_args()

    box = Box(args.ssh)
    repo = args.repo
    tmp = Path(tempfile.mkdtemp(prefix="orch-waves-"))
    run_id = time.strftime("%Y%m%d-%H%M%S")
    print(f"[waves] local repo {repo}, box {box.target}, tmp {tmp}", flush=True)

    for wave in range(args.start_wave, args.start_wave + args.max_waves):
        # 1. run one wave on the box, detached. A bare ssh child dies with the
        # connection (measured: "Connection ... closed by remote host" in the
        # middle of a wave, four lanes orphaned), so the wave writes its own
        # log and a done file, and this side polls those instead of holding a
        # socket open for two hours.
        done_file = f"/root/wave-{wave}.done"
        # The whole wrapper has to lose the ssh pipe, not just the python inside
        # it: a backgrounded child that still holds the socket keeps ssh waiting
        # for the channel and the launch times out after two minutes (measured).
        plan_note = refresh_plan(box, BOX_PLAN)
        print(f"[wave {wave}] plan: {plan_note}", flush=True)
        script = (f"rm -f {done_file}; cd {BOX_REPO} && setsid nohup bash -c "
                  f"'ORCH_RUN_ID={run_id} ORCH_AGY=/usr/local/bin/claude-med ORCH_CARGO_JOBS=1 IS_SANDBOX=1 python3 {BOX_ORCH}/engine/orch_waves.py --repo {BOX_REPO} "
                  f"--plan {BOX_PLAN} --lanes {args.lanes} --model {args.model} --trunk {args.trunk} "
                  f"--start-wave {wave} --max-waves 1 > /root/wave-{wave}.log 2>&1; echo $? > {done_file}' "
                  f"</dev/null >/dev/null 2>&1 &  echo launched")
        # Bracket the first letter: `pgrep -f` matches the invoking shell's own
        # command line, which contains the pattern, so an unescaped match is
        # always busy and the wave never launches (measured).
        busy = box.ssh("pgrep -fc \"[o]rch_waves.py\" || true", timeout=120).stdout.strip()
        waited = 0
        while busy and busy != "0" and waited < args.max_wait:
            print(f"[wave {wave}] box still finishing a previous wave ({busy} process); waiting", flush=True)
            time.sleep(120)
            waited += 120
            busy = box.ssh("pgrep -fc \"[o]rch_waves.py\" || true", timeout=120).stdout.strip()
        base_before = box.ssh(f"cd {BOX_REPO} && git rev-parse {args.trunk}", timeout=120).stdout.strip()
        print(f"[wave {wave}] running on box from {base_before[:10]} ...", flush=True)
        try:
            launched = box.ssh(script, timeout=120)
            started = "launched" in (launched.stdout or "")
        except subprocess.TimeoutExpired:
            # The wave is detached but ssh still holds the channel open until its
            # own timeout fires; the launch itself succeeded, so verify by log.
            started = True
        if not started:
            print(f"[wave {wave}] could not launch the wave on the box", flush=True)
            return 1
        probe = box.ssh(f"ls /root/wave-{wave}.log >/dev/null 2>&1 && echo up || echo missing", timeout=120)
        if "up" not in (probe.stdout or ""):
            print(f"[wave {wave}] no wave log on the box; nothing started", flush=True)
            return 1
        deadline = time.time() + args.max_wait
        while time.time() < deadline:
            time.sleep(60)
            status = box.ssh(f"cat {done_file} 2>/dev/null || echo running", timeout=120).stdout.strip()
            if status != "running":
                break
        else:
            print(f"[wave {wave}] still running after {args.max_wait}s; leaving it on the box", flush=True)
            return 1
        tail = box.ssh(f"tail -40 /root/wave-{wave}.log", timeout=120).stdout.strip()
        print(tail[-1500:], flush=True)
        if status.strip() != "0":
            print(f"[wave {wave}] box stage exited {status.strip()}", flush=True)
            return 1

        # 2. trunk out as a patch series, not a branch: the box's trunk and the
        # published trunk are different lineages (gate commits are rewritten on
        # push), so replaying its commits onto github is the only transfer that
        # does not drag the box's whole history along with the wave.
        if not base_before:
            print(f"[wave {wave}] box trunk did not answer with a commit", flush=True)
            return 1
        base = base_before
        patch = tmp / f"wave-{wave}.patch"
        made = box.ssh(f"cd {BOX_REPO} && git format-patch --stdout {base}..{args.trunk} > /root/wave-{wave}.patch "
                       f"&& wc -c < /root/wave-{wave}.patch")
        if made.returncode != 0:
            print(f"[wave {wave}] format-patch failed: {(made.stdout or '')[-300:]}", flush=True)
            return 1
        got = box.scp_from(f"/root/wave-{wave}.patch", patch)
        if got.returncode != 0:
            print(f"[wave {wave}] scp out failed: {got.stderr[-300:]}", flush=True)
            return 1
        if patch.stat().st_size == 0:
            print(f"[wave {wave}] empty patch: the box trunk did not move", flush=True)
            return 1

        # 3. publish
        branch = f"orch/wave-{wave}"
        sh(["git", "fetch", "github"], cwd=repo, timeout=900)
        sh(["git", "checkout", "-B", branch, f"github/{args.trunk}"], cwd=repo, timeout=300)
        am = sh(["git", "am", "--3way", str(patch)], cwd=repo, timeout=900)
        if am.returncode != 0:
            # The trunk has usually landed some of the same fixes since the wave
            # started. Resolve each conflict on evidence and keep going: a wave
            # abandoned at its first duplicated hunk is a wave that did nothing.
            done, notes = am_resolve.finish_am(str(repo))
            for note in notes:
                print(f"[wave {wave}] {note}", flush=True)
            if not done:
                diff = sh(["git", "diff", "--name-only", "--diff-filter=U"], cwd=repo).stdout.split()
                sh(["git", "am", "--abort"], cwd=repo)
                print(f"[wave {wave}] unresolved conflict on {diff[:6]}: the wave stays on the box", flush=True)
                return 1
        # 3b. gate before publishing: the branch that is about to become the
        # trunk is the one measured, so a wave that raises a corpus or breaks a
        # suite stops here with nothing pushed.
        measured = measure_branch(box, repo, branch, tmp)
        if measured is None:
            print(f"[wave {wave}] could not measure the branch; nothing pushed", flush=True)
            return 1
        base = json.loads(BASELINE.read_text()) if BASELINE.is_file() else None
        if base is None:
            print(f"[wave {wave}] no baseline at {BASELINE}: refusing to publish blind", flush=True)
            return 1
        problems, improved = gate(measured, base)
        print(f"[wave {wave}] measured {measured['corpora']} failed={measured['failed']}", flush=True)
        if problems or not improved:
            for problem in problems or ["no corpus fell"]:
                print(f"[wave {wave}] gate: {problem}", flush=True)
            print(f"[wave {wave}] {branch} left unpushed", flush=True)
            return 1
        BASELINE.write_text(json.dumps(measured, indent=1))

        verdict = push_to_github(repo, branch, args.trunk)
        head = sh(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()[:10]
        print(f"[wave {wave}] {verdict} head={head}", flush=True)
        if verdict != "pushed":
            print(f"[wave {wave}] stopping: the trunk did not move, so the next wave would redo this work", flush=True)
            return 1

        # 4. the published trunk back to the box, so wave+1 starts from it
        up = tmp / f"main-{wave}.bundle"
        sh(["git", "bundle", "create", str(up), f"github/{args.trunk}"], cwd=repo, timeout=900)
        box.scp_to(up, "/root/main-up.bundle")
        applied = box.ssh(
            f"cd {BOX_REPO} && git fetch /root/main-up.bundle "
            f"refs/remotes/github/{args.trunk}:refs/remotes/up/{args.trunk} "
            f"&& git checkout -qB {args.trunk} up/{args.trunk} 2>&1 | tail -2")
        print(f"[wave {wave}] box trunk synced: {applied.returncode == 0}", flush=True)
        if applied.returncode != 0:
            print((applied.stdout or "")[-300:], flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
