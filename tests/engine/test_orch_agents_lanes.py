"""Lane execution: parallelism, sandbox wiring, and the commit gate.

The claims under test are the ones the owner asked for by name: as many agents
at once as the plan has steps, a cage around each one, and commits that cannot
land fat because the engine splits them at the moment they are made.
"""
from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from engine import orch_agents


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


def fake_agent(tmp_path: Path, body: str = "") -> Path:
    path = tmp_path / "fake_agy"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys, time\n"
        "wt = os.getcwd()\n"
        "print('LANE=' + os.environ.get('ORCH_LANE', '?'), flush=True)\n"
        f"{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def lane_for(repo: Path, name: str = "lane1") -> orch_agents.AgentLane:
    return orch_agents.AgentLane(name, repo, "orch/test/" + name, "m",
                                 sandbox_tier="none", network=True,
                                 commit_gate="strict")


def run_step(lane, step, tmp_path, monkeypatch):
    monkeypatch.setenv("ORCH_NO_PUSH", "1")
    state = tmp_path / "state.json"
    return asyncio.run(orch_agents._run_step(lane, step, state, asyncio.Lock()))


def test_a_dirty_worktree_is_committed_by_the_gate(repo, tmp_path, monkeypatch):
    agent = fake_agent(tmp_path, "open(os.path.join(wt,'fix.py'),'w').write('x = 1\\n')")
    monkeypatch.setattr(orch_agents, "AGY", str(agent))
    lane = lane_for(repo)

    run_step(lane, {"finding_id": "F1", "title": "add fix"}, tmp_path, monkeypatch)

    assert lane.done == ["F1"]
    log = git(repo, "log", "--oneline", "-1").stdout.strip()
    assert "add fix" in log
    assert git(repo, "status", "--porcelain").stdout.strip() == ""


def test_a_commit_over_the_budget_is_split_into_several(repo, tmp_path, monkeypatch):
    body = ("for i in range(5):\n"
            "    open(os.path.join(wt, 'g%d.py' % i), 'w').write('x = 1\\n')\n")
    agent = fake_agent(tmp_path, body)
    monkeypatch.setattr(orch_agents, "AGY", str(agent))
    lane = lane_for(repo)

    run_step(lane, {"finding_id": "F2", "title": "five files"}, tmp_path, monkeypatch)

    assert lane.done == ["F2"]
    added = int(git(repo, "rev-list", "--count", "HEAD").stdout.strip()) - 1
    assert added == 3                      # 2 + 2 + 1, the commit-condom budgets


def test_an_agent_that_does_nothing_does_not_mark_the_step_green(repo, tmp_path, monkeypatch):
    agent = fake_agent(tmp_path, "pass")
    monkeypatch.setattr(orch_agents, "AGY", str(agent))
    lane = lane_for(repo)

    run_step(lane, {"finding_id": "F3", "title": "no change"}, tmp_path, monkeypatch)

    assert lane.failed == ["F3"]


def test_a_step_that_already_committed_is_not_recommitted(repo, tmp_path, monkeypatch):
    body = ("open(os.path.join(wt,'c.py'),'w').write('x = 1\\n')\n"
            "import subprocess\n"
            "subprocess.run(['git','add','c.py'], check=True)\n"
            "subprocess.run(['git','commit','-q','-m','fix(core): c'], check=True)\n")
    agent = fake_agent(tmp_path, body)
    monkeypatch.setattr(orch_agents, "AGY", str(agent))
    lane = lane_for(repo)

    run_step(lane, {"finding_id": "F4", "title": "self commit"}, tmp_path, monkeypatch)

    assert lane.done == ["F4"]
    assert git(repo, "log", "--oneline", "-1").stdout.strip().endswith("fix(core): c")


def test_the_same_steps_at_max_parallel_two_never_exceed_two_agents(tmp_path, monkeypatch):
    """The cap counts processes, not lanes — forty lanes must not fork forty agents."""
    agent = fake_agent(
        tmp_path,
        "with open(os.environ['TRACE'], 'a') as fh:\n"
        "    fh.write('S %f\\n' % time.time())\n"
        "    time.sleep(0.4)\n"
        "    fh.write('E %f\\n' % time.time())\n")
    monkeypatch.setattr(orch_agents, "AGY", str(agent))
    trace = tmp_path / "trace.txt"
    monkeypatch.setenv("TRACE", str(trace))
    monkeypatch.setenv("ORCH_NO_PUSH", "1")

    worktrees = []
    for i in range(4):
        wt = tmp_path / f"wt{i}"
        wt.mkdir()
        git(wt, "init", "-q", ".")
        git(wt, "config", "user.email", "ronisaguey-ux@users.noreply.github.com")
        git(wt, "config", "user.name", "Roni Saguey")
        worktrees.append(wt)

    lanes = [orch_agents.AgentLane(f"lane{i}", wt, f"b{i}", "m", [{"finding_id": f"S{i}"}],
                                  sandbox_tier="none", commit_gate="off")
             for i, wt in enumerate(worktrees)]
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(2)

    async def drive():
        await asyncio.gather(*(orch_agents.run_lane(l, tmp_path / "s.json", lock, sem)
                               for l in lanes))

    asyncio.run(drive())
    events = sorted((float(line.split()[1]), line[0]) for line in trace.read_text().splitlines())
    overlap = peak = 0
    for _, kind in events:
        overlap += 1 if kind == "S" else -1
        peak = max(peak, overlap)
    assert peak <= 2, f"{peak} agents ran at once with max_parallel=2"


def test_lanes_zero_means_one_lane_per_step(tmp_path, monkeypatch):
    steps = [{"finding_id": f"F{i}", "files": [f"f{i}.py"]} for i in range(3)]
    seen = {}

    def fake_make(repo, count, trunk, root, gate="strict"):
        seen["count"] = count
        out = []
        for i in range(count):
            wt = tmp_path / f"lane{i + 1}"
            wt.mkdir(exist_ok=True)
            out.append((wt, f"b{i}"))
        return out

    async def fake_run_lane(lane, state, lock, sem=None):
        return None

    monkeypatch.setattr(orch_agents, "make_worktrees", fake_make)
    monkeypatch.setattr(orch_agents, "run_lane", fake_run_lane)
    monkeypatch.setattr(orch_agents, "sandbox", type("S", (), {
        "check": staticmethod(lambda: type("St", (), {"caged": False, "tier": "none",
                                                      "reasons": {}, "as_dict": lambda s: {}})()),
        "SandboxUnavailable": RuntimeError}))

    lanes = asyncio.run(orch_agents.run({"steps": steps}, tmp_path, "main", 0, "m",
                                        tmp_path / "wt", tmp_path / "s.json",
                                        sandbox_mode="off"))
    assert seen["count"] == 3
    assert len(lanes) == 3


def test_required_sandbox_without_a_tier_refuses_to_start(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_agents, "sandbox", type("S", (), {
        "check": staticmethod(lambda: type("St", (), {"caged": False, "tier": "none",
                                                      "reasons": {"bwrap": "nope"}})()),
        "SandboxUnavailable": RuntimeError}))
    with pytest.raises(SystemExit):
        asyncio.run(orch_agents.run({"steps": [{"finding_id": "F"}]}, tmp_path, "main",
                                    1, "m", tmp_path / "wt", tmp_path / "s.json",
                                    sandbox_mode="required"))


def test_a_lane_that_cannot_be_caged_fails_closed(repo, tmp_path, monkeypatch):
    agent = fake_agent(tmp_path, "pass")
    monkeypatch.setattr(orch_agents, "AGY", str(agent))

    class Boom(RuntimeError):
        pass

    monkeypatch.setattr(orch_agents.sandbox, "wrap",
                        lambda *a, **k: (_ for _ in ()).throw(Boom("no tier")))
    monkeypatch.setattr(orch_agents.sandbox, "SandboxUnavailable", Boom)
    lane = lane_for(repo)

    run_step(lane, {"finding_id": "F9", "title": "must not run bare"}, tmp_path, monkeypatch)

    assert lane.failed == ["F9"]
    assert git(repo, "status", "--porcelain").stdout.strip() == ""
