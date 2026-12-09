#!/usr/bin/env python3
"""run_agents.py — execute an existing plan with N CLI agent lanes.

This is the entry point the owner asked for: no audit, no cross-eval, no plan
synthesis. It reads the plan that already exists, shards it across lane
worktrees, runs `agy -p` in each one, and reports what landed.

    python3 run_agents.py --plan .orch/plan.json --repo /tmp/rg-wt2 \\
        --lanes 10 --model gemini-4-hydrogen-medium

A lane pushes to the shared inbox ref; `--integrate` then rebases each lane
branch onto the trunk and pushes it, one at a time, and reports conflicts
instead of forcing them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import orch_agents  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=".orch/plan.json")
    ap.add_argument("--repo", required=True, help="the repository the plan is about")
    ap.add_argument("--trunk", default="main")
    ap.add_argument("--remote", default="github")
    ap.add_argument("--lanes", type=int, default=10,
                    help="lane worktrees; 0 = one lane per plan step")
    ap.add_argument("--max-parallel", type=int, default=None,
                    help="agent processes in flight, across all lanes "
                         f"(default {orch_agents.MAX_PARALLEL})")
    ap.add_argument("--sandbox", choices=("auto", "required", "off"), default=None,
                    help="cage the agent processes: auto uses the strongest tier "
                         "this host really has, required refuses to run bare")
    ap.add_argument("--no-network", action="store_true",
                    help="sever the network for steps that only read and edit files")
    ap.add_argument("--commit-gate", choices=("strict", "off"), default=None,
                    help="enforce commit-condom's file/line budgets at commit time")
    ap.add_argument("--model", default=orch_agents.DEFAULT_MODEL)
    ap.add_argument("--worktrees", default="")
    ap.add_argument("--state", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--integrate", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep worktrees after the run")
    args = ap.parse_args(argv)

    os.environ["ORCH_TRUNK"] = args.trunk
    plan_path = Path(args.plan)
    if not plan_path.exists():
        print(f"no plan at {plan_path} — run tools/plan_from_loop.py first", file=sys.stderr)
        return 2
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    steps = plan.get("steps") or []
    if args.limit is not None:
        steps = steps[: args.limit]
    if not steps:
        print("plan has no steps", file=sys.stderr)
        return 2

    repo = Path(args.repo).resolve()
    root = Path(args.worktrees) if args.worktrees else Path("/tmp/orch-worktrees")
    state = Path(args.state) if args.state else plan_path.with_suffix(".state.json")

    lanes = asyncio.run(orch_agents.run(plan | {"steps": steps}, repo, args.trunk,
                                        args.lanes, args.model, root, state,
                                        max_parallel=args.max_parallel,
                                        sandbox_mode=args.sandbox,
                                        network=not args.no_network,
                                        gate=args.commit_gate))
    print("\n[agents] lane summary")
    for lane in lanes:
        print(f"  {lane.name:<7} done={len(lane.done):<3} failed={len(lane.failed):<3} "
              f"worktree={lane.worktree}")

    if args.integrate:
        print("\n[agents] integrate")
        for branch, status in orch_agents.integrate(repo, lanes, args.trunk):
            print(f"  {branch:<32} {status}")

    orch_agents.cleanup(repo, lanes, keep=args.keep)
    return 0 if all(not lane.failed for lane in lanes) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
