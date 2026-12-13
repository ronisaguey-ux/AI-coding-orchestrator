# AI Coding Orchestrator

A high-throughput, multi-lane autonomous fix-executor and escalation solver for code audit and remediation plans.

The orchestrator density-packs independent plan findings into disjoint-file batches, drives multi-lane LLM execution with automatic fallback and failover, applies byte-exact modifications with atomic file updates, performs strict in-process verification, and drains stalled steps via an autonomous 3-tier escalation solver.

---

## Key Components

- **`audit.py`**: Audit stage — parses the multi-agent audit report into a structure-preserving JSON consumed by the cross-eval stage.
- **`cross_eval.py`**: Cross-evaluation & plan-synthesis stage — deploys parallel subagents to validate, deduplicate and root-cause audit findings into a master remediation plan.
- **`config.py`**: Layered configuration engine (`defaults < profile < config file < environment < CLI`). Location-derived roots allow cloning and execution without path editing.
- **`lanes.py`**: Multi-lane routing across local gateways, routers, and free pools (e.g. DeepSeek, Gemini, OmniRoute, OpenRouter Free). Distinguishes transport failure (`ok=False`) from considered empty model output, preventing premature escalations. Features per-model cooldowns, SSE parsing, and dead-lane parking.
- **`verify.py`**: In-process AST and syntax verification (replaces unsafe execution mechanisms) with strict allowlisting for model-proposed verification commands.
- **`execute.py`**: Main execution engine. Density-packs up to `group_cap` disjoint steps into a single model round, applies edits with atomic locking and rolling backups, and runs local test verification.
- **`engine/orch_agents.py`** + **`run_agents.py`**: CLI-agent lanes, one git worktree and branch each, with a process-level concurrency cap (`--max-parallel`) instead of a lane cap. Lanes are free; agent processes are not.
- **`engine/sandbox.py`**: Probed isolation tiers for agent processes — `bwrap` (namespaces, read-only root, only the worktree writable), `unshare`, or nothing — with `--sandbox required` refusing to start rather than running bare.
- **`engine/atomic_commit.py`**: commit-condom's file/line/subject budgets enforced at commit time, plus a pre-commit hook installed into every lane worktree and a splitter for an agent that leaves its work uncommitted.
- **`engine/loc_shard.py`**: the one partitioner both stages use — the audit packs prompts by lines of code (file count stays a cap) and cross-eval balances findings by the size of the file each one points at.
- **`escalation.py`**: Autonomous 3-tier solver for steps that exceed normal retry bounds:
  - **Tier 1 (RETRY)**: Re-runs the step against healthy lanes with fresh file context.
  - **Tier 2 (REPAIR)**: Re-runs quoting previous verifier or anchor failures back to the model.
  - **Tier 3 (PERSONA)**: Bounded escalation persona that can repair plan steps, supply sandboxed verification commands, or declare moot findings `obsolete` with filesystem-verified evidence.

---

## Installation & Setup

```bash
git clone https://github.com/ronisaguey-ux/AI-coding-orchestrator.git
cd AI-coding-orchestrator
pip install -r requirements.txt
```

### Configuration

Copy the example configuration file and adjust for your workspace:

```bash
cp orch.example.yaml orch.yaml
# Or place in ~/.config/orch/orch.yaml
```

Check the resolved configuration at any time without side effects:

```bash
python3 execute.py --dry-run
# Or print the resolved options:
python3 config.py
```

---

## Usage

### Launching agent swarms in worktrees

`run_agents.py` reads an existing plan and runs a CLI agent lane against it. Every
lane gets its own `git worktree` and its own branch, so lanes cannot fight over an
index, and the number of lanes is a merge-conflict question rather than a
throughput cap:

```bash
# one lane per plan step — the whole plan in flight at once
python3 run_agents.py --plan .orch/plan.json --repo /path/to/repo --lanes 0

# ten lanes, but never more than six agent processes running
python3 run_agents.py --plan .orch/plan.json --repo /path/to/repo \
    --lanes 10 --max-parallel 6

# cage every agent, and refuse to start if no cage can be built
python3 run_agents.py --plan .orch/plan.json --repo /path/to/repo --sandbox required

# a plan that only reads and edits files: no network inside the cage
python3 run_agents.py --plan .orch/plan.json --repo /path/to/repo --no-network

# merge the lanes back, one at a time, reporting conflicts instead of forcing them
python3 run_agents.py --plan .orch/plan.json --repo /path/to/repo --integrate
```

`--max-parallel` (default 8, `ORCH_MAX_PARALLEL`) is the number of agent
*processes*, not lanes: each one is a browser-scale footprint, and forty at once
on a laptop is an out-of-memory kill, not a speed-up. Lanes are free; processes
are not.

### Sandboxing agent processes

`engine/sandbox.py` asks the same question shengcun asks before a scan — what can
actually contain this process, right now? — and probes the answer instead of
assuming it:

| Tier | What it gives you |
| --- | --- |
| `bwrap` | user/PID/UTS/IPC namespaces, read-only root, only the worktree (and the agent's own credential trees) writable |
| `unshare` | mount and PID namespaces; the rest of the filesystem stays visible |
| `none` | no cage — only with `--sandbox off`, and reported loudly |

`--sandbox auto` takes the strongest tier the host really has; `--sandbox
required` turns "no tier" into a refused start, because a sandbox that silently
degrades to nothing while the operator believes it is on is worse than none.
`--no-network` severs the network inside the cage for steps that only read and
edit files.

### Atomic commits

commit-condom refuses a fat commit at the push proxy. By then the work is done
and the branch is dirty, and splitting it is manual. `engine/atomic_commit.py`
applies the same budgets where the commit is made:

- every lane worktree gets a `pre-commit` hook that refuses more than
  `max_files_per_commit` files or `max_diff_lines` changed lines (from the
  commit-condom policy file, defaulting to 2 files / 400 lines) and any subject
  that is not conventional. When the repository already routes hooks elsewhere
  (`core.hooksPath`, which is how commit-condom is usually wired), the engine
  installs a **chained** hook and sets it only for that worktree — the existing
  gate still runs, and is never overwritten;
- an agent that leaves its work uncommitted is committed by the engine, split
  into atomic batches with conventional subjects;
- a single file larger than the line budget is committed on its own, and said
  so — the splitter cuts between files, not through one.

`--commit-gate off` disables both, for a repository where the policy does not
apply.

### Running the Orchestrator

```bash
# Run against the configured plan and state
python3 execute.py

# Resume from existing state
python3 execute.py --resume

# Run a specific batch
python3 execute.py --batch 1

# Focus on a single finding ID
python3 execute.py --only-step STEP-042

# Dry-run mode (zero writes, zero side effects)
python3 execute.py --dry-run
```

### Running the Escalation Solver

```bash
# Solve up to 5 escalated steps
python3 escalation.py --limit 5

# Dry-run solver on a specific step
python3 escalation.py --step STEP-042 --dry-run

# Run live solver on a specific step
python3 escalation.py --step STEP-042

# Continuous drain loop
python3 escalation.py --watch --interval 300
```

---

## Configuration Profiles

Profiles can be selected via `ORCH_PROFILE=<name>` or the `--profile` flag:

| Profile | Group Cap | Parallel | Max Rounds | Lane Timeout | Escalation Batch | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `default` | 5 | 3 | 3 | 240s | 5 | Balanced execution for standard workloads |
| `max-throughput` | 5 | 3 | 3 | 180s | 8 | Aggressive batching and shorter retry cycles |
| `low-memory` | 2 | 1 | 3 | 240s | 2 | Constrained memory footprints (`min_avail_mb=1200`, smaller context caps) |
| `conservative` | 1 | 1 | 3 | 300s | 5 | Single-step execution, 20s lane cooldown, wake-only escalation |
| `debug` | 1 | 1 | 3 | 240s | 5 | `dry_run=True`, verbose logging, state backups |

---

## Configuration Options

| Option | Default | Tuned by profiles | Description |
| --- | --- | --- | --- |
| `base_dir` | `'<repo>/.orch'` | — | Plans/state directory |
| `dry_run` | `False` | debug | Resolve and print actions without side effects |
| `escalation_allow_plan_edit` | `True` | conservative | Escalation persona may rewrite a broken plan step |
| `escalation_allow_verify_edit` | `True` | conservative | Escalation persona may relax/repair the verify command |
| `escalation_batch` | `5` | max-throughput, low-memory | Escalated steps handled per solver pass |
| `escalation_policy` | `'auto-fix'` | conservative | wake \| auto-fix \| queue-only |
| `escalation_queue` | `''` | — | Escalation queue JSON (default: <base>/escalation_queue.json) |
| `escalation_rounds` | `3` | — | Escalation-solver attempts per step |
| `exec_state` | `''` | — | Executor state JSON (default: <base>/exec_state.json) |
| `file_ctx_cap` | `24000` | low-memory | Per-file FILE CONTENTS cap in characters |
| `files_per_step` | `2` | — | Files inlined per step in a group prompt |
| `group_cap` | `5` | max-throughput, low-memory, conservative, debug | Max INDEPENDENT steps packed into one lane call |
| `lane_connect_timeout` | `15` | — | Connection timeout in seconds |
| `lane_health_probe` | `True` | — | Probe lanes at startup and park the dead ones |
| `lane_max_hops` | `4` | — | Different lanes tried before a call is declared failed |
| `lane_retries` | `3` | max-throughput | Attempts per model before moving to the next model |
| `lane_timeout` | `240` | max-throughput, conservative | Per-request lane timeout in seconds (was an unbounded 900s total) |
| `log_dir` | `'/tmp'` | — | Directory for orchestrator logs |
| `max_prompt_chars` | `80000` | low-memory | Hard cap on the user prompt sent to a lane |
| `max_rounds` | `3` | conservative | Execute/verify rounds before a step escalates |
| `min_avail_mb` | `600` | low-memory | Pause when available memory falls below this many MB |
| `min_lane_gap_seconds` | `0` | conservative | Minimum seconds between two calls on the same lane |
| `parallel` | `3` | max-throughput, low-memory, conservative, debug | Batch groups in flight at once |
| `plan_json` | `''` | — | Master plan JSON (default: <base>/plan.json) |
| `ram_pct_cap` | `90` | — | Hard ceiling: pause above this system RAM percentage |
| `repo_dir` | `'<repo>'` | — | Repository the fixes are applied to |
| `state_backups` | `True` | debug | Keep a .bak of state before each atomic write |
| `swarm_cap` | `4` | — | Hard concurrency ceiling — never raised at runtime |
| `verbose` | `False` | debug | Verbose lane/step logging |
| `wake_log` | `'/tmp/main_wake.log'` | — | Wake-chain log the escalation signal appends to |
| `workers` | `8` | low-memory | Legacy worker hint (batch packing width) |

---

## Safety & Guardrails

- **Hard Concurrency Ceiling**: `swarm_cap` is hard-limited to 4 to prevent resource exhaustion.
- **Agent cages**: every CLI-agent lane runs inside the strongest tier the host really has (`bwrap` probe, then `unshare`), with a read-only root and only its own worktree writable; `--sandbox required` fails the run rather than running bare.
- **Atomic commits**: the commit-condom's file/line/subject limits are enforced by a pre-commit hook in every lane worktree, and an agent that forgets to commit has its work split into atomic batches; credentials are scanned before anything is staged.
- **LOC-weighted work**: audit prompts and cross-eval subagents are partitioned by lines of code, so a shard is a quantity of work rather than a quantity of filenames.
- **Memory Watchdog**: Pauses passes if available system memory falls below `min_avail_mb` or overall usage exceeds `ram_pct_cap`.
- **State Locking**: State operations utilize file locking (`fcntl.flock`) and atomic writes (temporary file + `fsync` + rename) with automatic `.bak` backups.
- **Process Mutual Exclusion**: Escalation solver actively detects running orchestrator instances to eliminate concurrent modification collisions.
- **Verification Sandboxing**: Model-suggested verification commands are strictly checked against a command allowlist and stripped of shell expansion characters.

---

## Our stack

Built inside our own agent stack and recommended alongside it:

- [tool-call-compactor](https://github.com/ronisaguey-ux/tool-call-compactor) — one MCP entry point for the agent: grouped tools, budgeted results, a single config line.
- [wake-condom](https://github.com/ronisaguey-ux/wake-condom) — delivers a wake into a pinned agent session, budget-checked and quiet-hours aware.
- [commit-condom](https://github.com/ronisaguey-ux/commit-condom) — the pre-push gate these commits go through: file and line caps, conventional subjects, secret scan.
- [free-ai](https://github.com/ronisaguey-ux/free-ai) — the fallback model lane when the paid provider is down or rate-limited.

This project still runs standalone, but outside that stack you re-wire delivery, model fallback
and the commit gate yourself.

## License

MIT License. See [LICENSE](LICENSE) for details.
