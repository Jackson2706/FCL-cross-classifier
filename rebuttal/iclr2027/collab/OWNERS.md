# Ownership and task state (coordinator: Claude Code lead, this host)

| Area | Owner | Peer | Notes |
|---|---|---|---|
| Scientific decisions, corrected reference, budget, integration, GPU queue/registry | Claude | Codex (blocked) | single coordinator |
| FedRUA training/data fixes (P0) | Claude | Codex review **blocked** | see tasks/P0-audit-001/STATUS.md |
| Independent audit / regression review | Codex | — | **blocked**: headless Codex cannot run shell tools in this container (bwrap); unsandboxed mode denied by permission policy |
| Results tables / evidence reports | Claude (writer, interim) | Codex fact check **blocked** | |

## Tasks
| task_id | assignee | kind | snapshot | state |
|---|---|---|---|---|
| P0-audit-001 | codex | audit | base b9f92e8 (worktree /workspace/wt/base-b9f92e8) | blocked (2 attempts recorded) |
