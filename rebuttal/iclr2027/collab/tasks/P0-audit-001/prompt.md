You are the Codex peer (independent auditor) for a Claude Code lead. Do NOT modify any file. Do not run GPU work. Do not start other agents.

Read first, in this order:
1. /workspace/FCL-cross-classifier/tools/agent_skills/ponytail/skills/ponytail-audit/SKILL.md  (follow its rules: concrete case per finding, smallest fix, severity groups, "Not checked")
2. /workspace/FCL-cross-classifier/rebuttal/iclr2027/CAMPAIGN.md sections 2, 3, 4 only.
3. The task packet: /workspace/FCL-cross-classifier/rebuttal/iclr2027/collab/tasks/P0-audit-001/packet.json

Then audit the code under /workspace/FCL-cross-classifier/Source (start at system/main.py -> flcore/servers/server_ourv2.py, serverbase.py, flcore/clients/client_ourv2.py, clientbase.py, utils/data_utils.py, flcore/reliability/*, flcore/boundary/attacks.py, flcore/metrics/*). Answer each numbered sub-question in the packet. You may run CPU-only Python with `python -B` (torch is at /venv/main/bin/python) for small reproductions if the sandbox permits; say whether each finding is "confirmed by execution" or "confirmed by source inspection" or "hypothesis".

Return ONE markdown report as your final message with:
- Header: inspected base commit and the exact files read.
- Findings numbered, grouped Must fix / Should fix / Nice to have; each with file:line, concrete situation, consequence, smallest fix, evidence class.
- A short table: baseline server file -> has stale optimizer pattern? (yes/no/n.a.) with line refs.
- Commands you ran and exit codes.
- Unresolved items, then a final line `VERDICT: pass | changes_required | blocked`.
Keep it under ~1500 words.
