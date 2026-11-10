# Skill sources (loaded and read on 2026-11-07)

Project-local, instruction-only copies under `tools/agent_skills/` (git clones checked out at the pinned commits).
No plugin installation, hooks, or upstream AGENTS.md were adopted; existing `/workspace/AGENTS.md` and `CLAUDE.md` are untouched.

| Skill | Upstream | Pinned commit (verified `git log -1`) | File read | sha256 | License |
|---|---|---|---|---|---|
| Humanizer v3.1.0 | https://github.com/blader/humanizer | 0ef9fe5bc3572734fd3ae6c448fe00a30cd5dcf0 (2026-10-28) | `tools/agent_skills/humanizer/SKILL.md` | 0612f1dfb1672b0ea9b97e139bf1f06cabe98d8b27424fe8ff01e1fb4cc99cad | MIT (c) 2025 Siqi Chen; LICENSE sha256 4ac4810254ab36d4… |
| Ponytail (core) | https://github.com/DietrichGebert/ponytail | 96608e078b2d5ea607c5c3b8b5a54d1c1fba6846 (2026-10-29) | `tools/agent_skills/ponytail/skills/ponytail/SKILL.md` | 9badd22a32e19cb884e46dfa8d3aae82bb81dfa5484105b8b4f0262df823a509 | MIT (c) 2026 DietrichGebert; LICENSE sha256 fb1bc6909ac3ef82… |
| Ponytail audit | same | same | `tools/agent_skills/ponytail/skills/ponytail-audit/SKILL.md` | 2b3223a02c386d1263e1b08343cb8eb3a53e444cdafb1d79e26c8ec2a8fcad28 | MIT |
| Ponytail review | same | same | `tools/agent_skills/ponytail/skills/ponytail-review/SKILL.md` | 33fe4ebe22a460924e5d4a261e223df22e409cc94ab76182bee9fb91a3ef022e | MIT |

Host notes: Claude Code 2.1.319; codex-cli 0.167.0. Both agents read these files directly (the supported fallback);
Codex task prompts name the exact file paths to read first.
