@AGENTS.md

Hard rule (see AGENTS.md, first section): at the start of every session, on any account, read `HANDOFF.md`,
`NUMBERS.md`, `AGENTS.md` and `CLAUDE.md` (plus `CLAUDE.local.md`) before any change, any run or any number.
These files are the project's memory; claude-mem and conversation summaries only point to them.

Claude Code specifics:
- `/refresh` updates the study and the pages from new documents in `inputs/`; `/audit` reviews without editing.
- Preview the page with the `report-page` launch config (port 8765); the Monitor is at `/monitor/`.
- Reply to the owner in Vietnamese, short and plain.
