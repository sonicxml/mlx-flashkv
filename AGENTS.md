# Verifying Inkling KV

Use Python 3.12 through uv. Keep results JSON and JSONL under Git LFS. Never run concurrent GPU jobs. The benchmark commands own the shared GPU lock.

- Run `uv run python -m bench.verify fast` before committing code. It includes Ruff, ty, unittest, generated histories and injected failures.
- For changes to runtime, cache, snapshot or benchmark behavior, also run `uv run python -m bench.verify integration` before handoff on the benchmark Mac. It runs the fast checks first. Keep golden baselines independent of the candidate.
- For performance-sensitive changes, capture the starting commit before editing. Once the candidate is committed, run `uv run python -m bench.compare --base <starting-sha> --out results/raw/comparison.json`. The comparison reads committed source only.
- Follow [verify-inkling](.agents/skills/verify-inkling/SKILL.md) for the gates and interpretation. Report unavailable hardware or inconclusive measurements explicitly. Default checks need no 32K or 128K model prefill.

The optional [pre-commit hook](.githooks/pre-commit) selects integration for staged runtime, harness, baseline or dependency changes and fast otherwise. It tests the current worktree. To use it for a single commit, run `git -c core.hooksPath=.githooks commit` with your normal commit arguments. Avoid mixing unrelated unstaged edits into verification.
