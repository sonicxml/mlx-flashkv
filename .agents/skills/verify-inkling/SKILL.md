---
name: verify-inkling
description: Verify Inkling KV cache, decode, SSD snapshot and benchmark changes on the Apple Silicon benchmark host. Use for correctness checks, cold-load regressions and matched performance comparisons in this repository.
---

# Verify Inkling KV

Work from the project root. Record the starting SHA with `git rev-parse HEAD`. Check for local changes that a commit comparison would omit. Use `uv sync --locked --python 3.12` to prepare a fresh environment. Respect the GPU lock across worktrees. If another run owns it, wait for that job or report contention. Leave its lock file in place.

## Select the checks

1. Reproduce the bug when feasible. Add a behavioral test with an independent reference, including partial failure or continuation where applicable. Run `uv run python -m bench.verify fast`. This tier uses small MLX arrays and macOS uncached I/O without model weights.
2. For runtime, storage or harness changes, run `uv run python -m bench.verify integration --out results/raw/integration.json`. The pinned model must be available. This runs the ten BF16 goldens and both KV formats on the same 4K case. Never regenerate the baseline to resolve a mismatch.
3. For performance changes, use `uv run python -m bench.compare --base BASE --candidate HEAD --rounds 2 --out results/raw/comparison.json`. Replace BASE with the pre-change commit. Run only trusted revisions. Allow about 5 GiB for synthetic input and additional space for scratch snapshots. Both exported revisions use the same current environment and probe. A dependency change needs separate investigation.

## Interpret the evidence

- Integration requires two reload modes per format, 256 matching tokens, exact restored bytes, four correct name/code pairs before EOS, zero swapouts, no new descriptors or pool workers, and scratch cleanup. Recall may include reasoning. The forced stop audit checks all visit offsets, physical KV and conv bytes, and continuation.
- Compare fixed-length and EOS-aware throughput separately. Inspect the report's limits, raw samples and VM deltas. A positive regression means worse performance. Swap or missing counters invalidate a pair. The harness allows two extra pairs for noise or threshold crossings. Investigate a regression. Repeat an inconclusive run when contention subsides.
- The synthetic 128K measurements cover raw reads only. Run long model contexts only when required for the task. Keep evidence under ignored `results/raw/` unless publishing it locally as a tracked report. For tracked reports verify the index with `git lfs ls-files`.
- At handoff report both commit IDs, sample counts, any failed gates, and which checks were skipped. Confirm scratch cleanup and GPU lock release.
