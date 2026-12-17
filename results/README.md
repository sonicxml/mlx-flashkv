# Reading the benchmark reports

Git LFS stores the JSON files. Run `git lfs pull` if a file contains a pointer instead of measurements. Local JSONL and scratch reports in `raw/` are ignored.

| Report | What it measures |
| --- | --- |
| [Real prefill profile and experiments](real_prefill.json) | Full 1M profile, 54 candidate runs, paired scores, [calibrated correction](real_correction.npz), failed gates and regression checks |
| [Real document evaluation](real_documents.json) | Mixed documents, strict visible scores, all five KV configurations, drift and regression checks |
| [Split KV](phase2_measurements.json) | Prefill, decode and memory counters for BF16 and 8-bit global KV |
| [Initial snapshots](phase3_ssd_measurements.json) | Cold save and restore before the slab reader |
| [Parallel reader](phase3_ssd_io_opt.json) | Verified and unverified cold loads through 128K, with the thread and chunk sweep |
| [Fused attention](phase3b_fused_attention.json) | Experimental global kernels, golden differences, 256K cold reload and single-visit long probes |
| [M5 prefill](phase3b_prefill_opt.json) | Full synchronized profiles, isolated kernels, 32K–256K generation, golden replay, 4K restores and default-path comparison |
| [Packed KV reuse](phase3b_packed_reuse.json) | Paired M5 kernel samples, packed model results through 256K, verification and projections |
| [NAX scheduling](phase3b_nax_schedule.json) | Packed prefetch, interior bias tiles, paired kernel samples, full runs through 256K and the BF16 control |
| [Residual fusion](phase3b_residual_fusion.json) | Synchronized expert and residual timings, module equivalence, regression checks and model runs through 256K |
| [Tile sampling](phase3b_sampled_tiles.json) | Rejected 16K prefix policy and recall failures at 128K and 256K |
| [Strided sampling](phase3b_strided_prefill.json) | Fixed 32K policy, 40K restores and remaining 256K recall miss |
| [Adaptive sampling](phase3b_sampled_coverage.json) | Opt-in prefill through 512K, 128K independent seed, drift from full attention, reloads and 1M estimate |
| [Two-pass prefill](phase3b_folded.json) | Experimental reduction in loop visits, output drift and failed 256K recall |
| [Shared prefix](phase3b_prefix_reuse.json) | Fresh versus reused questions, full payload and greedy token checks through 128K |
| [Full-window document](phase3b_million.json) | 4-bit KV, capacity checks, first reads, independent questions, visible recall and cold restarts through 1M |
| [Selective document prefill](phase3b_selective.json) | 128K and 1M repetition tests, 4-bit fitting, teacher-forced distributions, project-text control, recall and SSD replay |
| [Adaptive loop depth](phase3b_adaptive_depth.json) | Separate recurrence experiment with matched ordinary prompts through 256K |
| [Cleanup smoke test](review_smoke.json) | 4K continuation and synthetic read layouts |
| [First comparison](verification_ab.json) | Inconclusive due to variation in fixed-length BF16 decode |
| [Repeat comparison](verification_final.json) | Three valid pairs with both stopping policies and synthetic 128K reads |
| [Integration](verification_integration.json) | BF16 golden results and both 4K snapshot formats with a forced stop |

The reports retain the original source hashes, revision IDs, timings, output tokens and dirty flags. Local hostnames, model cache paths and output paths have been removed. Hardware and software versions remain for reproducibility.

## Revision guide

The commit IDs in the reports predate the history cleanup. These are the corresponding revisions in the current history. A recorded SHA identifies the checked-out base at measurement time. For runs with uncommitted changes, consult the source hashes where available.

| Recorded ID | Current ID | Role |
| --- | --- | --- |
| `5457ba2` | `d9871af` | Split cache baseline |
| `6415fc0` | `995acdd` | Instrumented snapshot reader |
| `b760ab5` | `74bbe98` | Cleanup smoke test |
| `585a12e` | `49a48b2` | Comparison baseline |
| `47d54cc` | `7776778` | First comparison candidate |
| `1f20174` | `d234291` | Repeat comparison and integration candidate |

The earliest benchmark and golden records refer to development revisions from before the standalone repository. Their original IDs remain as provenance. The pinned model revision is a Hugging Face identifier and is independent of Git history in this repository.
