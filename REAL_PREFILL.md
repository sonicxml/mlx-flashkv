# One million tokens under a recall constraint

**No configuration passed all four gates.** On the 48 GB M5 Pro, the fastest measured mean preserving the 4-bit control's answers was **1,419.34 s (23m 39s)**. The fastest individual seed took 1,410.59 s. Removing two recurrent passes made ten minutes possible but lost eight of the control's 17 correct answers on net. The control itself got only two distant joins right out of 18. Use these results for retrieval of inserted facts in real prose and code. They do not establish general reading comprehension.

## Measurement

[Stage 1](REAL_EVAL.md) froze the documents and selected plain 4-bit global KV, group size 32. All runs use the same Mini weights and sampled attention. The [Stage 2 report](results/real_prefill.json) contains the full profile, individual output tokens, timings, memory counters and checks for another 54 independent document builds. Each policy used five seeds per length through 512K and three at 1M. No reused prompt, saved state or future question entered ingestion. The 1,048,576-position window contains 1,048,467 document tokens and room for the longest question and the response. Timings start after model loading, tokenization and input synchronization and end after first-token selection and pending cache writes. Time to capture the in-memory checkpoint and each independent question is recorded separately.

| 1M policy | Mean s | tok/s | Peak Metal GiB | Swapout pages | Correct by seed /15 | Mean / worst | Direct /18 | Join /18 | Max /9 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Plain 4-bit | 1474.46 | 711.1 | 28.79 | 0 | 4, 7, 6 | 37.8 / 26.7% | 12 | 2 | 3 |
| Last layer writes KV only on body chunks | 1419.34 | 738.7 | 28.79 | 0 | 4, 7, 6 | 37.8 / 26.7% | 12 | 2 | 3 |
| One pass and shorter attention prefix | 479.32 | 2187.4 | 28.79 | 0 | 2, 4, 3 | 20.0 / 13.3% | 5 | 1 | 3 |
| One pass with fitted correction | 498.90 | 2101.6 | 28.91 | 0 | 4, 2, 3 | 20.0 / 13.3% | 5 | 2 | 2 |

Scores use visible responses. Both free and decimal modes agreed on the totals at 1M. One unrestricted answer in the corrected case hit the token cap and counted as a miss. The corrected model has an additional one-time 114.33 s calibration cost. All three alternatives were evaluated on the same seeds without retuning.

| Window | Control s | Last layer s | Time saved | One pass s | Corrected s | Decimal correct, control and last layer | One pass | Corrected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128K | 140.98 | 138.54 | 1.73% | 60.13 | 61.20 | 49/75 | 21/75 | 10/75 |
| 256K | 313.85 | 301.25 | 4.01% | 119.67 | 123.29 | 35/75 | 18/75 | 18/75 |
| 512K | 697.36 | 664.99 | 4.64% | 238.73 | 246.46 | 31/75 | 19/75 | 15/75 |
| 1M | 1474.46 | 1419.34 | 3.74% | 479.32 | 498.90 | 17/45 | 9/45 | 9/45 |

All 18 last-layer runs matched every first token and all 270 free and 270 decimal streams from Stage 1, including failures. At 128K unrestricted recall was 42/75 in both full-depth runs. There were 11 unfinished answers. At 512K the corrected variant scored 14/75 unrestricted. The other aggregate unrestricted scores equal the decimal totals. At 1M the last-layer times were 1,420.15, 1,427.29 and 1,410.59 s. All three improved, by 47–63 s each. Mean follow-up prefill including restoring the document was 2.08 s. Peak process RSS was 16.64 GiB. These are separate sweeps, with no interleaved order randomization. One 128K seed slowed by 0.20 s. Zero swapouts refers to the system counter delta during each run, independent of pre-existing swap use.

## Full prefill profile

Seed 27183, 1,024 chunks, 8,192 global and 40,960 sliding calls, 49,152 MoE visits. The ordinary dispatch probe took **1,496.62 s** including 8.55 s building the lazy graph and 1,487.84 s inside blocking evaluations. The latter includes GPU execution. It cannot be attributed to idle CPU or dispatch overhead. Clearing the allocator took 0.006 s after prefill. Both profiling runs recorded zero swapouts.

Synchronizing each operation separately took **1,629.84 s**, 8.9% more than the dispatch probe. The rows below are exclusive measured times from this slower run. With added barriers, build, submit and blocking time summed to 24.47, 27.57 and 1,577.87 s respectively. The timer covers 0.07 s of extra setup around the timed section. These values were not rescaled to the uninstrumented average.

| Component | Seconds | % | TFLOP/s | Logical GB/s | Compute s | Traffic s |
|---|---:|---:|---:|---:|---:|---:|
| Global attention | 581.57 | 35.68 | 15.90 | 6.31 | 375.21 | 11.96 |
| Residuals, controllers, norms and surrounding operations | 235.85 | 14.47 | 0.50 | 10.32 | 4.82 | 7.93 |
| Attention projections, head preparation and gating | 215.07 | 13.20 | 12.59 | 10.00 | 109.81 | 7.00 |
| Expert up | 148.23 | 9.09 | 14.42 | 78.11 | 86.70 | 37.72 |
| Expert gate | 147.81 | 9.07 | 14.46 | 78.34 | 86.70 | 37.72 |
| Expert down | 147.68 | 9.06 | 14.47 | 78.41 | 86.70 | 37.72 |
| Sliding attention | 62.38 | 3.83 | 8.98 | 79.85 | 22.74 | 16.23 |
| Expert routing | 27.70 | 1.70 | 1.07 | 76.38 | 1.20 | 6.89 |
| Expert activation | 24.08 | 1.48 | — | 115.56 | — | 9.06 |
| Expert combine | 20.34 | 1.25 | 0.09 | 102.64 | 0.08 | 6.80 |
| Sliding ring update | 11.15 | 0.68 | — | 30.81 | — | 1.12 |
| Quantize and write global KV | 3.11 | 0.19 | — | 14.51 | — | 0.15 |
| Chunk evaluation, graph tail and bookkeeping | 3.91 | 0.24 | — | — | — | — |
| Profiling expert indices | 1.04 | 0.06 | — | — | — | — |

The same measurements grouped by pass give 186.27 s before the loop, 380.88, 429.20 and 430.23 s in the three recurrent passes, 199.43 s after the loop and 3.91 s outside the layers. These are a second partition of the same work. The [profiler](bench/real_profile.py) records the complete cross-tabulation and per-component host times.

The roofline uses the previously [measured dense BF16 rate](STATUS.md#isolated-global-prefill) of 24.65 TFLOP/s and the supplied bandwidth ceiling of 307 GB/s. Compute seconds divide useful FLOPs by that rate. A multiply-add counts twice. Attention counts four operations per head dimension and visible query-key pair for QK and PV plus a 16-wide relative bias product over the 1,024-key band. Sampled keys count only when read. Projections use matrix dimensions and routed experts use actual routed row counts. Residual FLOPs count controller products only. Some kernels have only a byte estimate. Traffic seconds divide logical tensor bytes by peak bandwidth. The model counts packed operands and scales, selected expert weights, inputs and outputs. It omits repeated tile fetches, intermediate operations, cache effects and some convolution and reduction work. **These are logical traffic estimates. Hardware DRAM counters were unavailable.** The models for residuals and pointwise operations are especially incomplete.

## What the ten-minute target requires

The control needs a **2.457×** improvement, saving 874.46 s. Global attention and the MoE together took 1,097.41 s in the profile. Global attention already uses Metal matrix operations, shared packed KV tiles, lookahead loads before PV and causal skipping. Raising its observed 15.90 TFLOP/s to 20 would save about 119 s in the profile if all other costs stayed fixed. Even eliminating all its 581.57 s leaves over 1,000 synchronized seconds. Packing and host graph construction offer little time to recover.

Across modeled components the compute estimate is 773.96 s. Summing the larger of each component's compute and traffic estimates gives 799.82 s for serial execution. A simpler optimistic calculation keeps just global QK and PV (9.242 PFLOP), sliding QK and PV (0.527), expert matrix products (6.412) and attention projections (2.707). That is 766.26 s at the assumed throughput. Dropping a whole global visit and 1/48 of all expert and projection work, even on the tail, still gives **711.69 s**. This understates the work of the last-layer experiment, which must write KV and process the full tail. Those matrix products alone would require **29.24 sustained TFLOP/s** for 600 s, before any other operations.

That estimate is conditional on the measured BF16 rate, the current matrix algorithms and fixed work. It is neither an absolute hardware limit nor a proof against other algorithms. The 23m 39s result is the best measured mean under the recall constraint. A ten-minute target needs substantially less computation or higher sustained throughput. A useful next experiment would distill a model trained for fewer recurrent passes and directly supervise distant fact binding on disjoint documents. Another option is faster hardware with at least 2.37× the observed end-to-end throughput and enough memory. For repeated questions on a fixed document, use a verified checkpoint and budget the first read separately.

## Experiments and reproduction

The [last-layer change](inkling_kv/terminal.py) preserves all three recurrent passes. Only visit 47 has no downstream layer. For interior chunks it updates K/V, their short convolution histories and the offset. It omits attention over the prefix and the output and feed-forward computations. Two three-row output histories are replaced by the full tail before any observable output. The first chunk and at least the last 1,024 rows run normally. Intermediate shared-prefix checkpoints are excluded. This is an opt-in optimization of the existing sampled policy. It preserves that policy's approximation. On 3,072, 4,097 and 65,537 tokens the ordinary and optimized paths produced identical serialized cache payload hashes and 256 matching continuation tokens per case.

The [reduced-depth experiment](bench/real_schedule.py) used a fixed schedule independent of text, answers and repetition. On 1,021 of 1,024 chunks it used the first loop pass, capped the remote prefix at 12,288 rows per head and copied state into omitted visits. The first chunk and full tail used all 48 visits. This was a joint change to attention and recurrence, so the loss cannot be assigned to one of them in isolation.

The [correction](inkling_kv/correction.py) added a 6,144 by 10,240 linear map from visits 11, 17 and 47 to predict residuals for visits 23, 29, 35, 41 and 47. Its input was the current chunk's dequantized KV. No extra tokens were selected. Ridge regression used 65,536 training rows of Python and Git documentation excluded from the evaluation sources. On 7,168 subsequent rows in the calibration sequence, mean squared error before repacking fell from 1.48271 to 0.80697 (45.57%). Correct answers did not increase at 1M. Both shortened schedules stay confined to in-memory experiments. The [exact calibration file](results/real_correction.npz) is retained in LFS for replay.

After preparing the [corpus](REAL_EVAL.md#how-to-reproduce), run commands serially. Each GPU command owns the shared lock. Use a new output directory per candidate.

```sh
d=results/raw/reproduction
mkdir -p "$d"
uv run python -m bench.real_profile --out "$d/profile.json"
uv run python -m bench.real_profile --dispatch --out "$d/dispatch.json"
uv run python -m bench.terminal_audit --out "$d/audit.json"
uv run python -m bench.real_quality --terminal-kv --out "$d/quality.json"
for n in 131072 262144 524288 1048576; do
  uv run python -m bench.real_eval --context "$n" --format 4 --terminal-kv --out "$d/terminal"
done
uv run python -m bench.real_gate "$d/terminal" --out "$d/terminal-gate.json"
```

To test one pass, replace `--terminal-kv` with `--schedule uniform` for evaluation and `--uniform` for the short probe. For the correction also supply `--correction results/real_correction.npz`. To refit, use `uv run python -m bench.calibrate --weights results/raw/refit.npz --out results/raw/refit.json`. The experiment records the actual weights' SHA-256.

The [gate](bench/real_gate.py) pins the Stage 1 LFS report, checks the complete set of 18 documents and requires the same model, environment, revision within each candidate, policy, inputs and response protocol. It reconstructs document hashes, question tokens, emitted text and scores. It exits with status 1 after writing results when any goal fails. Each 1M seed must take under 600 s. All lengths must meet both mean and worst-seed total recall in both modes, with peak Metal at most 30 GiB and zero system swapout pages. Treat public seeds as a regression suite. Future model selection needs an independently held-out set.

The short probes gave the same outputs as Stage 1 for all three variants. Only 4/10 4-bit traces matched the independent BF16 goldens. Those prompts do not exercise body changes. The baseline integration gate separately passed 10/10 BF16 goldens, exact saved bytes, fixed continuations and both reload modes in BF16 and 8-bit. The default regression probes measure those established paths. The long-answer and terminal audits exercise the changes directly.

## Verification record

| Comparison | Change | Valid pairs | Result |
|---|---|---:|---|
| `0b52886` → `ceec8d5` | Corpus and asymmetric KV | 2 | Pass |
| `5b471dd` → `63be33c` | Profiling and uniform schedule | 2 | Pass |
| `63be33c` → `a9bc8d4` | Correction | 2 | Pass |
| `a9bc8d4` → `37c25a6` | Last-layer KV writes | 2 | Pass |
| `0b52886` → `00143fd` | Entire code change including paired gate | 2 | Pass |

The first uniform integration attempt recorded 228 system swapout pages. The first final integration attempt recorded 124. Both failed the zero-swapout rule. The report retains these counters. Each retry passed without changing code or thresholds. Final runs `20261214-195921-adc078` and `20261214-200019-506c00` passed. The final comparison found no noisy metrics. Fixed-length and EOS-aware throughput changed by −0.32% and −0.73% in BF16 and −0.15% and −0.44% in 8-bit. Fast checks passed Ruff formatting, lint, ty and 109 tests.
