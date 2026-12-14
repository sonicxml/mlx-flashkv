# Real documents and distant facts

The [measurements](results/real_documents.json) cover 87 independent document ingestions on the 48 GB M5 Pro. There are five seeds per format at 128K, 256K and 512K and three seeds at 1M. Each document has 15 questions, asked twice with different output constraints. The document contains real prose and code. The inserted facts and questions are synthetic. This measures retrieval and simple operations on inserted facts, with no claim about comprehension of the surrounding books or code.

## How to reproduce

Use Python 3.12 and the pinned dependencies. Download and tokenize the corpus once. The model commands acquire the shared GPU lock. Run one at a time. Each sweep creates a new file for each seed and refuses to overwrite it.

```sh
uv sync --locked --python 3.12
uv run python -m bench.real_corpus results/raw/real/corpus
uv run python -m bench.real_quality --out results/raw/quality.json
for n in 131072 262144 524288 1048576; do
  for mode in 4 8 bf16 k8v4 k4v8; do
    if [ "$n" = 1048576 ] && [ "$mode" = bf16 ]; then continue; fi
    uv run python -m bench.real_eval --context "$n" --format "$mode" --out results/raw/replay
  done
done
uv run python -m bench.real_report results/raw/replay --out results/raw/replay.json
```

The [source manifest](bench/real_sources.tsv) pins 27 Project Gutenberg texts, CPython 3.12.8 and Git 2.47.1 by SHA-256. A changed download fails closed. The original archives remain local. Preserve the original downloads if upstream mirrors change. The reader strips book headers and footers, excludes tests and generated trees by path and size filters, and rejects paragraphs when at least a quarter of normalized 12-word shingles have appeared before. Short paragraphs are checked as a whole. This removes exact and many near duplicates. It cannot guarantee every phrase is unique. The remaining 12.30M tokens are stored as verified 4,096-token blocks. Each document draws without replacement from shuffled pools in a 2:1:1 mix of books, Python and C. Different documents may overlap. The public seeds are 27183, 55217, 70439, 11681 and 83903, with the first three at 1M.

Each seed assigns six random inventory numbers to depots and assigns teams to those depots. Number facts occur near 2%, 22%, 45%, 55%, 77% and 98% with independent jitter. The corresponding team records are at least 44% of the document away. Six questions name a depot, six ask for a team's depot number without naming the depot, and three ask for the larger number at two distant depots. A maximum can sometimes be guessed after retrieving only one number. The join score is the stronger test of binding. Question order is shuffled. The model receives only document tokens during prefill. Each continuation restores the document state, with no answer history or selection by expected answer. The longest question plus the 64-token free response budget fills the window.

Both scores use the visible assistant text channel with a fixed answer prefix. The decimal response takes the highest-logit three-digit token twice after a space. All one million six-digit strings are allowed, including strings absent from the document. Free generation is independently greedy for up to 64 tokens. It must finish and emit exactly one six-digit number, allowing whitespace, a thousands separator, a final period and the end-message delimiter. Extra text, hidden reasoning and unfinished output score zero. The first 128K plain 4-bit free sweep exposed formatting failures, so the paired grammar was added and all scored runs restarted. Both metrics are retained. The validator re-tokenizes the frozen corpus inputs, decodes the recorded token streams and checks the scores, window size, pairings and seed counts. A public benchmark still needs unseen seeds and independent evaluation for future model selection.

## Results

All cases use sampled attention and the full 48 visits. The 8-bit mode uses groups of 64. Other quantized modes use groups of 32, including both halves of asymmetric KV. Mixed widths are opt-in, in memory only. BF16 denotes KV storage, with model weights identical in every test. BF16 KV alone needs roughly 32 GiB at 1M, so that case exceeds the machine budget with weights and workspaces.

Each score is mean/worst across whole seeds in percent. Direct, Join, Max and All use the decimal grammar. Free covers all unrestricted answers. Time is mean document prefill after loading and tokenization. Throughput divides all document tokens by total prefill seconds. Peak Metal and total system swapout pages include both types of continuation. Nonzero system swapouts can reflect other applications and disqualify those samples as clean timing evidence. The report includes raw answers, per-seed times, RSS, question latency and decode rates. Runs were serial. Small timing differences do not establish a speed advantage.

| Window | KV | Prefill s | tok/s | Metal GiB | Swap pages | Direct | Join | Max | All | Free |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128K | 4 | 140.98 | 928.9 | 20.03 | 0 | 96.7/83.3 | 33.3/16.7 | 66.7/66.7 | 65.3/53.3 | 56.0/26.7 |
| 128K | 8 | 141.02 | 928.7 | 20.94 | 0 | 100.0/100.0 | 43.3/16.7 | 80.0/66.7 | 73.3/66.7 | 64.0/33.3 |
| 128K | BF16 | 141.02 | 928.7 | 22.87 | 0 | 93.3/83.3 | 33.3/16.7 | 73.3/33.3 | 65.3/53.3 | 58.7/40.0 |
| 128K | K4V8 | 141.07 | 928.4 | 20.55 | 0 | 90.0/83.3 | 33.3/16.7 | 66.7/33.3 | 62.7/53.3 | 52.0/20.0 |
| 128K | K8V4 | 140.98 | 928.9 | 20.55 | 0 | 96.7/83.3 | 33.3/16.7 | 86.7/66.7 | 69.3/60.0 | 64.0/53.3 |
| 256K | 4 | 313.85 | 834.9 | 21.29 | 0 | 90.0/66.7 | 6.7/0.0 | 40.0/0.0 | 46.7/26.7 | 46.7/26.7 |
| 256K | 8 | 313.38 | 836.2 | 23.06 | 0 | 93.3/66.7 | 20.0/16.7 | 53.3/0.0 | 56.0/46.7 | 56.0/46.7 |
| 256K | BF16 | 312.36 | 838.9 | 26.87 | 32 | 93.3/83.3 | 20.0/0.0 | 46.7/0.0 | 54.7/40.0 | 54.7/40.0 |
| 256K | K4V8 | 311.27 | 841.8 | 22.30 | 0 | 93.3/83.3 | 20.0/16.7 | 40.0/0.0 | 53.3/46.7 | 52.0/40.0 |
| 256K | K8V4 | 313.72 | 835.2 | 22.30 | 0 | 93.3/66.7 | 20.0/0.0 | 46.7/0.0 | 54.7/40.0 | 54.7/40.0 |
| 512K | 4 | 697.36 | 751.7 | 23.79 | 0 | 76.7/66.7 | 3.3/0.0 | 46.7/0.0 | 41.3/33.3 | 41.3/33.3 |
| 512K | 8 | 696.84 | 752.2 | 27.31 | 0 | 83.3/66.7 | 6.7/0.0 | 53.3/33.3 | 46.7/40.0 | 46.7/40.0 |
| 512K | BF16 | 715.45 | 732.7 | 34.87 | 128428 | 80.0/66.7 | 6.7/0.0 | 40.0/0.0 | 42.7/33.3 | 42.7/33.3 |
| 512K | K4V8 | 736.85 | 711.4 | 25.80 | 7102 | 83.3/83.3 | 6.7/0.0 | 40.0/33.3 | 44.0/40.0 | 44.0/40.0 |
| 512K | K8V4 | 697.59 | 751.4 | 25.80 | 0 | 83.3/66.7 | 6.7/0.0 | 46.7/33.3 | 45.3/40.0 | 45.3/40.0 |
| 1024K | 4 | 1474.46 | 711.1 | 28.79 | 0 | 66.7/50.0 | 11.1/0.0 | 33.3/0.0 | 37.8/26.7 | 37.8/26.7 |
| 1024K | 8 | 1500.30 | 698.8 | 35.81 | 167075 | 66.7/50.0 | 5.6/0.0 | 22.2/0.0 | 33.3/20.0 | 33.3/20.0 |
| 1024K | K4V8 | 1472.96 | 711.8 | 32.80 | 21316 | 66.7/50.0 | 11.1/0.0 | 22.2/0.0 | 35.6/26.7 | 35.6/26.7 |
| 1024K | K8V4 | 1473.84 | 711.4 | 32.80 | 96232 | 61.1/50.0 | 5.6/0.0 | 22.2/0.0 | 31.1/26.7 | 31.1/26.7 |

Plain 4-bit scored 17/45 at 1M in both modes. It retained 12/18 direct answers but only 2/18 joins and 3/9 maxima. All 45 unrestricted responses finished. Neither asymmetric variant surpassed plain 4-bit at 1M and both exceeded 30 GiB. The 8-bit result also had memory pressure. Keep the default unchanged.

## Numerical controls

Greedy matches compare all tokens of the ten pinned prompts to the unchanged reference BF16 baseline. Divergence is mean KL in nats from fused BF16 on identical histories. We scored 64 positions per prompt and 64 per independent 1,024-token block of a separate mixed text sample, 640 and 1,024 positions respectively. These are short-context diagnostics.

| KV | Greedy | Prompt KL | Corpus KL |
|---|---:|---:|---:|
| BF16 | 9/10 | 0 | 0 |
| 8 | 7/10 | 0.001172 | 0.002021 |
| 4 | 4/10 | 0.003980 | 0.003763 |
| K8/V4 | 7/10 | 0.001794 | 0.002772 |
| K4/V8 | 5/10 | 0.003477 | 0.003408 |

All 75 free pilot streams reproduced exactly. The comparison from `0b52886` to `ceec8d5` passed with two valid pairs. Integration passed all ten reference goldens and both reload modes for BF16 and 8-bit. The main regression checks use independent reference goldens and cold SSD replay on the established symmetric paths. The mixed formats reject SSD persistence. The 1M test uses no SSD checkpoint and never carries a document prefix between seeds.
