# SSD snapshot version 1

A single file starts with `INKKV001` (8 bytes), little-endian uint64 JSON
length, and UTF-8 JSON in a reserved 1 MiB header region. Each tensor begins
on a 16 KiB boundary, matching the benchmark machine's VM page size. Tensor
bytes use the native little-endian scalar representation; BF16 is transferred
as uint16 without numeric conversion. Padding is excluded from payload SHA.

The JSON records model repo/revision and model quantization config, KV bits
and group size, SHA-256 of prompt int32 token IDs, logical sequence offset,
and an ordered tensor manifest (name, dtype, shape, byte offset/length, SHA).
The overall SHA-256 hashes the concatenation of tensor bytes in manifest order.
The manifest includes the pending prefill argmax token, every global backing
allocation (including spare capacity and BF16 sink), the physical sliding rings,
and all nonempty conv slots, including conv state on global visits. Per-visit
metadata records class, capacity/window, logical offset, end and written positions,
and empty conv slots. Rings resume in their original physical layout.

Quantized global arrays use MLX affine packing. Each uint32 contains eight
4-bit or four 8-bit values in low-to-high order. The scale and bias arrays
store one entry per group of 32, 64 or 128 channels. The header identifies
the bit depth and group size. Restore validates the inferred channel count
against the metadata shapes before reading tensor payloads. Document
snapshots store the state before any question, including the final partial
chunk, and use the document token hash as the prompt identity.

Experimental sampled prefill uses the same layout with a distinct
eight-byte magic, `INKKVS01`. The JSON also contains `sampled_policy`
with the algorithm revision and effective chunk size. For example, the
sampled auto policy uses `coverage-v1-chunk-1024` and folded uses
`coverage-fold2-v1-chunk-1024`. Folded snapshots store all 48 visits after
the transition to full-depth computation. A shared-prefix session saves only
the active branch, without the in-memory checkpoint. Sampled and ordinary
snapshots cannot be interchanged. A policy or chunk-size mismatch also
fails when payload verification is disabled. Older readers reject the
sampled magic. The restore reproduces the saved approximate states.

Selective documents use `selective-v1-chunk-1024` in `sampled_policy`.
They persist all 48 visits. Rows for skipped passes are seeded from the
first pass for that chunk. The document ends with full-depth computation.
The novelty detector is local to ingestion and is never resumed on reload.

Fitted 4-bit snapshots require groups of 32 and `kv_fit` equal to
`affine-ls3-v1`. Their magic is `INKKVF01` for ordinary attention or
`INKKVQ01` for a sampled policy, including selective. The packed codes,
scales and biases have the same dimensions as the original 4-bit layout.
A different magic prevents older readers from mixing quantizers on append.

Save writes a uniquely named sibling `.tmp` file with mandatory macOS F_NOCACHE, full-fsyncs,
then atomically replaces the destination. Read also requires F_NOCACHE and
never silently falls back to cached reads. Unsupported platforms raise the
underlying I/O error. Identity mismatches raise SnapshotMismatchError; malformed,
truncated, or payload-corrupt snapshots raise SnapshotIntegrityError. SHA checks
are corruption checks, not authentication of untrusted files.

Read stages one tensor in an anonymous page-aligned mmap, fills it with
positional `os.preadv` reads, then imports the NumPy view into MLX with
`mx.asarray(..., copy=False)`. DLPack retains the view and anonymous mapping
for the tensor's lifetime: the read buffer becomes the tensor backing storage,
with no duplicate full-payload allocation. Both pointer and allocation length
are page-aligned; logical tensor lengths exclude rounded allocation tails.
Empty tensors use the ordinary constructor. The mmap is anonymous allocation only:
it never maps the snapshot file, and all file reads still require F_NOCACHE.
There is no whole-file staging or lazy file-page-fault path. Save similarly exposes one
contiguous tensor at a time. At 128K, a BF16 global K or V tensor is about 258 MiB;
this bounds CPU staging rather than duplicating the full multi-GiB snapshot.
RSS high-water telemetry includes earlier model loading and prefill, so it is
not an isolated allocation measurement. Spare capacity is deliberately serialized
for simple byte-exact restoration and bounded subsequent decode.

Run `uv run python -m bench.run --engine inkling-kv --ssd-roundtrip
--contexts 4096,32768,131072 --decode-tokens 256 --mask-budget-gb 1.5`, and repeat
with `--kv-bits 8`. The harness holds the GPU lock and keeps scratch snapshots
in a per-run directory under gitignored `kv_cache/`. It removes that directory
even if reset raises. Save precedes warm-reference decode. Reset releases the
mutated cache before reload.

Reported effective GB/s includes hashing, alignment, allocation and CPU-to-MLX
conversion (and full sync for writes); it is not a raw SSD bandwidth test.
Reloaded TTFT conservatively includes load plus the first newly computed decode
token, although the pending prefill token is available immediately after load.
Both outputs include that restored pending token. Steady-state decode excludes
it. Empty-cache prefill is kernel-warmed unless `--no-warmup` is supplied; it does
not mean cold model-weight loading. Vm counters are system-wide page deltas.

A fresh loaded adapter can resume without prefill using
`adapter.load_kv(path, prompt_sha256=expected_hash)`. The expected prompt identity
is required for validation, but neither prompt processing nor previous cache state
is required. After `reset()`, the existing expected prompt hash remains available.

## Load configuration and profiling (Phase 3A.2)

`load(path, identity, *, verify=True, config=ReadConfig(...))` preserves v1
snapshots. `ReadConfig` controls reader threads and chunk bytes (positive,
16-KiB-aligned); `bench.run` exposes `--ssd-read-threads` and
`--ssd-read-chunk-mib`. Offsets are aligned; the last read uses the exact tensor
length so odd tails are preserved without reading the next tensor's padding.
Short reads and EINTR are retried; EOF is rejected. Outstanding workers finish
before staging storage is closed, including when an error occurs.

Verification retains both v1 tensor and concatenated-payload SHA-256 checks.
Payload hashing consumes chunks in manifest order while later reads are in
flight. A worker computes the tensor SHA concurrently with payload hashing.
`verify=False` skips both byte checks but still validates identity, version,
file size, manifest layout and tensor shapes. It trusts local storage; stats
explicitly mark `verified=False`, and `payload_sha256` then represents the
manifest's claimed checksum, not an independently measured checksum.

`phases` reports seconds for opening/header validation, raw read completion,
verification work/wait, evaluated NumPy-to-MLX conversion and total load.
`read_verify_wall_s` measures the combined read/hash critical path;
`raw_read_s` and `verify_s` overlap, so their sum is not elapsed load time.
`tensor_sha256_s` separately records worker hash CPU wall time.
`phase_bytes` and `phase_gbps` give each phase's byte denominator; header uses
header bytes, data phases use tensor payload bytes, total uses file size.
Small manifest validation, resource cleanup and cache reconstruction contribute
to total but are not individually attributed. Timing is wall time, not CPU time.

The Mini loader checks for 40 sliding and eight global visits, four conv slots per
visit, consistent offsets, backing shapes and quantized parts before reading slabs.
An adapter with a loaded model additionally checks the visit order, head dimensions,
window, conv shapes and pending token against that model before installing the cache.
The header itself has no v1 checksum. Identity fields and structural checks cannot
detect every semantically plausible metadata edit.

The benchmark reuses one prefill and saved snapshot for two cold reloads, then
checks 256-token identity and needle recall for each. After timed decode, a separate
restore and re-save in the same verification mode audits reconstructed MLX bytes.
Reload timing and telemetry exclude audit I/O and checksums. `--ssd-sweep`
reads every tensor with 1/2/4/8 threads and 1/4/8/16 MiB chunks twice at 128K,
without hashing or MLX conversion. All files, including audit snapshots, are
removed on scope exit. Reload TTFT includes the adapter's identity and model
checks. Load GB/s uses the snapshot reader's own elapsed time. Legacy memory fields
ending in `_gb` use GiB, while throughput is decimal GB/s. Recall counts name/code
pairs in generated text before EOS, including reasoning if present. It does not
certify that a final answer was completed.

The explicit no-copy DLPack import is supported by MLX 0.32.5. A mutation probe
confirmed that `mx.array(np_buffer)` copies, while `mx.asarray(..., copy=False)`
shares storage. Lifetime and GPU arithmetic are covered by unit tests. External
backing allocations may not be included in MLX allocator peak counters; RSS and
VM telemetry must be read alongside Metal peak, especially with shared buffers.
