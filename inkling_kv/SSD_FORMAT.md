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

Save writes a sibling `.tmp` file with mandatory macOS F_NOCACHE, full-fsyncs,
then atomically replaces the destination. Read also requires F_NOCACHE and
never silently falls back to cached reads. Unsupported platforms raise the
underlying I/O error. Identity mismatches raise SnapshotMismatchError; malformed,
truncated, or payload-corrupt snapshots raise SnapshotIntegrityError. SHA checks
are corruption checks, not authentication of untrusted files.

Read stages one tensor in a bytearray, converts it to an evaluated MLX array,
then releases staging before reading the next tensor. There is no whole-file
bytearray, mmap, or safetensors lazy page-fault path. Save similarly exposes one
contiguous tensor at a time. At 128K, a BF16 global K or V tensor is about 258 MiB;
this bounds CPU staging rather than duplicating the full multi-GiB snapshot.
RSS high-water telemetry includes earlier model loading and prefill, so it is
not an isolated allocation measurement. Spare capacity is deliberately serialized
for simple byte-exact restoration and bounded subsequent decode.

Run `uv run python -m bench.run --engine inkling-kv --ssd-roundtrip
--contexts 4096,32768,131072 --decode-tokens 256 --mask-budget-gb 1.5`, and repeat
with `--kv-bits 8`. The harness owns the GPU lock and deletes its snapshot in a
finally block. Scratch snapshots live in gitignored `kv_cache/`. Save happens
before warm-reference decode; reset releases the mutated cache before reload.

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
