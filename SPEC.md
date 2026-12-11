# Design goals

The project explores whether Inkling 2 Mini can resume a million-token session from SSD on Apple silicon. [Published measurements](STATUS.md) include an experimental 256K run with swap activity. The million-token budget below is an estimate.

## Memory model

The model has 24 physical layers and 48 visits. Each visit retains independent attention and short-convolution state. Forty visits use 1,024-row sliding windows. Eight retain the entire sequence.

For a single token, the eight global visits store `8 × 8 KV heads × 128 dimensions × 2` scalars. BF16 uses 32 KiB per token. With 8-bit values, every 64 scalars also need a BF16 scale and bias, for a total of 17 KiB per token.

| Persistent allocation | Estimated size at 1,000,000 tokens |
| --- | ---: |
| Pinned model weights | 17.3 GB |
| 8-bit global KV | 17.4 GB |
| BF16 sliding rings | 0.17 GB |

These estimates exclude transient activations, attention masks, convolution state, allocator overhead and the operating system. Dense relative-position masks remain a scaling limit for reference attention. Experimental fused global attention streams the bias and sink.

## Correctness and measurement

- Preserve chronology across ring wraps and independent state across repeated layer visits. Reject global capacity overflow.
- Verify snapshot identity and layout before allocating tensor storage. Compare restored bytes and greedy token IDs with a reference in the same precision. See the [v1 format](inkling_kv/SSD_FORMAT.md).
- Measure time to the first newly computed token after a cold SSD load. Report verification cost separately from model prefill and steady-state decode.
- Check retrieval quality separately from token identity. Longer-context retrieval, code question answering and improving fused attention parity remain future work.
- Record hardware class, package versions, model revision, benchmark settings, RSS, Metal peak and system-wide VM deltas. Keep hostnames and local paths out of published results.
