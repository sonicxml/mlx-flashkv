# Phase 3B follow-up

- [x] Stream global bias, sink and packed KV in Metal. Keep sliding attention bounded.
- [x] Audit short-prompt logits against the independent baseline.
- [x] Measure both formats through 128K and cold 8-bit reload at 256K.
- [ ] Match reference reduction and rounding through all 48 visits before changing the default.
- [ ] Reduce BF16 prefill time. Profile longer query tiles and overlap KV loads with matrix products.
- [ ] Repeat 256K on a quiet host with smaller chunks and allocator limits. Require zero system swapouts across prefill and both reload modes.
- [ ] After a clean 256K, run the full 512K and 1M model with headroom checks. Single-visit probes do not establish model quality, memory fit or reload times.
