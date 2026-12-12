# Phase 3B follow-up

- [x] Stream global bias, sink and packed KV in Metal. Keep sliding attention bounded.
- [x] Audit short-prompt logits against the independent baseline.
- [x] Measure both formats through 128K and cold 8-bit reload at 256K.
- [x] Profile all chunks at 32K and 128K. Measure isolated calls through 256K.
- [x] Accelerate M5 global and sliding prefill and reduce temporary MoE traffic.
- [x] Repeat 256K 8-bit generation with a bounded buffer cache. Zero swapouts and 4/4 recall.
- [ ] Resolve the remaining code-sql flip at index 37 before changing the default.
- [x] Share unpacked KV tiles across packed global prefix queries. Verify all 256 generated tokens through 256K.
- [x] Measure NAX scheduling separately. Check packed prefetch, bias tiles and the 32K BF16 slowdown.
- [ ] Reduce repeated expert and loop memory traffic.
- [ ] Repeat both cold reload modes at 256K with the optimized runtime. Verify zero swapouts across the whole case.
- [ ] Revisit 512K when projected prefill falls below 20 minutes. Leave working-set headroom before a full 1M run.
