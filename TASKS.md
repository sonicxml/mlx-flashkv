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
- [x] Reduce repeated expert and loop memory traffic.
- [ ] Repeat both cold reload modes at 256K with the optimized runtime. Verify zero swapouts across the whole case.
- [x] Compare tile, strided and adaptive sampling against full attention. Keep approximation opt-in.
- [x] Run sampled 512K 8-bit generation. Verify 4/4 recall, zero swapouts and bounded scratch.
- [ ] Evaluate sampled prefill on broader long-document tasks beyond synthetic recall.
- [ ] Check working-set headroom and quality beyond the sampling cap before a full 1M run.
- [x] Test one and two passes on document body chunks. Record the 256K two-pass failure and retain the reference default.
- [x] Verify serial prefix reuse against independent prefill, including exact cache payloads and 256 tokens through 128K.
- [ ] Test diverse questions, long variable suffixes and multi-document workloads before generalizing the reuse results.
