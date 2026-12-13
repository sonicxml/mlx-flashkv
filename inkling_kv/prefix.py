"""One in-memory branch point for serial questions sharing a token prefix."""

from .cache import GlobalKVCache, SlidingRingKVCache


class Prefix:
    """Retain only bounded recurrent state. Global slabs are append-only below offset."""

    def __init__(self, tokens, chunk, reserve, mode, layout, *, document=False):
        if chunk <= 0 or type(reserve) is not int or reserve <= 0:
            raise ValueError("positive chunk and reserve required")
        # Sampled and folded body chunks must never touch the dense tail
        # in ANY branch. Round down so the fresh chunk schedule is unchanged.
        self.chunk, self.mode, self.layout = chunk, mode, layout
        # A separately prefilled document already includes its own dense tail.
        # Its exact end, even mid-chunk, is a valid continuation point.
        self.document = document
        self.guard = 0 if mode == "fused" or document else 1024
        self.offset = (len(tokens) - self.guard) // chunk * chunk
        if document:
            self.offset = len(tokens)
        elif self.offset < chunk:
            raise ValueError("shared prefix is too short for a complete body chunk")
        self.tokens = tuple(tokens[: self.offset])
        self.capacity = len(tokens) + reserve
        self.saved = None

    def validate(self, tokens, chunk, mode, layout):
        if self.document and self.saved is None:
            raise ValueError("document checkpoint was reset")
        if (
            self.chunk != (1024 if chunk == "auto" else int(chunk))
            or self.mode != mode
            or layout != self.layout
        ):
            raise ValueError("shared prefix configuration changed")
        if (
            len(tokens) < self.offset + max(1, self.guard)
            or tuple(tokens[: self.offset]) != self.tokens
        ):
            raise ValueError("prompt does not match the shared token prefix")
        if len(tokens) + 1024 > self.capacity:
            raise ValueError("shared prefix capacity exceeded")

    def capture(self, active):
        saved = []
        for entry in active:
            kv, conv = entry.caches
            if kv.offset != self.offset:
                raise ValueError("unaligned shared prefix")
            # Slices retain old MLX graph nodes on subsequent assignment.
            ring = (kv.keys[:], kv.values[:]) if isinstance(kv, SlidingRingKVCache) else None
            saved.append((entry, ring, conv.cache.copy()))
        self.saved = saved

    def restore(self, cache):
        """Restore into fresh wrappers. Never hold a second copy of global KV."""
        assert self.saved is not None
        indices = [i for i in range(len(cache)) if self.mode != "folded" or not 30 <= i < 42]
        for index, (prior, ring, history) in zip(indices, self.saved, strict=True):
            kv, conv = prior.caches
            if ring is None:
                # Clear the previous question and answer even beyond the new
                # prompt end. Snapshots include unused rows and the BF16 sink.
                if kv.offset > self.offset:
                    for array in (kv.keys, kv.values):
                        for part in array if isinstance(array, (tuple, list)) else (array,):
                            part[..., self.offset : kv.offset, :] = 0
                if isinstance(kv, GlobalKVCache):
                    kv._end = kv._written = self.offset
            else:
                kv.keys, kv.values = ring[0][:], ring[1][:]
                kv._fetched = None
            kv.offset = self.offset
            conv.cache = history.copy()
            cache[index] = prior
