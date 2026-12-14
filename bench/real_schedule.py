"""Experimental fixed-depth body schedule. Never use it for symmetric snapshots."""

from bench.real_eval import DocumentAdapter


def shortened(offset, size, stop):
    # The first chunk initializes every cache, and at least 1K tail rows see
    # all 48 visits. Decisions depend only on geometry.
    return offset >= 1024 and size == 1024 and offset + size <= stop


class UniformAdapter(DocumentAdapter):
    def __init__(self, weights=None):
        super().__init__("4")
        self.correction = None
        if weights is not None:
            from inkling_kv.correction import Correction

            self.correction = Correction.load(weights)
        self.stop = 0
        self.reduced = 0

    def _snapshot_identity(self, prompt_sha256=None):
        raise ValueError("reduced depth is an in-memory experiment")

    def prefill(self, tokens, progress=False):
        self.stop = len(tokens) - 1024 if self._shared is None else 0
        self.reduced = 0
        try:
            result = super().prefill(tokens, progress=progress)
            result["reduced_chunks"] = self.reduced
            return result
        finally:
            self.stop = 0

    def body(self, ids):
        from inkling_kv.fold import one_pass

        with one_pass(self.lm.model, self.cache) as active:
            self.lm(inputs=ids, cache=active, skip_logits=True)
        if self.correction is not None:
            self.correction.apply(self.cache, ids.shape[1])

    def _step_logits(self, ids):
        if self.stop and shortened(self.cache[0].caches[0].offset, ids.shape[1], self.stop):
            self.body(ids)
            self.reduced += 1
            return None
        return super()._step_logits(ids)
