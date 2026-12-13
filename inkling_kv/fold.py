"""Experimental reduced-depth document ingestion for the pinned three-pass Mini."""

from contextlib import contextmanager

from .cache import GlobalKVCache

# Visits 6:18, 18:30 and 30:42 use the same twelve physical layers.
_VISITS = (*range(6), *range(6, 18), *range(6, 18), *range(6, 18), *range(18, 24))


@contextmanager
def two_pass(model, cache):
    """Temporarily shorten the loop, including the cache list seen by MLX."""
    visits = model.layer_indices
    if tuple(visits) != _VISITS or len(cache) != len(_VISITS):
        raise ValueError("folded prefill requires Inkling 2 Mini's three-pass layout")
    try:
        model.layer_indices = visits[:30] + visits[42:]
        yield cache[:30] + cache[42:]
    finally:
        model.layer_indices = visits


def _view(x):
    if isinstance(x, (tuple, list)):
        return tuple(part[:] for part in x)
    return x[:]


def expand(cache):
    """Seed the absent third pass once before full-depth tail processing.

    MLX slices give separate graph handles. Both visits can append to their
    own slabs after this point. Copy physical rings, including wrap position,
    and the four history slots, without dequantizing or replaying the prefix.
    """
    for previous, skipped in zip(cache[18:30], cache[30:42], strict=True):
        src, history = previous.caches
        dst, conv = skipped.caches
        if type(src) is not type(dst) or dst.offset or not src.offset:
            raise ValueError("unexpected cache at the third-pass boundary")
        dst.keys, dst.values = _view(src.keys), _view(src.values)
        dst.offset = src.offset
        if isinstance(dst, GlobalKVCache):
            dst._end, dst._written = src._end, src._written
        conv.cache = [slot[:] for slot in history.cache]


def skip_state(prev, target):
    """Append just the current chunk from a prior pass, preserving historical KV."""
    from inkling_kv import SlidingRingKVCache

    src, old = prev.caches
    dst, conv = target.caches
    if type(src) is not type(dst) or not 0 < dst.offset < src.offset:
        raise ValueError("misaligned loop state")
    if isinstance(dst, SlidingRingKVCache):
        dst.keys, dst.values = src.keys[:], src.values[:]
        dst._fetched = None
    else:
        start, end = dst.offset, src.offset
        for a, b in zip((*src.keys, *src.values), (*dst.keys, *dst.values), strict=True):
            b[..., start:end, :] = a[..., start:end, :]
    dst.offset = src.offset
    conv.cache = old.cache.copy()


class Novelty:
    """Online token history for deciding whether to shorten a whole body chunk."""

    def __init__(self):
        self.seen = set()
        self.pairs = set()
        self.tail = ()
        self.run = 0

    def repetitive(self, tokens):
        # Reset conservatively on diverse input. The next chunk must run in full.
        if len(self.seen) >= 65536:
            self.seen.clear()
            self.pairs.clear()
            self.run = 0
        fresh = peak = 0
        new_pair = False
        for token in tokens:
            gram = (*self.tail, token)
            self.tail = gram[-3:]
            pair = gram[-2:]
            if pair not in self.pairs:
                self.pairs.add(pair)
                new_pair = True
            if gram not in self.seen:
                self.seen.add(gram)
                fresh += 1
                self.run += 1
                peak = max(peak, self.run)
            else:
                self.run = 0
        return not new_pair and fresh <= len(tokens) // 10 and peak < 8


@contextmanager
def one_pass(model, cache):
    """Run the first loop and seed the two omitted visits for this chunk."""
    visits = model.layer_indices
    if tuple(visits) != _VISITS or len(cache) != len(_VISITS):
        raise ValueError("selective prefill requires Inkling 2 Mini's three-pass layout")
    global_attn = [layer.self_attn for layer in model.layers if not layer.is_sliding]
    try:
        model.layer_indices = visits[:18] + visits[42:]
        for attn in global_attn:
            attn.compact = True
        yield cache[:18] + cache[42:]
        for i in range(18, 42):
            skip_state(cache[6 + (i - 18) % 12], cache[i])
    finally:
        model.layer_indices = visits
        for attn in global_attn:
            attn.compact = False
