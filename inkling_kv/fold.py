"""Experimental two-pass document ingestion for the pinned three-pass Mini."""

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
