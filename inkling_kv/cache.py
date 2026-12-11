"""Fixed-capacity global KV and bounded chronological sliding rings.

Only single-sequence inference is supported. Capacity exhaustion is explicit;
no history-sized reallocations occur. Sliding attention receives a temporary
chronological view including the entire current prefill block, while persistent
storage retains exactly the last window. Short-convolution state stays upstream.
"""

import mlx.core as mx
from mlx_vlm.models.cache import AttentionSinkKVCache, QuantizedKVCache


class GlobalKVCache(AttentionSinkKVCache):
    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity

    def update_and_fetch(self, keys, values):
        stop = self.offset + keys.shape[2]
        if stop > self.capacity:
            raise ValueError(f"global KV capacity {self.capacity} exceeded: {stop}")
        if self.keys is None:
            self.keys = mx.zeros((*keys.shape[:2], self.capacity + 1, keys.shape[-1]), keys.dtype)
            self.values = mx.zeros(
                (*values.shape[:2], self.capacity + 1, values.shape[-1]), values.dtype
            )
        assert self.values is not None
        self.keys[..., self.offset : stop, :] = keys
        self.values[..., self.offset : stop, :] = values
        self.offset = self._end = self._written = stop
        return self.keys[..., :stop, :], self.values[..., :stop, :]


class GlobalQuantizedKVCache(QuantizedKVCache):
    def __init__(self, capacity: int, group_size: int = 64):
        super().__init__(group_size=group_size, bits=8)
        self.capacity = capacity

    def update_and_fetch(self, keys, values):
        if self.offset + keys.shape[2] > self.capacity:
            raise ValueError("quantized global KV capacity exceeded")
        if self.keys is None:

            def allocate(x):
                shapes = (x.shape[-1] // 4, x.shape[-1] // self.group_size)
                prefix = (*x.shape[:2], self.capacity)
                return (
                    mx.zeros((*prefix, shapes[0]), mx.uint32),
                    mx.zeros((*prefix, shapes[1]), x.dtype),
                    mx.zeros((*prefix, shapes[1]), x.dtype),
                )

            self.keys, self.values = allocate(keys), allocate(values)
        return super().update_and_fetch(keys, values)


class SlidingRingKVCache(AttentionSinkKVCache):
    def __init__(self, window: int = 1024):
        super().__init__(window)
        self.window = window
        self._fetched = None

    def _ordered(self, array):
        count = min(self.offset, self.window)
        start = (self.offset - count) % self.window
        if start + count <= self.window:
            return array[..., start : start + count, :]
        return mx.concatenate([array[..., start:, :], array[..., :start, :]], axis=2)

    def update_and_fetch(self, keys, values):
        length = keys.shape[2]
        if self.keys is None:
            self.keys = mx.zeros((*keys.shape[:2], self.window, keys.shape[-1]), keys.dtype)
            self.values = mx.zeros((*values.shape[:2], self.window, values.shape[-1]), values.dtype)
        assert self.values is not None
        # Each query needs window-1 preceding tokens, plus its block prefix.
        keep = min(self.offset, self.window - 1)
        previous = (self._ordered(self.keys), self._ordered(self.values))
        fetched = tuple(
            mx.concatenate([old[..., -keep:, :], new], axis=2) if keep else new
            for old, new in zip(previous, (keys, values), strict=True)
        )
        # MLX assignments preserve earlier graph reads (copy on write); do
        # not synchronize every visit, which would serialize pipelined decode.
        retain = min(length, self.window)
        start = (self.offset + length - retain) % self.window
        first = min(retain, self.window - start)
        for buffer, new in zip((self.keys, self.values), (keys, values), strict=True):
            tail = new[..., -retain:, :]
            buffer[..., start : start + first, :] = tail[..., :first, :]
            if first < retain:
                buffer[..., : retain - first, :] = tail[..., first:, :]
        self.offset += length
        self._fetched = fetched
        return fetched

    def with_sink(self, length):
        assert self._fetched is not None
        return tuple(
            mx.concatenate([a, mx.zeros((*a.shape[:2], 1, a.shape[-1]), a.dtype)], axis=2)
            for a in self._fetched
        )

    @property
    def state(self):
        if self.keys is None:
            return None, None
        return self._ordered(self.keys), self._ordered(self.values)

    @state.setter
    def state(self, value):
        raise NotImplementedError("use reset; ring restoration lands with persistence")

    def trim(self, n):
        raise NotImplementedError("sliding ring does not support speculative rollback")

    def is_trimmable(self):
        return False
