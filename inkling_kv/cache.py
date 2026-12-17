"""Fixed-capacity global KV and bounded chronological sliding rings.

Only single-sequence inference is supported. Capacity exhaustion is explicit;
no history-sized reallocations occur. Sliding attention receives a temporary
chronological view including the entire current prefill block, while persistent
storage retains exactly the last window. Short-convolution state stays upstream.
"""

import mlx.core as mx
from mlx_vlm.models.cache import AttentionSinkKVCache, QuantizedKVCache


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_update(cache, keys: mx.array, values: mx.array, group: int | None = None) -> None:
    if (
        keys.ndim != 4
        or keys.shape != values.shape
        or keys.shape[0] != 1
        or min(keys.shape) <= 0
        or keys.dtype != values.dtype
    ):
        raise ValueError("expected matching nonempty [1, heads, tokens, dim] K/V arrays")
    if group and (
        keys.shape[-1] % group or keys.dtype not in (mx.float16, mx.bfloat16, mx.float32)
    ):
        raise ValueError(f"packed KV requires floating inputs and head dim divisible by {group}")
    if cache.keys is not None:
        stored = cache.keys[1] if group else cache.keys
        if (
            stored.shape[1] != keys.shape[1]
            or stored.shape[-1] * (group or 1) != keys.shape[-1]
            or stored.dtype != keys.dtype
        ):
            raise ValueError("KV head count, dimension or dtype changed during update")


class GlobalKVCache(AttentionSinkKVCache):
    def __init__(self, capacity: int):
        super().__init__()
        _positive(capacity, "capacity")
        self.capacity = capacity

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        _validate_update(self, keys, values)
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

    def trim(self, n: int) -> int:
        removed = super().trim(n)
        if removed:
            # Every discarded row may become a sink on a later append.
            for array in (self.keys, self.values):
                assert array is not None
                array[..., self.offset : self._written, :] = 0
            self._written = self.offset
        return removed


class GlobalQuantizedKVCache(QuantizedKVCache):
    def __init__(
        self,
        capacity: int,
        group_size: int = 64,
        *,
        bits: int = 8,
        value_bits: int | None = None,
        refine=False,
    ):
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("global KV storage requires 4 or 8 bits")
        if group_size not in (32, 64, 128) or type(group_size) is not int:
            raise ValueError("affine KV group size must be 32, 64 or 128")
        self.value_bits = bits if value_bits is None else value_bits
        if type(self.value_bits) is not int or self.value_bits not in (4, 8):
            raise ValueError("global values require 4 or 8 bits")
        if refine and (bits, self.value_bits, group_size) != (4, 4, 32):
            raise ValueError("affine refinement requires 4-bit groups of 32")
        self.refine = refine
        super().__init__(group_size=group_size, bits=bits)
        _positive(capacity, "capacity")
        self.capacity = capacity

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        _validate_update(self, keys, values, self.group_size)
        if self.refine and keys.dtype != mx.bfloat16:
            raise ValueError("affine refinement requires BF16 inputs")
        if self.offset + keys.shape[2] > self.capacity:
            raise ValueError("quantized global KV capacity exceeded")
        if self.keys is None:

            def allocate(x, width):
                shapes = (x.shape[-1] * width // 32, x.shape[-1] // self.group_size)
                prefix = (*x.shape[:2], self.capacity)
                return (
                    mx.zeros((*prefix, shapes[0]), mx.uint32),
                    mx.zeros((*prefix, shapes[1]), x.dtype),
                    mx.zeros((*prefix, shapes[1]), x.dtype),
                )

            self.keys, self.values = allocate(keys, self.bits), allocate(values, self.value_bits)
        if not self.refine and self.bits == self.value_bits:
            return super().update_and_fetch(keys, values)

        from .fit import fit

        stop = self.offset + keys.shape[2]
        for parts, data, width in (
            (self.keys, keys, self.bits),
            (self.values, values, self.value_bits),
        ):
            assert parts is not None
            packed = (
                fit(data)
                if self.refine
                else mx.quantize(data, group_size=self.group_size, bits=width)
            )
            for slab, new in zip(parts, packed, strict=True):
                slab[..., self.offset : stop, :] = new
        self.offset = stop
        return self.state


class SlidingRingKVCache(AttentionSinkKVCache):
    def __init__(self, window: int = 1024):
        _positive(window, "window")
        super().__init__(window)
        self.window = window
        self._fetched = None

    def _ordered(self, array: mx.array) -> mx.array:
        count = min(self.offset, self.window)
        start = (self.offset - count) % self.window
        if start + count <= self.window:
            return array[..., start : start + count, :]
        return mx.concatenate([array[..., start:, :], array[..., :start, :]], axis=2)

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        _validate_update(self, keys, values)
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
        assert self.values is not None
        return self._ordered(self.keys), self._ordered(self.values)

    @state.setter
    def state(self, value):
        raise NotImplementedError("restore physical ring storage with ssd_cache.load")

    def trim(self, n):
        raise NotImplementedError("sliding ring does not support speculative rollback")

    def is_trimmable(self):
        return False
