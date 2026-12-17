"""Fixed, pointwise residual prediction for missing recurrent KV visits."""

import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

# Gather two core visits and the postlude. A row contains K then V.
SOURCE = (11, 17, 47)
TARGET = (23, 29, 35, 41, 47)
WIDTH = 2048


def unpack(cache, visits, n):
    """Read only the current chunk, including the affine metadata."""

    def read(kv, parts):
        if kv.offset < n or (kv.group_size, kv.bits, kv.value_bits) != (32, 4, 4):
            raise ValueError("expected 4-bit Mini KV with 32-wide groups")
        slices = [mx.contiguous(x[..., kv.offset - n : kv.offset, :]) for x in parts]
        x = mx.dequantize(*slices, group_size=32, bits=4)
        return x.transpose(0, 2, 1, 3).reshape(n, -1)

    rows = []
    for i in visits:
        kv = cache[i].caches[0]
        rows.extend([read(kv, kv.keys), read(kv, kv.values)])
    return mx.concatenate(rows, axis=-1)


def duplicate(x):
    first, second, last = mx.split(x, 3, axis=-1)
    return mx.concatenate([first, second, first, second, last], axis=-1)


def rewrite(cache, values, n):
    """Replace the five estimates in place. The prior history stays immutable."""
    if values.shape != (n, WIDTH * len(TARGET)):
        raise ValueError("invalid correction geometry")
    rows = mx.split(values, 2 * len(TARGET), axis=-1)
    for i, visit in enumerate(TARGET):
        kv = cache[visit].caches[0]
        if kv.offset < n or (kv.group_size, kv.bits, kv.value_bits) != (32, 4, 4):
            raise ValueError("invalid correction destination")
        for j, parts in enumerate((kv.keys, kv.values)):
            chunk = rows[2 * i + j].reshape(1, n, 8, 128).transpose(0, 2, 1, 3)
            packed = mx.quantize(chunk, group_size=32, bits=4)
            for slab, piece in zip(parts, packed, strict=True):
                slab[..., kv.offset - n : kv.offset, :] = piece


def fit_gram(gram, cross, sx, sy, *, count, penalty):
    """Ridge fit with a free intercept and per-channel variance regularization."""
    if count <= 1 or penalty <= 0:
        raise ValueError("need multiple examples and a positive penalty")
    cov = gram - np.outer(sx, sx / count)
    rhs = cross - np.outer(sx, sy / count)
    diag = np.diag_indices_from(cov)
    cov[diag] += penalty * np.maximum(cov[diag], 1e-6)
    weight = np.linalg.solve(cov, rhs)
    return weight, (sy - sx @ weight) / count


class Correction:
    def __init__(self, weight, bias):
        if weight.shape != (WIDTH * len(SOURCE), WIDTH * len(TARGET)) or bias.shape != (
            weight.shape[1],
        ):
            raise ValueError("unexpected learned projection shape")
        self.sha256 = ""
        self.weight = mx.array(weight).astype(mx.bfloat16)
        self.bias = mx.array(bias).astype(mx.bfloat16)
        mx.eval(self.weight, self.bias)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as f:
            result = cls(f["weight"], f["bias"])
        result.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        return result

    def predict(self, x):
        return duplicate(x) + (x @ self.weight + self.bias)

    def apply(self, cache, n):
        x = unpack(cache, SOURCE, n)
        # Finish all reads before donating postlude pages to the new writes.
        values = self.predict(x)
        mx.eval(values)
        rewrite(cache, values, n)
