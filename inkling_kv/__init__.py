"""Split KV storage for Inkling 2 Mini. Slab-only users need no MLX import."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cache import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache

__all__ = ["GlobalKVCache", "GlobalQuantizedKVCache", "SlidingRingKVCache"]


def __getattr__(name: str):
    if name in __all__:
        from . import cache

        return getattr(cache, name)
    raise AttributeError(name)
