"""Elide the final read and FFN only where their outputs cannot reach the checkpoint."""

from contextlib import contextmanager

from .fold import _VISITS
from .fused_attention import FusedAttention


class TerminalWrite:
    """A non-final chunk has no logits consumers after the last global KV write.

    Visit 47's K/V convolution slots are inputs to later writes and must be
    updated. Its output convolutions feed only its own output, with two
    consecutive histories of three rows. The full tail replaces both before
    any observable output, checkpoint or continuation. No upstream layer
    reads the last layer of the preceding chunk.
    """

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, x, blocks, cache, messages, speculative_verify=False):
        layer = self.layer
        kv, conv = cache.caches
        if (
            speculative_verify
            or messages is not None
            or conv.is_speculating
            or conv.left_padding is not None
            or conv.lengths is not None
        ):
            raise ValueError("terminal writes require unpadded, non-speculative prefill")
        mixed = layer.attention_input(blocks, x)
        qi = layer.q_input_layernorm(mixed[..., 0, :]).astype(x.dtype)
        ki = layer.k_input_layernorm(mixed[..., 1, :]).astype(x.dtype)
        vi = layer.v_input_layernorm(mixed[..., 2, :]).astype(x.dtype)
        a = layer.self_attn.original
        k = a.k_sconv(a._project(a.k_proj, ki), ki, conv, None)
        v = a.v_sconv(a._project(a.v_proj, vi), vi, conv, None)
        _, k, v, _ = a._prepare_heads(qi, k, v)
        kv.update_and_fetch(k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3))
        conv.advance(x.shape[1])
        # The caller skips logits and evaluates only the cache.
        return x


@contextmanager
def terminal_write(model):
    layer = model.layers[-1]
    if (
        tuple(model.layer_indices) != _VISITS
        or len(model.layers) != 24
        or layer.is_sliding
        or not isinstance(layer.self_attn, FusedAttention)
        or layer.self_attn.original.config.sconv_kernel_size != 4
    ):
        raise ValueError("terminal write needs the pinned Mini global last layer")
    try:
        model.layers[-1] = TerminalWrite(layer)
        yield
    finally:
        model.layers[-1] = layer
