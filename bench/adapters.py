"""Engine adapters: one measurement loop for every engine.

Interface (SPEC.md): prefill / decode / save_kv / load_kv / reset, plus a
`generate()` convenience that composes them and returns a timing record with
`prefill_s`, `ttft_s`, and steady-state `decode_tok_s` (token 0 excluded).

NOTE: mlx-lm 0.32.2 has *no* Inkling 2 implementation (`inkling2_loop` is not
a supported model_type). The reference MLX implementation lives in mlx-vlm
(`mlx_vlm/models/inkling2/`), so `MlxAdapter` drives mlx-vlm's language model
directly through its Python API (no HTTP, no generate() wrapper) and owns the
cache + chunked-prefill loop itself. The CLI accepts `--engine mlx-lm` as an
alias for this adapter.
"""

from __future__ import annotations

import abc
import contextlib
import json
import os
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict, cast

GB = 1024**3
APPROXIMATE = ("sampled", "folded", "selective")


def _check_selective(mode, bits, group, chunk):
    if mode == "selective" and ((bits, group) != (4, 32) or chunk not in ("auto", 1024, "1024")):
        raise ValueError("selective prefill requires 4-bit groups of 32 and 1024-token chunks")


class DecodeResult(TypedDict):
    tokens: list[int]
    decode_s: float
    first_decode_s: float
    decode_tok_s: float | None
    eos_index: int | None


@dataclass
class GenResult:
    prompt_tokens: int
    tokens: list[int]
    text: str
    prefill_s: float | None
    ttft_s: float | None
    decode_s: float | None
    decode_tok_s: float | None
    prefill_tok_s: float | None
    eos_index: int | None = None  # index of first EOS in `tokens` (if any)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EngineAdapter(abc.ABC):
    name: str = "base"
    # HF tokenizer (transformers); typed loosely because its stubs are a union.
    tokenizer: Any = None

    @abc.abstractmethod
    def load(self) -> dict[str, Any]: ...

    @abc.abstractmethod
    def encode_chat(self, user: str, system: str | None = None) -> list[int]: ...

    def prefill(self, tokens: Sequence[int]) -> dict[str, Any]:
        raise NotImplementedError

    def decode(self, n: int, stop_at_eos: bool = True) -> DecodeResult:
        raise NotImplementedError

    def save_kv(self, path: str | Path) -> dict[str, Any]:
        raise NotImplementedError("save_kv lands in Phase 3")

    def load_kv(self, path: str | Path) -> dict[str, Any]:
        raise NotImplementedError("load_kv lands in Phase 3")

    def reset(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def generate(
        self,
        tokens: Sequence[int],
        max_tokens: int,
        stop_at_eos: bool = True,
        user_text: str | None = None,
    ) -> GenResult: ...

    def close(self) -> None:
        return None


# =========================================================================== MLX
class MlxAdapter(EngineAdapter):
    """Direct mlx-vlm Inkling 2 language model with our own prefill/decode loop."""

    name = "mlx"

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        kv_bits: int | None = None,
        kv_group_size: int = 64,
        kv_fit: bool = False,
        terminal_kv: bool = False,
        prefill_chunk: int | str = "auto",
        attention: str = "reference",
        mask_budget_gb: float = 6.0,
        reasoning_effort: str = "none",
        wired_limit: str = "recommended",
    ):
        self.model_id = model
        self.wired_limit = wired_limit
        self._prev_wired = None
        self.revision = revision
        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size
        if kv_fit and (self.name != "inkling-kv" or (kv_bits, kv_group_size) != (4, 32)):
            raise ValueError("kv_fit requires inkling-kv with 4-bit groups of 32")
        if terminal_kv and (
            attention != "sampled"
            or kv_bits != 4
            or kv_group_size != 32
            or prefill_chunk not in ("auto", 1024, "1024")
            or kv_fit
        ):
            raise ValueError("terminal KV requires sampled plain 4-bit group 32, chunk 1024")
        self.terminal_kv = terminal_kv
        self.kv_fit = kv_fit
        if prefill_chunk != "auto" and int(prefill_chunk) < 1:
            raise ValueError("prefill chunk must be positive")
        self.prefill_chunk = prefill_chunk
        if attention not in ("fused", "reference", *APPROXIMATE) or (
            attention != "reference" and self.name != "inkling-kv"
        ):
            raise ValueError("fused attention requires inkling-kv")
        _check_selective(attention, kv_bits, kv_group_size, prefill_chunk)
        self.attention = attention
        self.mask_budget_gb = mask_budget_gb
        self.reasoning_effort = reasoning_effort
        self.model: Any = None
        self.lm: Any = None
        self.tokenizer: Any = None
        self.cache: Any = None
        self._last: Any = None  # last sampled token (mx.array)
        self._first_token: int | None = None

    _shared: Any = None

    # ------------------------------------------------------------- loading
    def load(self) -> dict[str, Any]:
        import mlx.core as mx
        from huggingface_hub import snapshot_download

        if self._shared is not None:
            raise ValueError("cannot reload the model inside shared_prefix")

        path = Path(self.model_id)
        if not path.exists():
            path = Path(snapshot_download(self.model_id, revision=self.revision))
        self.model_path = path
        # Wire Metal buffers (what mlx_lm.generate does). Without this macOS
        # is free to compress/swap GPU buffers under pressure, which silently
        # halves prefill throughput (observed in Phase 1, see STATUS.md).
        wired_bytes = None
        if self.wired_limit != "none" and mx.metal.is_available():
            if self.wired_limit == "recommended":
                wired_bytes = int(mx.device_info()["max_recommended_working_set_size"])
            else:
                wired_bytes = int(float(self.wired_limit) * GB)
            self._prev_wired = mx.set_wired_limit(wired_bytes)
        try:
            return self._load_model(path, wired_bytes)
        except BaseException:
            self.close()
            raise

    def _load_model(self, path: Path, wired_bytes: int | None) -> dict[str, Any]:
        import mlx.core as mx
        from mlx_vlm.utils import load_model
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        self.model = load_model(path, lazy=False)
        self.lm = self.model.language_model
        mx.eval(self.lm.parameters())
        load_s = time.perf_counter() - t0
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        cfg = json.loads((path / "config.json").read_text())
        gen_cfg = {}
        if (path / "generation_config.json").exists():
            gen_cfg = json.loads((path / "generation_config.json").read_text())
        eos = gen_cfg.get("eos_token_id", cfg.get("eos_token_id"))
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        tc = self.lm.config
        if isinstance(self, InklingKVAdapter) and self.attention != "reference":
            self.set_attention(self.attention)
        self.n_heads = tc.num_attention_heads
        self.layer_indices = list(tc.layer_indices)
        self.visit_is_sliding = [tc.layer_is_sliding(i) for i in self.layer_indices]
        return {
            "mlx_wired_limit_gb": round(wired_bytes / GB, 2) if wired_bytes else None,
            "load_s": round(load_s, 2),
            "quantization": cfg.get("quantization"),
            "num_visits": len(self.layer_indices),
            "global_visits": [v for v, s in enumerate(self.visit_is_sliding) if not s],
            "eos_ids": sorted(self.eos_ids),
        }

    def encode_chat(self, user: str, system: str | None = None) -> list[int]:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}
        ]
        text = self.tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=self.reasoning_effort,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    # ------------------------------------------------------------- cache
    def _make_cache(self):
        cache = self.lm.make_cache()
        if self.kv_bits:
            from mlx_vlm.models.cache import CacheList, QuantizedKVCache

            # Experimental: quantize only the 8 global visits (the ones that
            # grow with context). Sliding visits refuse quantization upstream.
            for v, sliding in enumerate(self.visit_is_sliding):
                if not sliding:
                    conv_state = cache[v].caches[1]
                    cache[v] = CacheList(
                        QuantizedKVCache(group_size=self.kv_group_size, bits=self.kv_bits),
                        conv_state,
                    )
        return cache

    def reset(self) -> None:
        import mlx.core as mx

        if self._shared is not None:
            self._shared.saved = None
        self.cache = None
        self._last = self._first_token = None
        mx.clear_cache()

    def kv_nbytes(self) -> dict[str, float]:
        g = s = 0
        for v, c in enumerate(self.cache or []):
            kv = c.caches[0]
            n = 0
            for name in ("keys", "values"):
                a = getattr(kv, name, None)
                if a is None:
                    continue
                if isinstance(a, (tuple, list)):
                    n += sum(x.nbytes for x in a)
                else:
                    n += a.nbytes
            if self.visit_is_sliding[v]:
                s += n
            else:
                g += n
        return {"kv_global_alloc_gb": round(g / GB, 3), "kv_sliding_alloc_gb": round(s / GB, 3)}

    def _chunk_for(self, offset: int, remaining: int) -> int:
        if self.prefill_chunk != "auto":
            return min(int(self.prefill_chunk), remaining)
        if isinstance(self, InklingKVAdapter) and self.attention != "reference":
            return min(1024, remaining)
        # Inkling's global layers materialise a dense bf16 additive mask of
        # shape [1, H, chunk, S]. Keep it under mask_budget_gb.
        budget = self.mask_budget_gb * GB
        c = 2048
        while c > 128 and self.n_heads * c * (offset + c + 1) * 2 > budget:
            c //= 2
        return min(c, remaining)

    # ------------------------------------------------------------- prefill
    def _step_logits(self, ids):
        out = self.lm(inputs=ids, cache=self.cache)
        return out.logits

    def prefill(self, tokens: Sequence[int], progress: bool = False) -> dict[str, Any]:
        import mlx.core as mx

        self._last = self._first_token = None
        self.cache = self._make_cache()
        shared = self._shared
        reused = shared.offset if shared is not None and shared.saved is not None else 0
        toks = mx.array(list(tokens[reused:]), dtype=mx.int32)[None]
        n = len(tokens)
        offset = reused
        chunks = []
        mx.synchronize()
        t0 = time.perf_counter()
        if reused:
            shared.restore(self.cache)
            remaining = n - offset
            if self.attention == "folded" and remaining - self._chunk_for(offset, remaining) < 1024:
                from inkling_kv.fold import expand

                expand(self.cache)
        planner = None
        reduced = 0
        terminal_writes = 0
        if self.attention == "selective" and not reused:
            from inkling_kv.fold import Novelty, one_pass

            planner = Novelty()
        logits = None
        while offset < n:
            c = self._chunk_for(offset, n - offset)
            ids = toks[:, offset - reused : offset - reused + c]
            active = self.cache
            if (
                self.terminal_kv
                and self.attention == "sampled"
                and shared is None
                and offset
                and c == 1024
                and n - offset - c >= 1024
            ):
                from inkling_kv.terminal import terminal_write

                with terminal_write(self.lm.model):
                    self.lm(inputs=ids, cache=self.cache, skip_logits=True)
                terminal_writes += 1
            elif (
                planner is not None
                and n - offset - c >= 1024
                and planner.repetitive(tokens[offset : offset + c])
            ):
                with one_pass(self.lm.model, self.cache) as short:
                    self.lm(inputs=ids, cache=short, skip_logits=True)
                # Evaluate all visits, including writes to the skipped passes.
                reduced += 1
            elif self.attention == "folded" and n - offset - c >= 1024:
                from inkling_kv.fold import expand, two_pass

                with two_pass(self.lm.model, self.cache) as active:
                    self.lm(inputs=ids, cache=active, skip_logits=True)
                # Switch once, before the first chunk touching the last
                # 1024 tokens. All decode calls retain the full visit list.
                remaining = n - offset - c
                if remaining - self._chunk_for(offset + c, remaining) < 1024:
                    expand(self.cache)
            else:
                logits = self._step_logits(ids)
            if offset + c < n:
                mx.eval([cl.state for cl in active])
                if shared is not None and offset + c == shared.offset:
                    shared.capture(active)
                if self.attention == "reference":
                    mx.clear_cache()
            offset += c
            chunks.append(c)
            if progress and offset < n and len(chunks) % 8 == 0:
                el = time.perf_counter() - t0
                print(
                    f"    prefill {offset}/{n} tok  {el:.1f}s  {(offset - reused) / el:.0f} tok/s "
                    f"peak {mx.get_peak_memory() / GB:.2f} GiB  "
                    f"ETA {el * (n - offset) / (offset - reused):.0f}s at average rate",
                    flush=True,
                )
        if logits is None:
            raise ValueError("prefill() needs at least one prompt token")
        y = mx.argmax(logits[:, -1, :], axis=-1)
        # Ring writes can be independent of the logits graph. Materialize them
        # before stopping prefill so save/decode never pays for pending writes.
        mx.eval(y, [cl.state for cl in self.cache])
        first = int(cast("int", y.item()))
        t1 = time.perf_counter()
        # Release the prefill transients held in MLX's buffer cache. Without
        # this, ~12-18 GB of freed prefill buffers sit in the cache at 32K and,
        # with the wired limit set, decode collapses from ~24 to ~3.5 tok/s
        # (allocator pressure near the wired limit). Measured in Phase 1.
        cache_before_clear = mx.get_cache_memory()
        mx.clear_cache()
        clear_s = time.perf_counter() - t1
        self._last = y
        self._first_token = first
        return {
            "clear_cache_s": clear_s,
            "mlx_cache_gb_before_clear": round(cache_before_clear / GB, 3),
            "prefill_s": t1 - t0,  # includes first-token logits + argmax (== TTFT here)
            "first_token": first,
            "chunk_sizes": sorted(set(chunks)),
            "n_chunks": len(chunks),
            **({"terminal_writes": terminal_writes} if self.terminal_kv else {}),
            **(
                {"reduced_chunks": reduced, "reduced_tokens": reduced * 1024}
                if self.attention == "selective"
                else {}
            ),
            "reused_tokens": reused,
        }

    # ------------------------------------------------------------- decode
    def _checkpoint(self) -> Callable[[], None] | None:
        """Only adapters with reversible single-token updates can look past EOS."""
        return None

    def decode(self, n: int, stop_at_eos: bool = True) -> DecodeResult:
        """Greedy decode n-1 more tokens after the prefill token (pipelined)."""
        import mlx.core as mx

        def step(y):
            logits = self._step_logits(y.reshape(1, 1))
            return mx.argmax(logits[:, -1, :], axis=-1)

        if n < 1 or self._last is None or self._first_token is None:
            raise ValueError("decode requires a pending token and a positive token count")
        tokens = [self._first_token]
        eos_index = 0 if self._first_token in self.eos_ids else None
        times = [time.perf_counter()]
        cur = self._last
        nxt = None
        for i in range(1, n):
            if stop_at_eos and eos_index is not None:
                break
            cur = step(cur) if nxt is None else nxt
            nxt = None
            tok = None
            # Observe the first new token before any lookahead for TTFT.
            if 1 < i < n - 1 and not stop_at_eos:
                nxt = step(cur)
                mx.async_eval(nxt)
            elif 1 < i < n - 1 and (rollback := self._checkpoint()) is not None:
                # Overlap CPU graph construction with the current GPU step.
                # Submit only after observing cur, when old buffers can be donated.
                if i == 2:
                    mx.async_eval(cur)
                try:
                    nxt = step(cur)
                    tok = int(cast("int", cur.item()))
                except BaseException:
                    rollback()
                    raise
                if tok in self.eos_ids:
                    rollback()
                    nxt = None
                del rollback
                if nxt is not None:
                    mx.async_eval(nxt)
            if tok is None:
                tok = int(cast("int", cur.item()))
            times.append(time.perf_counter())
            tokens.append(tok)
            if tok in self.eos_ids and eos_index is None:
                eos_index = i
        self._last = cur
        self._first_token = tokens[-1]
        dec_s = times[-1] - times[0]
        k = len(tokens) - 1
        return {
            "tokens": tokens,
            "decode_s": dec_s,
            "first_decode_s": times[1] - times[0] if len(times) > 1 else 0.0,
            "decode_tok_s": (k / dec_s) if k >= 1 and dec_s > 0 else None,
            "eos_index": eos_index,
        }

    def generate(
        self,
        tokens: Sequence[int],
        max_tokens: int,
        stop_at_eos: bool = True,
        user_text: str | None = None,
        progress: bool = False,
    ) -> GenResult:
        p = self.prefill(tokens, progress=progress)
        d = self.decode(max_tokens, stop_at_eos=stop_at_eos)
        toks = d["tokens"]
        cut = toks[: d["eos_index"]] if d["eos_index"] is not None else toks
        text = str(self.tokenizer.decode(cut, skip_special_tokens=False))
        kv = self.kv_nbytes()
        n = len(tokens)
        return GenResult(
            prompt_tokens=n,
            tokens=toks,
            text=text,
            prefill_s=round(p["prefill_s"], 4),
            ttft_s=round(p["prefill_s"], 4),
            decode_s=round(d["decode_s"], 4),
            decode_tok_s=round(d["decode_tok_s"], 2) if d["decode_tok_s"] else None,
            prefill_tok_s=round((n - p["reused_tokens"]) / p["prefill_s"], 1),
            eos_index=d["eos_index"],
            extra={
                "chunk_sizes": p["chunk_sizes"],
                "n_chunks": p["n_chunks"],
                "reused_tokens": p["reused_tokens"],
                "mlx_cache_gb_before_clear": p["mlx_cache_gb_before_clear"],
                **kv,
            },
        )

    def close(self) -> None:
        import mlx.core as mx

        if self._prev_wired is not None:
            mx.set_wired_limit(self._prev_wired)
            self._prev_wired = None


class InklingKVAdapter(MlxAdapter):
    """Fixed global capacity, optional fused global attention and sliding rings.

    generate() reserves prompt plus requested decode capacity. Direct prefill()
    leaves at least 1,024 decode slots; exceeding capacity raises explicitly.
    Use --mask-budget-gb 1.5 for 128K with reference attention on the 48 GB Mac.
    """

    name = "inkling-kv"

    @contextlib.contextmanager
    def shared_prefix(self, tokens: Sequence[int], *, reserve: int = 4096):
        """Share complete body chunks across serial calls with full tokenized prompts.

        Reserve covers the unshared suffix plus decode space (at least 1024).
        The first call builds the checkpoint. reset() drops it. Exit leaves
        only the latest sequence available for decode or snapshot.
        """
        from inkling_kv.prefix import Prefix

        if self._shared is not None or self.attention in ("reference", "selective"):
            raise ValueError("shared_prefix requires a single fixed-chunk session")
        chunk = 1024 if self.prefill_chunk == "auto" else int(self.prefill_chunk)
        previous = getattr(self, "_capacity", 0)
        self._shared = Prefix(
            tokens, chunk, reserve, self.attention, (self.kv_bits, self.kv_group_size, self.kv_fit)
        )
        try:
            yield self
        finally:
            self._shared = None
            self._capacity = previous

    @contextlib.contextmanager
    def document(
        self, tokens: Sequence[int], *, snapshot=None, reserve=4096, progress=False, verify=True
    ):
        """Build or verify a document-only checkpoint and answer independent questions.

        Pass full document-plus-question token sequences to generate(). Unlike
        shared_prefix(), this defines a separate prefill boundary. Snapshot
        files contain the document only. No previous question is restored.
        """
        from bench.io_utils import sha256_tokens
        from inkling_kv.prefix import Prefix

        if self._shared is not None or self.attention not in ("sampled", "fused", "selective"):
            raise ValueError(
                "document requires fused, sampled or selective attention and no active session"
            )
        if not tokens or type(reserve) is not int or reserve <= 1024:
            raise ValueError("need document tokens and reserve > 1024")
        if len(tokens) >= self.lm.config.max_position_embeddings:
            raise ValueError("document leaves no context for a question")
        path = Path(snapshot) if snapshot is not None else None
        previous = getattr(self, "_capacity", 0)
        self.reset()
        try:
            started = time.perf_counter()
            stats: dict[str, Any] = {}
            if path is not None and path.exists():
                stats["load"] = self.load_kv(
                    path, prompt_sha256=sha256_tokens(tokens), verify=verify
                )
                capacity = min(
                    entry.caches[0].capacity
                    for entry in self.cache
                    if hasattr(entry.caches[0], "capacity")
                )
            else:
                capacity = self._capacity = len(tokens) + reserve
                stats["prefill"] = self.prefill(tokens, progress=progress)
                if path is not None:
                    stats["save"] = self.save_kv(path)
            chunk = 1024 if self.prefill_chunk == "auto" else int(self.prefill_chunk)
            shared = Prefix(
                tokens,
                chunk,
                capacity - len(tokens),
                self.attention,
                (self.kv_bits, self.kv_group_size, self.kv_fit),
                document=True,
            )
            shared.capture(self.cache)
            self._shared = shared
            stats["ready_s"] = time.perf_counter() - started
            yield stats
        finally:
            self._shared = None
            self._capacity = previous
            self.reset()

    def set_attention(self, mode):
        from inkling_kv.experts import PrefillMoE
        from inkling_kv.fused_attention import FusedAttention, supports_mpp
        from inkling_kv.residual import PrefillController, PrefillConvolution

        if self._shared is not None:
            raise ValueError("cannot switch attention inside shared_prefix")
        _check_selective(mode, self.kv_bits, self.kv_group_size, self.prefill_chunk)
        if mode not in ("reference", "fused", *APPROXIMATE):
            raise ValueError("unknown attention mode")
        if mode in APPROXIMATE and not supports_mpp():
            raise ValueError("sampled attention requires M5 cooperative tensors")
        if (
            self.cache is not None
            and mode != self.attention
            and (mode in APPROXIMATE or self.attention in APPROXIMATE)
        ):
            raise ValueError("reset the cache before switching sampled attention")

        def select(module, wrapper):
            original = module.original if isinstance(module, wrapper) else module
            return wrapper(original) if mode != "reference" else original

        for layer in self.lm.model.layers:
            if supports_mpp():
                layer.mlp = select(layer.mlp, PrefillMoE)
                layer.attn_sconv = select(layer.attn_sconv, PrefillConvolution)
                layer.mlp_sconv = select(layer.mlp_sconv, PrefillConvolution)
                if hasattr(layer, "controllers"):
                    for name, controller in layer.controllers.items():
                        layer.controllers[name] = select(controller, PrefillController)
            elif layer.is_sliding:
                continue
            layer.self_attn = select(layer.self_attn, FusedAttention)
        self.attention = mode

    def generate(self, tokens, max_tokens, stop_at_eos=True, user_text=None, progress=False):
        if (
            self._shared is not None
            and self._shared.document
            and len(tokens) + max_tokens > self.lm.config.max_position_embeddings
        ):
            raise ValueError("question and answer exceed model context")
        capacity = len(tokens) + max_tokens + 1
        if self._shared is not None and capacity > self._shared.capacity:
            raise ValueError("shared prefix capacity exceeded")
        self._capacity = capacity
        return super().generate(
            tokens, max_tokens, stop_at_eos=stop_at_eos, user_text=user_text, progress=progress
        )

    def prefill(self, tokens, progress=False):
        if self._shared is not None:
            if self._shared.document and len(tokens) >= self.lm.config.max_position_embeddings:
                raise ValueError("question exceeds model context")
            self._shared.validate(
                tokens,
                self.prefill_chunk,
                self.attention,
                (self.kv_bits, self.kv_group_size, self.kv_fit),
            )
            self._capacity = self._shared.capacity
        else:
            self._capacity = max(getattr(self, "_capacity", 0), len(tokens) + 1024)
        from bench.io_utils import sha256_tokens

        self._prompt_sha256 = sha256_tokens(tokens)
        if self.attention == "reference":
            return super().prefill(tokens, progress=progress)

        import mlx.core as mx

        # Reuse similarly sized workspaces between chunks, then clear before
        # decode. Respect a tighter allocator limit installed by the caller.
        limit = 2 * GB
        # Keep at least the final 1024 prompt queries dense, even when
        # the last chunk is short. Decode always scans the full history.
        sampled = []
        if self.attention in APPROXIMATE:
            sampled = [layer.self_attn for layer in self.lm.model.layers if not layer.is_sliding]
        previous = mx.set_cache_limit(limit)
        try:
            for attention in sampled:
                attention.sample_until = max(0, len(tokens) - 1024)
            if previous < limit:
                mx.set_cache_limit(previous)
            return super().prefill(tokens, progress=progress)
        except Exception:
            if self._shared is not None:
                self.reset()
            raise
        finally:
            for attention in sampled:
                attention.sample_until = 0
            mx.set_cache_limit(previous)

    def _checkpoint(self) -> Callable[[], None] | None:
        """Keep MLX graph references for one unscheduled step of a single sequence."""
        from inkling_kv import GlobalKVCache, SlidingRingKVCache

        def alias(x):
            return tuple(part[:] for part in x) if isinstance(x, tuple) else x[:]

        saved = []
        for cl in self.cache:
            kv, conv = cl.caches
            if not isinstance(kv, SlidingRingKVCache) and kv.offset >= kv.capacity:
                return None
            # Full slices preserve the prior graph through MLX assignments.
            # Convolution updates replace slots, so a shallow list suffices.
            saved.append(
                (
                    kv,
                    kv.offset,
                    alias(kv.keys),
                    alias(kv.values),
                    getattr(kv, "_fetched", None),
                    conv,
                    conv.cache.copy(),
                )
            )

        def rollback() -> None:
            for kv, offset, keys, values, fetched, conv, slots in saved:
                kv.offset, kv.keys, kv.values = offset, keys, values
                if isinstance(kv, SlidingRingKVCache):
                    kv._fetched = fetched
                elif isinstance(kv, GlobalKVCache):
                    kv._end = kv._written = offset
                conv.cache = slots

        return rollback

    def _snapshot_identity(self, prompt_sha256=None):
        identity = {
            "model_repo": self.model_id,
            "model_revision": self.revision,
            "quantization": json.loads((self.model_path / "config.json").read_text()).get(
                "quantization"
            ),
            "kv_bits": self.kv_bits,
            "kv_group_size": self.kv_group_size,
            "prompt_sha256": self._prompt_sha256 if prompt_sha256 is None else prompt_sha256,
        }

        if self.kv_fit:
            identity["kv_fit"] = "affine-ls3-v1"
        if self.attention in APPROXIMATE:
            chunk = 1024 if self.prefill_chunk == "auto" else int(self.prefill_chunk)
            policy = {
                "folded": "coverage-fold2-v1",
                "sampled": "coverage-v1",
                "selective": "selective-v1",
            }[self.attention]
            identity["sampled_policy"] = f"{policy}-chunk-{chunk}"
        return identity

    def save_kv(self, path):
        from inkling_kv.ssd_cache import save

        return save(path, self.cache, self._last, self._snapshot_identity())

    def load_kv(self, path, *, prompt_sha256=None, verify=True, config=None):
        from inkling_kv.ssd_cache import SnapshotMismatchError, load

        if self._shared is not None:
            raise ValueError("cannot load a snapshot inside shared_prefix")
        if prompt_sha256 is None:
            prompt_sha256 = getattr(self, "_prompt_sha256", None)
        if not prompt_sha256:
            raise SnapshotMismatchError("fresh-session load requires expected prompt_sha256")
        cache, last, stats = load(
            path, self._snapshot_identity(prompt_sha256), verify=verify, config=config
        )
        first = int(cast("int", last.item()))
        if self.lm is not None:
            self._validate_restored(cache)
            if not 0 <= first < self.lm.config.vocab_size:
                raise SnapshotMismatchError("pending token outside model vocabulary")
        self._prompt_sha256 = prompt_sha256
        self.cache, self._last, self._first_token = cache, last, first
        return stats

    def _validate_restored(self, cache) -> None:
        import mlx.core as mx

        from inkling_kv import SlidingRingKVCache
        from inkling_kv.ssd_cache import SnapshotMismatchError

        cfg = self.lm.config
        for i, (cl, sliding) in enumerate(zip(cache, self.visit_is_sliding, strict=True)):
            kv, conv = cl.caches
            heads = cfg.swa_num_key_value_heads if sliding else cfg.num_key_value_heads
            dim = cfg.swa_head_dim if sliding else cfg.head_dim
            packed = isinstance(kv.keys, tuple)
            keys = kv.keys[0] if packed else kv.keys
            if (
                isinstance(kv, SlidingRingKVCache) != sliding
                or (sliding and kv.window != cfg.sliding_window_size)
                or keys.shape[1] != heads
                or keys.shape[-1] * (32 // kv.bits if packed else 1) != dim
                or (kv.keys[1] if packed else keys).dtype != mx.bfloat16
            ):
                raise SnapshotMismatchError(f"KV shape or dtype mismatch at visit {i}")
            for j, state in enumerate(conv.cache):
                width = heads * dim if j < 2 else cfg.hidden_size
                if (
                    state is None
                    or state.shape != (1, cfg.sconv_kernel_size - 1, width)
                    or state.dtype != mx.float32
                ):
                    raise SnapshotMismatchError(f"conv state mismatch at visit {i}, slot {j}")

    def _make_cache(self):
        from mlx_vlm.models.cache import ArraysCache, CacheList

        from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache

        if len(self.visit_is_sliding) != 48 or sum(self.visit_is_sliding) != 40:
            raise ValueError("Inkling 2 Mini requires 40 sliding and 8 global visits")
        if self.kv_bits not in (None, 4, 8):
            raise ValueError("inkling-kv supports bf16, 4-bit or 8-bit global KV")
        return [
            CacheList(
                SlidingRingKVCache(self.lm.config.sliding_window_size)
                if sliding
                else (
                    GlobalQuantizedKVCache(
                        self._capacity, self.kv_group_size, bits=self.kv_bits, refine=self.kv_fit
                    )
                    if self.kv_bits
                    else GlobalKVCache(self._capacity)
                ),
                ArraysCache(4),
            )
            for sliding in self.visit_is_sliding
        ]


# =========================================================================== oMLX
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class OmlxAdapter(EngineAdapter):
    """Baseline: oMLX's OpenAI-compatible server, started and torn down per session.

    The server runs in its own process group and is killed (TERM, then KILL)
    in close(), so it never lingers on the GPU. Its prefix/SSD caches are
    disabled (--no-cache) so repeated prompts cannot fake TTFT.
    """

    name = "omlx"

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        omlx_bin: str | None = None,
        model_dir: str = "~/.omlx-bench/models",
        model_name: str = "inkling-2-mini",
        reasoning_effort: str = "none",
        startup_timeout: float = 600.0,
        log_path: str | None = None,
    ):
        self.model_id = model
        self.revision = revision
        self.omlx_bin = os.path.expanduser(omlx_bin or os.environ.get("OMLX_BIN", "omlx"))
        self.model_dir = Path(os.path.expanduser(model_dir))
        self.model_name = model_name
        self.reasoning_effort = reasoning_effort
        self.startup_timeout = startup_timeout
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.tokenizer: Any = None

    def load(self) -> dict[str, Any]:
        import httpx
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        # `omlx serve` persists CLI flags (e.g. --no-cache) into
        # ~/.omlx/settings.json; snapshot it so close() can restore the
        # user's own settings.
        self._settings_path = Path(os.path.expanduser("~/.omlx/settings.json"))
        self._settings_backup = (
            self._settings_path.read_bytes() if self._settings_path.exists() else None
        )
        src = Path(self.model_id)
        if not src.exists():
            src = Path(snapshot_download(self.model_id, revision=self.revision))
        self.model_dir.mkdir(parents=True, exist_ok=True)
        link = self.model_dir / self.model_name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(src.resolve())
        elif link.resolve() != src.resolve():
            raise ValueError(f"oMLX model path {link} does not point to requested snapshot {src}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(src))
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        t0 = time.perf_counter()
        with open(self.log_path or os.devnull, "w") as log:
            self.proc = subprocess.Popen(
                [
                    self.omlx_bin,
                    "serve",
                    "--model-dir",
                    str(self.model_dir),
                    "--port",
                    str(self.port),
                    "--no-cache",
                    "--max-concurrent-requests",
                    "1",
                    "--log-level",
                    "info",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.client = httpx.Client(timeout=httpx.Timeout(3600.0, connect=5.0))
        deadline = time.monotonic() + self.startup_timeout
        models = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"omlx exited early (code {self.proc.returncode}); see {self.log_path}"
                )
            with contextlib.suppress(httpx.TransportError):
                r = self.client.get(f"{self.base}/v1/models")
                if r.status_code == 200:
                    models = [m["id"] for m in r.json().get("data", [])]
                    break
            time.sleep(1.0)
        if models is None:
            self.close()
            raise RuntimeError("omlx server did not come up")
        if self.model_name not in models:
            self.close()
            raise RuntimeError(f"omlx did not discover {self.model_name}: {models}")
        # Warm-load the model so load time is not billed to the first TTFT.
        w0 = time.perf_counter()
        self._chat("Say OK.", max_tokens=2)
        return {
            "server_pid": self.proc.pid,
            "startup_s": round(w0 - t0, 2),
            "warm_load_s": round(time.perf_counter() - w0, 2),
            "models": models,
        }

    def encode_chat(self, user: str, system: str | None = None) -> list[int]:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}
        ]
        text = self.tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=self.reasoning_effort,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _chat(self, user: str, max_tokens: int, ignore_eos: bool = False):
        body = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": self.reasoning_effort,
            "chat_template_kwargs": {"reasoning_effort": self.reasoning_effort},
        }
        if ignore_eos:
            body["ignore_eos"] = True
        t0 = time.perf_counter()
        times: list[float] = []
        text = []
        usage = None
        with self.client.stream("POST", f"{self.base}/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    piece = (
                        (delta.get("content") or "")
                        + (delta.get("reasoning_content") or "")
                        + (delta.get("reasoning") or "")
                    )
                    if piece:
                        times.append(time.perf_counter())
                        text.append(piece)
        return t0, times, "".join(text), usage

    def generate(
        self,
        tokens: Sequence[int],
        max_tokens: int,
        stop_at_eos: bool = True,
        user_text: str | None = None,
    ) -> GenResult:
        if user_text is None:
            raise ValueError(
                "OmlxAdapter needs user_text (it applies the chat template server-side)"
            )
        t0, times, text, usage = self._chat(user_text, max_tokens, ignore_eos=not stop_at_eos)
        usage = usage or {}
        ctoks = usage.get("completion_tokens") or len(times)
        ptoks = usage.get("prompt_tokens") or len(tokens)
        ttft = (times[0] - t0) if times else None
        dec_s = (times[-1] - times[0]) if len(times) > 1 else None
        dts = ((ctoks - 1) / dec_s) if dec_s and ctoks > 1 else None
        return GenResult(
            prompt_tokens=ptoks,
            tokens=[],
            text=text,
            prefill_s=None,
            ttft_s=round(ttft, 4) if ttft else None,
            decode_s=round(dec_s, 4) if dec_s else None,
            decode_tok_s=round(dts, 2) if dts else None,
            prefill_tok_s=round(ptoks / ttft, 1) if ttft else None,
            extra={
                "usage": usage,
                "stream_chunks": len(times),
                "server_pid": self.proc.pid if self.proc else None,
            },
        )

    def reset(self) -> None:
        pass

    def close(self) -> None:
        try:
            self._stop_server()
        finally:
            self._restore_settings()

    def _stop_server(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=10)

    def _restore_settings(self) -> None:
        started = self.proc is not None
        self.proc = None
        client = getattr(self, "client", None)
        try:
            if client is not None:
                client.close()
                del self.client
        finally:
            if started:
                if self._settings_backup is None:
                    self._settings_path.unlink(missing_ok=True)
                else:
                    self._settings_path.write_bytes(self._settings_backup)


def make_adapter(engine: str, model: str, **kw) -> EngineAdapter:
    if engine in ("mlx", "mlx-lm", "mlx-vlm", "inkling-kv"):
        allowed = {
            "revision",
            "kv_bits",
            "kv_group_size",
            "prefill_chunk",
            "mask_budget_gb",
            "reasoning_effort",
            "wired_limit",
        }
        if engine == "inkling-kv":
            allowed.update(("attention", "kv_fit"))
        adapter = InklingKVAdapter if engine == "inkling-kv" else MlxAdapter
        return adapter(model, **{k: v for k, v in kw.items() if k in allowed})
    if engine == "omlx":
        allowed = {"revision", "reasoning_effort", "log_path"}
        return OmlxAdapter(model, **{k: v for k, v in kw.items() if k in allowed})
    raise ValueError(f"unknown engine {engine}")
