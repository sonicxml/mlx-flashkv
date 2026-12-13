"""Research-only adaptive loop depth. Runs under GpuLock. Never persist these states."""

import argparse
import json
from pathlib import Path
from typing import Any

from bench.adapters import InklingKVAdapter
from bench.document import final_answer
from bench.needles import grade, make_case
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock
from bench.telemetry import Snapshot, git_info, machine_info


def skip_state(prev, target):
    """Append just the current chunk from pass 2, leaving earlier pass 3 KV intact."""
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


class Visit:
    """Record the pass-2 residual blocks, then optionally bypass the third pass.

    The upstream loop resets its input and completed blocks on each visit
    to layer 6. Restore the pass-2 block list at its exit in layer 17.
    The skipped intermediate activations have no consumers.
    """

    def __init__(self, i, layer, state):
        self.i, self.layer, self.state = i, layer, state

    def __call__(self, x, blocks, cache, messages, **kw):
        import mlx.core as mx

        s = self.state
        if self.i == 6:
            s.turn += 1
        if s.turn == 3 and s.skip:
            skip_state(s.previous[self.i - 6], cache)
            if self.i == 17:
                blocks[:] = s.blocks
            return s.out
        x = self.layer(x, blocks, cache, messages, **kw)
        if s.turn == 2:
            s.previous.append(cache)
        if self.i == 17:
            if s.turn == 1:
                s.first = x
            elif s.turn == 2:
                a, b = [mx.fast.rms_norm(v.astype(mx.float32), None, 1e-6) for v in (s.first, x)]
                drift = 1 - mx.mean(a * b, axis=-1)
                # Average the top 1% token changes to avoid missing infrequent outliers.
                k = max(1, x.shape[1] // 100)
                score = mx.mean(mx.sort(drift, axis=-1)[..., -k:]).item()
                recent = sorted(s.scores[-64:])
                s.skip = len(recent) >= 4 and score < recent[len(recent) * 2 // 3]
                s.scores.append(score)
                s.decisions.append(s.skip)
                s.out = x
                s.blocks = blocks.copy()
        return x


class Adaptive(InklingKVAdapter):
    """Only for this probe. This policy has no snapshot identity."""

    def save_kv(self, path):
        raise ValueError("adaptive depth snapshots are unsupported")

    def load_kv(self, path, **kwargs):
        raise ValueError("adaptive depth snapshots are unsupported")

    def prefill(self, tokens, progress=False):
        visits = tuple(range(18)) + tuple(range(6, 18)) + tuple(range(6, 24))
        if (
            tuple(self.lm.model.layer_indices) != visits
            or self.kv_bits != 4
            or self.attention != "sampled"
            or self._shared is not None
            or self.prefill_chunk != "auto"
        ):
            raise ValueError("expected pinned 4-bit sampled Mini with independent prompts")
        self.until = len(tokens) - 1024
        self.scores, self.decisions = [], []
        return super().prefill(tokens, progress)

    def _step_logits(self, ids):
        if ids.shape[1] <= 1 or self.cache[0].caches[0].offset + ids.shape[1] > self.until:
            return super()._step_logits(ids)
        layers = self.lm.model.layers
        original = layers[6:18]
        self.turn, self.skip, self.previous = 0, False, []
        try:
            layers[6:18] = [Visit(i, layer, self) for i, layer in enumerate(original, 6)]
            result = super()._step_logits(ids)
            if self.turn != 3:
                raise RuntimeError("unexpected loop visit count")
            return result
        finally:
            layers[6:18] = original
            self.out = self.first = self.previous = self.blocks = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not all(4096 <= n <= 1048576 - 256 for n in args.contexts):
        parser.error("context must leave space for 256 tokens")
    args.out.mkdir(exist_ok=True, parents=True)
    with GpuLock():
        import mlx.core as mx

        a = Adaptive(
            DEFAULT_MODEL,
            revision=DEFAULT_REVISION,
            kv_bits=4,
            kv_group_size=32,
            attention="sampled",
        )
        try:
            a.load()
            a.generate(a.encode_chat("hello"), 8)
            for n in args.contexts:
                a.reset()
                case = make_case(lambda s: len(a.tokenizer.encode(s, add_special_tokens=False)), n)
                ids = a.encode_chat(case.prompt_text)
                mx.reset_peak_memory()
                snap = Snapshot()
                result = a.generate(ids, 256, False, progress=True)
                tel = snap.finish()
                row: dict[str, Any] = dict(
                    **git_info(),
                    target=n,
                    model=DEFAULT_MODEL,
                    revision=DEFAULT_REVISION,
                    machine=machine_info(),
                    kv_bits=a.kv_bits,
                    kv_group_size=a.kv_group_size,
                    seed=1234,
                    result=result.to_dict(),
                    telemetry=tel,
                    needle=grade(case, result.text),
                    visible=grade(case, final_answer(result.text)),
                    scores=a.scores,
                    skipped=a.decisions,
                )
                print(
                    n,
                    sum(a.decisions),
                    len(a.decisions),
                    result.ttft_s,
                    row["needle"]["hits"],
                    row["visible"]["hits"],
                    tel["vm"]["swapouts"],
                    flush=True,
                )
                (args.out / f"adaptive{n}.json").write_text(json.dumps(row, allow_nan=False))
                if tel["vm"].get("swapouts") != 0:
                    raise RuntimeError("invalid comparison due to swap or missing counters")
        finally:
            a.close()


if __name__ == "__main__":
    main()
