"""Complete 48-visit state, exact continuation, and rejection gates."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, CacheList

from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.ssd_cache import SnapshotIntegrityError, SnapshotMismatchError, load, save


class SSDCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "snapshot.kv"
        self.identity = {
            "model_repo": "test",
            "model_revision": "pinned",
            "kv_bits": None,
            "kv_group_size": 64,
            "quantization": {"bits": 4},
            "prompt_sha256": "a" * 64,
        }

    def make_cache(self, bits):
        cache = []
        for i in range(48):
            kv = (
                (GlobalQuantizedKVCache(32) if bits else GlobalKVCache(32))
                if i % 6 == 5
                else SlidingRingKVCache(8)
            )
            x = mx.arange(13 * 64).reshape(1, 1, 13, 64).astype(mx.bfloat16) / 100
            kv.update_and_fetch(x, x + 1)
            conv = ArraysCache(4)
            conv.cache = [mx.array([i, j], mx.bfloat16) if j != 2 else None for j in range(4)]
            cache.append(CacheList(kv, conv))
        return cache

    def test_roundtrip_bf16_and_quantized(self):
        for bits in (None, 8):
            with self.subTest(bits=bits):
                identity = {**self.identity, "kv_bits": bits}
                cache = self.make_cache(bits)
                original = save(self.path, cache, mx.array([42]), identity)
                restored, last, stats = load(self.path, identity)
                self.assertEqual(last.item(), 42)
                self.assertEqual(original["payload_sha256"], stats["payload_sha256"])
                second = save(self.path.with_suffix(".second"), restored, last, identity)
                self.assertEqual(second["payload_sha256"], original["payload_sha256"])
                for before, after in zip(cache, restored, strict=True):
                    self.assertEqual(before.caches[0].offset, after.caches[0].offset)
                    x = mx.ones((1, 1, 1, 64), mx.bfloat16)
                    a = before.caches[0].update_and_fetch(x, x)
                    b = after.caches[0].update_and_fetch(x, x)
                    for av, bv in zip(a, b, strict=True):
                        if isinstance(av, tuple):
                            for ap, bp in zip(av, bv, strict=True):
                                self.assertTrue(mx.array_equal(ap, bp).item())
                        else:
                            self.assertTrue(mx.array_equal(av, bv).item())

    def test_fresh_adapter_load_without_prefill(self):
        from bench.adapters import InklingKVAdapter

        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        model_path = Path(self.temp.name)
        (model_path / "config.json").write_text(json.dumps({"quantization": {"bits": 4}}))
        adapter = InklingKVAdapter("test", revision="pinned")
        adapter.model_path = model_path
        with self.assertRaisesRegex(SnapshotMismatchError, "expected prompt_sha256"):
            adapter.load_kv(self.path)
        stats = adapter.load_kv(self.path, prompt_sha256=self.identity["prompt_sha256"])
        self.assertEqual(adapter._first_token, 42)
        self.assertEqual(len(adapter.cache), 48)
        second = adapter.save_kv(self.path.with_suffix(".fresh"))
        self.assertEqual(stats["payload_sha256"], second["payload_sha256"])
        adapter.reset()

    def test_identity_rejections(self):
        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        for key in (
            "prompt_sha256",
            "model_repo",
            "model_revision",
            "kv_bits",
            "kv_group_size",
            "quantization",
        ):
            with self.subTest(key=key), self.assertRaisesRegex(SnapshotMismatchError, key):
                load(self.path, {**self.identity, key: "wrong"})

    def test_corruption_and_truncation(self):
        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        with open(self.path, "r+b") as f:
            f.seek(8)
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
            f.seek(header["tensors"][-1]["byte_offset"])
            value = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(SnapshotIntegrityError, "corrupted tensor"):
            load(self.path, self.identity)
        with open(self.path, "r+b") as f:
            f.truncate(header["file_size"] - 1)
        with self.assertRaisesRegex(SnapshotIntegrityError, "truncated"):
            load(self.path, self.identity)
        with open(self.path, "r+b") as f:
            f.truncate(100)
        with self.assertRaises(SnapshotIntegrityError):
            load(self.path, self.identity)


if __name__ == "__main__":
    unittest.main()
