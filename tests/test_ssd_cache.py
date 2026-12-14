"""Complete 48-visit state, exact continuation, and rejection gates."""

import gc
import json
import struct
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from hypothesis import given, settings
from hypothesis import strategies as st
from mlx_vlm.models.cache import ArraysCache, CacheList

from inkling_kv import GlobalKVCache, GlobalQuantizedKVCache, SlidingRingKVCache
from inkling_kv.slab_io import ReadConfig
from inkling_kv.ssd_cache import (
    SnapshotError,
    SnapshotIntegrityError,
    SnapshotMismatchError,
    load,
    save,
)


class SSDCacheTests(unittest.TestCase):
    def test_independent_loads_and_lazy_views(self):
        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        first, _, _ = load(self.path, self.identity)
        second, _, _ = load(self.path, self.identity)
        self.path.unlink()
        kv = first[5].caches[0]
        old = kv.keys[..., 13:14, :]
        x = mx.ones((1, 1, 1, 64), mx.bfloat16)
        kv.update_and_fetch(x, x)
        mx.eval(kv.keys)
        del first, kv
        gc.collect()
        self.assertEqual(old.sum().item(), 0)
        self.assertEqual(second[5].caches[0].keys[..., 13:14, :].sum().item(), 0)

    def test_nocache_failure_closes_file(self):
        import os
        from unittest.mock import patch

        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        descriptors = []

        def fail(fd):
            descriptors.append(fd)
            raise OSError("nocache")

        with (
            patch("inkling_kv.ssd_cache._set_nocache", fail),
            self.assertRaisesRegex(OSError, "nocache"),
        ):
            load(self.path, self.identity)
        with self.assertRaises(OSError):
            os.fstat(descriptors[0])

    def test_invalid_metadata_even_without_hashing(self):
        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        with self.path.open("r+b") as f:
            f.seek(8)
            original = f.read(struct.unpack("<Q", f.read(8))[0])
            for mutate in (
                lambda h: h["visits"].pop(),
                lambda h: h["visits"][0].update(offset=14),
                lambda h: h["visits"][5].update(capacity=1),
                lambda h: h["visits"][0].update(conv=[True] * 3),
                lambda h: h["tensors"][1].update(shape=[1, 1, 4, 128]),
                lambda h: h["tensors"][1].update(dtype="int16"),
                lambda h: h["tensors"][1].update(byte_offset=1048576),
                lambda h: h["tensors"][1].update(byte_offset=h["file_size"] + 16384),
                lambda h: h["tensors"][1].update(shape=[-1, -1, 8, 64]),
                lambda h: h["tensors"][0].update(shape=[1, 1]),
                lambda h: h.pop("kv_bits"),
                lambda h: h["tensors"].pop(),
            ):
                header = json.loads(original)
                mutate(header)
                encoded = json.dumps(header).encode()
                f.seek(8)
                f.write(struct.pack("<Q", len(encoded)) + encoded)
                f.flush()
                with (
                    self.subTest(line=mutate.__code__.co_firstlineno),
                    self.assertRaises(SnapshotError),
                ):
                    load(self.path, self.identity, verify=False)

    def test_atomic_save_does_not_touch_other_writers(self):
        from unittest.mock import patch

        self.path.write_bytes(b"previous")
        sibling = self.path.with_name(self.path.name + ".tmp")
        sibling.write_bytes(b"another writer")
        for target in (
            "inkling_kv.ssd_cache._set_nocache",
            "inkling_kv.ssd_cache._write",
            "os.replace",
        ):
            with patch(target, side_effect=OSError("failure")), self.assertRaises(OSError):
                save(self.path, self.make_cache(None), mx.array([42]), self.identity)
            self.assertEqual(self.path.read_bytes(), b"previous")
            self.assertEqual(sibling.read_bytes(), b"another writer")
            self.assertEqual(set(self.path.parent.iterdir()), {self.path, sibling})

    def test_invalid_prefix_version_and_trailer(self):
        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        original = self.path.read_bytes()
        for invalid in (
            b"badmagic" + original[8:],
            original[:8] + struct.pack("<Q", 2**32),
            original + b"extra",
            original.replace(b'"version": 1', b'"version": 2'),
        ):
            self.path.write_bytes(invalid)
            with self.assertRaises(SnapshotError):
                load(self.path, self.identity)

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

    def make_cache(self, bits, *, fit=False):
        cache = []
        for i in range(48):
            kv = (
                (
                    GlobalQuantizedKVCache(32, 32 if fit else 64, bits=bits, refine=fit)
                    if bits
                    else GlobalKVCache(32)
                )
                if i % 6 == 5
                else SlidingRingKVCache(8)
            )
            x = mx.arange(13 * 64).reshape(1, 1, 13, 64).astype(mx.bfloat16) / 100
            kv.update_and_fetch(x, x + 1)
            conv = ArraysCache(4)
            conv.cache = [mx.array([i, j], mx.bfloat16) if j != 2 else None for j in range(4)]
            cache.append(CacheList(kv, conv))
        return cache

    @settings(max_examples=10, deadline=None)
    @given(st.sampled_from([None, 4, 8]), st.integers(1, 18), st.integers(0, 47), st.booleans())
    def test_generated_snapshot(self, bits, length, visit, verify):
        identity = {**self.identity, "kv_bits": bits}
        cache = self.make_cache(bits)
        x = mx.ones((1, 1, length, 64), mx.bfloat16)
        for cl in cache:
            cl.caches[0].update_and_fetch(x, -x)
        original = save(self.path, cache, mx.array([length]), identity)
        restored, last, _ = load(self.path, identity, verify=verify)
        replay = save(self.path.with_suffix(".copy"), restored, last, identity)
        self.assertEqual(original["payload_sha256"], replay["payload_sha256"])
        with self.path.open("r+b") as f:
            f.seek(8)
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            header["visits"][visit]["offset"] -= 1
            data = json.dumps(header).encode()
            f.seek(8)
            f.write(struct.pack("<Q", len(data)) + data)
        with self.assertRaises(SnapshotIntegrityError):
            load(self.path, identity, verify=verify)

    def test_asymmetric_snapshot_rejected_before_write(self):
        cache = self.make_cache(8)
        mixed = GlobalQuantizedKVCache(32, 32, bits=8, value_bits=4)
        x = mx.ones((1, 1, 13, 64), mx.bfloat16)
        mixed.update_and_fetch(x, x)
        cache[5] = CacheList(mixed, cache[5].caches[1])
        with self.assertRaises(SnapshotMismatchError):
            save(self.path, cache, mx.array([1]), self.identity)
        self.assertFalse(self.path.exists())

    def test_fitted_snapshot_policy(self):
        for extra in ({}, {"sampled_policy": "test"}):
            identity = {**self.identity, **extra, "kv_bits": 4, "kv_group_size": 32}
            fitted = {**identity, "kv_fit": "affine-ls3-v1"}
            cache = self.make_cache(4, fit=True)
            save(self.path, cache, mx.array([1]), fitted)
            with self.assertRaises(SnapshotError):
                load(self.path, identity, verify=False)
            restored, _, _ = load(self.path, fitted)
            kv = restored[5].caches[0]
            self.assertTrue(kv.refine)
            x = mx.random.normal((1, 1, 2, 64)).astype(mx.bfloat16)
            for a, b in zip(
                kv.update_and_fetch(x, x), cache[5].caches[0].update_and_fetch(x, x), strict=True
            ):
                for u, v in zip(a, b, strict=True):
                    self.assertTrue(mx.array_equal(u, v).item())

    def test_roundtrip_bf16_and_quantized(self):
        for bits in (None, 4, 8):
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

    def test_reader_configs_and_unverified_exactness(self):
        cache = self.make_cache(None)
        # Non-page-aligned and odd-length slab, including a zero-sized tensor.
        cache[0].caches[1].cache[0] = mx.arange(16387).astype(mx.uint8)
        cache[0].caches[1].cache[1] = mx.zeros((1, 0, 2), dtype=mx.float32)
        original = save(self.path, cache, mx.array([42]), self.identity)
        for threads, chunk in ((1, 16384), (2, 32768), (4, 1048576), (8, 4194304)):
            for verify in (True, False):
                with self.subTest(threads=threads, chunk=chunk, verify=verify):
                    restored, last, stats = load(
                        self.path,
                        self.identity,
                        verify=verify,
                        config=ReadConfig(threads, chunk),
                    )
                    second = save(self.path.with_suffix(".exact"), restored, last, self.identity)
                    self.assertEqual(original["payload_sha256"], second["payload_sha256"])
                    self.assertEqual(stats["verified"], verify)
                    self.assertGreaterEqual(stats["phases"]["raw_read_s"], 0)
                    if not verify:
                        self.assertEqual(stats["phases"]["verify_s"], 0)
        for args in ((0, 16384), (1, 1), (1, 16385)):
            with self.assertRaises(ValueError):
                ReadConfig(*args)

    def test_shared_storage_lifetime_and_gpu_use(self):
        cache = self.make_cache(None)
        expected = mx.array(cache[5].caches[0].keys)
        save(self.path, cache, mx.array([42]), self.identity)
        restored, _, _ = load(self.path, self.identity)
        gc.collect()
        # Use externally owned slabs in new GPU arithmetic after load locals die.
        actual = restored[5].caches[0].keys
        self.assertTrue(mx.array_equal(actual + 1, expected + 1).item())
        restored[5].caches[0].update_and_fetch(
            mx.ones((1, 1, 1, 64), mx.bfloat16), mx.ones((1, 1, 1, 64), mx.bfloat16)
        )
        gc.collect()
        self.assertTrue(mx.array_equal(actual[..., :13, :], expected[..., :13, :]).item())
        self.assertTrue(mx.array_equal(actual[..., 13:14, :], mx.ones((1, 1, 1, 64))).item())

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
        with self.assertRaises(SnapshotMismatchError):
            adapter.load_kv(self.path, prompt_sha256="wrong")
        self.assertEqual(adapter._prompt_sha256, self.identity["prompt_sha256"])
        second = adapter.save_kv(self.path.with_suffix(".fresh"))
        self.assertEqual(stats["payload_sha256"], second["payload_sha256"])
        adapter.reset()

    def test_sampled_snapshot_isolation(self):
        cache = self.make_cache(None)
        sampled = {**self.identity, "sampled_policy": "coverage-v1-chunk-1024"}
        save(self.path, cache, mx.array([42]), sampled)
        self.assertEqual(self.path.read_bytes()[:8], b"INKKVS01")
        load(self.path, sampled)
        for expected in (self.identity, {**sampled, "sampled_policy": "coverage-v1-chunk-512"}):
            with self.assertRaises(SnapshotMismatchError):
                load(self.path, expected, verify=False)
        save(self.path, cache, mx.array([42]), self.identity)
        with self.assertRaises(SnapshotMismatchError):
            load(self.path, sampled)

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

    def test_payload_checksum_and_manifest_validation(self):
        save(self.path, self.make_cache(None), mx.array([42]), self.identity)
        with open(self.path, "r+b") as f:
            f.seek(8)
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            header["payload_sha256"] = "0" * 64
            encoded = json.dumps(header, sort_keys=True).encode()
            f.seek(8)
            f.write(struct.pack("<Q", len(encoded)) + encoded)
        with self.assertRaisesRegex(SnapshotIntegrityError, "payload SHA-256"):
            load(self.path, self.identity)
        load(self.path, self.identity, verify=False)
        header["tensors"][0]["byte_length"] += 1
        with open(self.path, "r+b") as f:
            encoded = json.dumps(header, sort_keys=True).encode()
            f.seek(8)
            f.write(struct.pack("<Q", len(encoded)) + encoded)
        for verify in (True, False):
            with self.assertRaisesRegex(SnapshotIntegrityError, "manifest"):
                load(self.path, self.identity, verify=verify)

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
        load(self.path, self.identity, verify=False)
        with self.assertRaisesRegex(SnapshotIntegrityError, "corrupted tensor"):
            load(self.path, self.identity)
        with open(self.path, "r+b") as f:
            f.truncate(header["file_size"] - 1)
        with self.assertRaisesRegex(SnapshotIntegrityError, "truncated"):
            load(self.path, self.identity)
        with self.assertRaisesRegex(SnapshotIntegrityError, "truncated"):
            load(self.path, self.identity, verify=False)
        with open(self.path, "r+b") as f:
            f.truncate(100)
        with self.assertRaises(SnapshotIntegrityError):
            load(self.path, self.identity)


if __name__ == "__main__":
    unittest.main()
