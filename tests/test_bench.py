import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mlx.core as mx

from bench import run, telemetry
from bench.adapters import InklingKVAdapter, MlxAdapter, make_adapter
from bench.needles import grade, make_case


class AdapterTests(unittest.TestCase):
    def adapter(self):
        a = MlxAdapter("test")
        a._last = mx.array([3])
        a._first_token = 3
        a.eos_ids = {5}
        a._step_logits = Mock(side_effect=lambda x: mx.eye(10)[x + 1])
        return a

    def test_decode_pending_only(self):
        a = self.adapter()
        self.assertEqual(a.decode(1)["tokens"], [3])
        a._step_logits.assert_not_called()
        a.eos_ids = {3}
        self.assertEqual(a.decode(5)["tokens"], [3])
        a._step_logits.assert_not_called()

    def test_decode_eos_does_not_advance_past_it(self):
        a = self.adapter()
        self.assertEqual(a.decode(6)["tokens"], [3, 4, 5])
        self.assertEqual(a._step_logits.call_count, 2)
        self.assertEqual(a.decode(2, False)["tokens"], [5, 6])

    def test_bad_chunk_and_group_options(self):
        with self.assertRaises(ValueError):
            MlxAdapter("test", prefill_chunk="0")
        a = make_adapter("inkling-kv", "test", kv_group_size=32)
        assert isinstance(a, InklingKVAdapter)
        self.assertEqual(a.kv_group_size, 32)

    def test_fused_prefill_restores_cache_limit_on_failure(self):
        adapter = InklingKVAdapter("test", attention="fused")
        with (
            patch.object(adapter, "_make_cache", side_effect=RuntimeError("abort")),
            patch.object(mx, "set_cache_limit", return_value=1024) as limit,
            self.assertRaisesRegex(RuntimeError, "abort"),
        ):
            adapter.prefill([1, 2])
        limit.assert_called_with(1024)

    def test_sampled_prompt_boundary_and_cleanup(self):
        adapter = InklingKVAdapter("test", attention="sampled")
        layer = Mock(is_sliding=False)
        adapter.lm = Mock()
        adapter.lm.model.layers = [layer]

        def stop():
            self.assertEqual(layer.self_attn.sample_until, 32768 - 1024)
            raise RuntimeError("stop")

        with (
            patch.object(adapter, "_make_cache", side_effect=stop),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            adapter.prefill([1] * 32768)
        self.assertEqual(layer.self_attn.sample_until, 0)
        with self.assertRaises(ValueError):
            run.main(["--engine", "inkling-kv", "--attention", "sampled", "--golden-save"])

    def test_invalid_layout(self):
        a = InklingKVAdapter("test")
        a.visit_is_sliding = [True] * 48
        with self.assertRaisesRegex(ValueError, "40 sliding"):
            a._make_cache()

    def test_wired_restored_on_load_error(self):
        with (
            tempfile.TemporaryDirectory() as path,
            patch("mlx.core.set_wired_limit", return_value=123) as wired,
            patch("mlx_vlm.utils.load_model", side_effect=RuntimeError("broken")),
        ):
            with self.assertRaisesRegex(RuntimeError, "broken"):
                MlxAdapter(path).load()
            wired.assert_called_with(123)


class BenchTests(unittest.TestCase):
    def test_name_code_pairs(self):
        case = make_case(len, 4096, 2)
        (a, x), (b, y) = case.needles.items()
        self.assertEqual(grade(case, f"{a}: {y}\n{b}: {x}")["hits"], 0)
        self.assertEqual(grade(case, f"{a}: {x}\n{b}'s access code is {y}.")["hits"], 2)
        with self.assertRaises(ValueError):
            make_case(len, 4096, 0)

    def test_lock_failure_and_reuse(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "LOCK_PATH", Path(tmp) / "lock"),
        ):
            other = run.GpuLock()
            with run.GpuLock(), self.assertRaises(SystemExit):
                other.__enter__()
            self.assertTrue(other.f.closed)
            with self.assertRaises(RuntimeError), run.GpuLock():
                raise RuntimeError
            self.assertEqual(run.LOCK_PATH.read_text(), "")

    def test_vm_units(self):
        sample = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nSwapouts: 262144.\n"
        with patch.object(telemetry, "_run", return_value=sample):
            self.assertEqual(
                telemetry.vm_delta({"swapouts": 0}, telemetry.vm_stat())["swapout_gb"], 1
            )
            self.assertNotIn("swapouts", telemetry.vm_delta({}, telemetry.vm_stat()))

    def test_golden_requires_tokens_and_same_prompt(self):
        record = {"sha256": None, "prompt_sha": "abc", "tokens": []}
        self.assertFalse(run.golden_match(record, record))
        record.update(sha256=run.sha256_tokens([42]), tokens=[42])
        self.assertTrue(run.golden_match(record, record))
        self.assertFalse(run.golden_match(record, dict(record, prompt_sha="other")))

    def test_term_unwinds_lock(self):
        import signal

        previous = signal.getsignal(signal.SIGTERM)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "LOCK_PATH", Path(tmp) / "lock"),
        ):
            with run.GpuLock():
                handler = signal.getsignal(signal.SIGTERM)
                self.assertTrue(callable(handler))
                assert callable(handler)
                with self.assertRaises(SystemExit):
                    handler(signal.SIGTERM, None)
            self.assertIs(signal.getsignal(signal.SIGTERM), previous)

    def test_swap_usage(self):
        self.assertEqual(
            telemetry.swap_used_gib("total = 8192.00M used = 1536.00M free = 6656.00M"), 1.5
        )
        self.assertIsNone(telemetry.swap_used_gib("unavailable"))

    def test_roundtrip_cleanup_on_reset_error(self):
        from bench.ssd_roundtrip import roundtrip

        adapter = Mock()
        adapter.reset.side_effect = RuntimeError("reset")

        def fail(path):
            path.write_bytes(b"incomplete")
            raise OSError

        adapter.save_kv.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "reset"):
            roundtrip(adapter, [], None, 4096, 256, threads=1, chunk_mib=1, do_sweep=False)
        self.assertFalse(adapter.save_kv.call_args.args[0].parent.exists())

    def test_uncached_short_io(self):
        from bench.io_utils import read_uncached, write_uncached

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file"
            write_uncached(path, b"123")
            with self.assertRaises(ValueError):
                read_uncached(path, into=bytearray(1))
            with patch("os.readv", return_value=0), self.assertRaises(EOFError):
                read_uncached(path)
            with patch("os.write", side_effect=[0, 3]), self.assertRaises(OSError):
                write_uncached(path, b"123")

    def test_omlx_revision_client_and_settings_cleanup(self):
        from bench.adapters import OmlxAdapter

        a = make_adapter("omlx", "test", revision="pinned")
        assert isinstance(a, OmlxAdapter)
        self.assertEqual(a.revision, "pinned")
        with tempfile.TemporaryDirectory() as tmp:
            a._settings_path = Path(tmp) / "settings.json"
            a._settings_backup = None
            a._settings_path.write_text("server overrides")
            a.proc = Mock()
            a.client = Mock()
            client = a.client
            a.close()
            client.close.assert_called_once()
            self.assertFalse(a._settings_path.exists())

    def test_portable_report_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = run.parse_args(["--model", tmp, "--out-dir", tmp, "--golden-file", tmp])
            config = run.report_config(args)
            self.assertNotIn(tmp, str(config))
            self.assertEqual(config["model"], "<local-model>")
        self.assertEqual(run.report_config(run.parse_args([]))["model"], run.DEFAULT_MODEL)
        self.assertNotIn("hostname", telemetry.machine_info(include_mlx=False))

    def test_omlx_executable_override(self):
        import os

        from bench.adapters import OmlxAdapter

        with patch.dict(os.environ, {"OMLX_BIN": "custom-omlx"}):
            self.assertEqual(OmlxAdapter("test").omlx_bin, "custom-omlx")
            self.assertEqual(OmlxAdapter("test", omlx_bin="explicit").omlx_bin, "explicit")
