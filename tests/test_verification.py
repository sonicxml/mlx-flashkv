import copy
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.compare import LIMITS, compare, evaluate
from bench.verify import validate


def pair():
    samples = {
        mode: {"metrics": dict.fromkeys(LIMITS, 100.0), "prompt": "p", "digest": "d"}
        for mode in ("bf16", "8")
    }
    return {
        key: {
            "model": "test",
            "revision": "fixed",
            "prompt_tokens": 4028,
            "samples": copy.deepcopy(samples),
            "vm": {"swapouts": 0},
        }
        for key in ("base", "candidate")
    }


class ComparisonTests(unittest.TestCase):
    def test_threshold_direction(self):
        for key in LIMITS:
            case = pair()
            case["candidate"]["samples"]["8"]["metrics"][key] = 80 if key.endswith("tps") else 120
            self.assertEqual(compare([case])["failures"], [f"8/{key}"])
        self.assertFalse(compare([pair()])["failures"])

    def test_reject_token_mismatch(self):
        case = pair()
        case["base"]["samples"]["bf16"]["digest"] = "different"
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            compare([case])

    def test_swap_retry_and_exhaustion(self):
        bad = pair()
        bad["candidate"]["vm"]["swapouts"] = 10
        for cases, status in (([bad, pair(), pair()], "pass"), ([bad] * 4, "inconclusive")):
            report: dict = {"pairs": []}
            with (
                patch("bench.compare.run_pair", side_effect=cases),
                patch("builtins.print") as retry,
            ):
                evaluate(Path("."), 2, report)
            self.assertEqual(retry.call_count, len(cases) - report["valid_pairs"])
            self.assertEqual(report["status"], status)
            self.assertEqual(len(report["pairs"]), len(cases))

    def test_noise_cannot_hide_different_tokens(self):
        bad = pair()
        bad["candidate"]["vm"]["swapouts"] = 1
        bad["candidate"]["samples"]["8"]["digest"] = "changed"
        with (
            patch("bench.compare.run_pair", return_value=bad),
            self.assertRaisesRegex(RuntimeError, "mismatch"),
        ):
            evaluate(Path("."), 2, {"pairs": []})

    def test_noisy_pair_triggers_retry(self):
        slow = pair()
        slow["base"]["samples"]["8"]["metrics"]["prefill_s"] = 150
        report: dict = {"pairs": []}
        with patch("bench.compare.run_pair", side_effect=[slow, pair(), slow, pair()]):
            # The third sample has a stable median after one noisy pair.
            evaluate(Path("."), 2, report)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["valid_pairs"], 3)

    def test_persistent_regression(self):
        case = pair()
        case["candidate"]["samples"]["bf16"]["metrics"]["eos_tps"] = 91
        report: dict = {"pairs": []}
        with patch("bench.compare.run_pair", return_value=case):
            evaluate(Path("."), 2, report)
        self.assertEqual(report["status"], "regression")


class IntegrationGateTests(unittest.TestCase):
    def setUp(self):
        self.row: dict = {
            "type": "ssd_roundtrip",
            "target_tokens": 4096,
            "prompt_tokens": 4028,
            "audited_eos_index": 4,
            "fd_growth": 0,
            "leaked_workers": [],
            "kv_bits": 8,
            "warm_tokens": list(range(256)),
            "save": {"payload_sha256": "a" * 64},
            "save_telemetry": {"vm": {"swapouts": 0}},
            "prefill_telemetry": {"vm": {"swapouts": 0}},
            "reload_modes": [
                {
                    "verify": v,
                    "load": {"verified": v, "payload_sha256": "a" * 64},
                    "byte_exact": True,
                    "token_identical": True,
                    "reloaded_tokens": list(range(256)),
                    "needle": {"hits": 4, "n": 4},
                    "reload_telemetry": {"vm": {"swapouts": 0}},
                }
                for v in (True, False)
            ],
        }

    def test_reject_incomplete_or_bad_result(self):
        validate([self.row], 8)
        for mutate in (
            lambda r: r["reload_modes"].pop(),
            lambda r: r["reload_modes"][0]["needle"].update(hits=3),
            lambda r: r["reload_modes"][0].update(byte_exact=False),
            lambda r: r["reload_modes"][1]["reloaded_tokens"].pop(),
            lambda r: r["save_telemetry"]["vm"].pop("swapouts"),
            lambda r: r["prefill_telemetry"]["vm"].update(swapouts=1),
            lambda r: r.update(audited_eos_index=0),
            lambda r: r.update(fd_growth=1),
            lambda r: r.update(leaked_workers=["io"]),
        ):
            case = copy.deepcopy(self.row)
            mutate(case)
            with self.assertRaises(ValueError):
                validate([case], 8)

    def test_missing_golden(self):
        self.row["kv_bits"] = None
        with self.assertRaisesRegex(ValueError, "golden"):
            validate([self.row], None)
