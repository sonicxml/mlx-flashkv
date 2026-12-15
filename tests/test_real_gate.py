import unittest
from unittest.mock import patch

from bench import real_gate


class GateTests(unittest.TestCase):
    def test_paired_checks(self):
        def row(seed):
            return dict(
                target=1048576,
                seed=seed,
                git_sha="clean",
                format="4",
                machine={},
                attention="sampled",
                prefill_telemetry=dict(wall_s=601, metal_peak_gb=29, vm=dict(swapouts=0)),
                prompt_sha256="same",
                document_tokens=1048467,
                build=dict(prefill=dict(prefill_s=590, first_token=2)),
                telemetry=dict(metal_peak_gb=29, vm=dict(swapouts=0)),
                questions=[dict(suffix=[1], decode=dict(tokens=[2, 3]), number_tokens=[4, 5])],
            )

        def summary(rows):
            return [
                dict(
                    context=1048576,
                    free=dict(all=dict(mean=0.5, worst=0.4)),
                    decimal=dict(all=dict(mean=0.6, worst=0.4)),
                    times_s=[r["build"]["prefill"]["prefill_s"] for r in rows],
                    peak_metal_gib=max(r["telemetry"]["metal_peak_gb"] for r in rows),
                    swapouts=sum(r["telemetry"]["vm"]["swapouts"] for r in rows),
                )
            ]

        with (
            patch.object(real_gate, "baseline", return_value=[row(1), row(2)]),
            patch.object(real_gate, "report", side_effect=summary),
        ):
            rows = [row(2), row(1)]
            self.assertTrue(real_gate.compare(rows)["passed"])
            lower = summary(rows)
            lower[0]["free"]["all"]["worst"] = 0
            with patch.object(real_gate, "report", side_effect=[lower, summary(rows)]):
                self.assertFalse(real_gate.compare(rows)["passed"])
            rows[0]["build"]["prefill"]["prefill_s"] = 600
            rows[0]["telemetry"]["vm"]["swapouts"] = 1
            rows[0]["telemetry"]["metal_peak_gb"] = 31
            self.assertEqual(
                real_gate.compare(rows)["gates"],
                dict(recall=True, under_600s=False, peak_at_most_30_gib=False, zero_swapouts=False),
            )
            for change in [
                dict(seed=1),
                dict(git_sha="different"),
                dict(schedule="uniform"),
                dict(prompt_sha256="unpaired"),
                dict(terminal_kv=True),
            ]:
                with self.assertRaises(ValueError):
                    real_gate.compare([dict(row(2), **change), row(1)])
            with self.assertRaises(ValueError):
                real_gate.compare([row(1)])
