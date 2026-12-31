import io
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench import document
from bench.adapters import GenResult


class DocumentStatsTests(unittest.TestCase):
    def run_cli(self, stats, *flags, swap=("used = 1G", "used = 1023.75M")):
        output = io.StringIO()
        with (
            patch("sys.argv", ["document", "/private/doc", "--question", "one", *flags]),
            patch.object(Path, "read_text", return_value="body"),
            patch.object(document, "GpuLock", nullcontext),
            patch.object(document, "InklingKVAdapter") as adapter,
            patch.object(document, "split_chat", return_value=([1] * 1234, self.encode)),
            patch.object(
                document.tm, "vm_stat", side_effect=[{"swapouts": 12}, {"swapouts": 15}]
            ) as vm,
            patch.object(document.tm, "swap_usage", side_effect=swap) as usage,
            patch.object(document.tm, "mlx_peak_memory", return_value=3 * 1024**3) as peak,
            redirect_stdout(output),
        ):
            model = adapter.return_value
            model.lm.config.max_position_embeddings = 8192
            model.document.return_value = nullcontext(stats)
            model.generate.side_effect = [
                GenResult(1236, [1, 2], "<|content_text|>yes", None, 0.125, None, 20.5, None),
                GenResult(1237, [3], "<|content_text|>no", None, 0.25, None, None, None),
            ]
            document.main()
            if "--stats" not in flags:
                for counter in (vm, usage, peak):
                    counter.assert_not_called()
        return output.getvalue()

    @staticmethod
    def encode(query, *, direct):
        return [2, 3] if query == "one" else [4, 5, 6]

    def test_default_output(self):
        self.assertEqual(
            self.run_cli({"ready_s": 2}, "--label", "ignored"),
            "1234 document tokens, 6958 positions left, sampled attention, 4-bit KV\n"
            "Document ready in 2.00s\nyes\n2 question tokens, 0.125s to first token\n",
        )

    def test_build(self):
        stats = {
            "ready_s": 2,
            "prefill": {"prefill_s": 1.5},
            "save": {"seconds": 0.4, "file_gib": 1},
        }
        output = self.run_cli(
            stats, "--stats", "--label", "Books", "--terminal-kv", "--question", "two"
        )
        self.assertTrue(
            output.endswith(
                "no\n3 question tokens, 0.25s to first token\n\n"
                "--- Document stats ---\n"
                "Corpus: Books\n"
                "Document: 1,234 tokens\n"
                "4-bit KV, sampled attention, terminal-kv on\n"
                "Peak unified memory (MLX): 3.00 GiB\n"
                "System swap change: -0.25 MB | Swapout pages: 3\n"
                "Mode: build\n"
                "Document prefill: 1.50 s\n"
                "Snapshot save: 0.40 s | 1.00 GiB\n"
                "Total to document ready: 2.00 s\n"
                "Q1  Document + question: 1,236 tokens\n"
                "    TTFT 0.1250 s | Decode 20.50 tok/s | 2 generated\n"
                "Q2  Document + question: 1,237 tokens\n"
                "    TTFT 0.2500 s | Decode n/a | 1 generated\n"
            ),
            output,
        )

    def test_resume(self):
        stats = {"ready_s": 1, "load": {"seconds": 0.8, "file_gib": 2}}
        output = self.run_cli(stats, "--stats", swap=("", "used = 0M"))
        self.assertIn("System swap change: n/a", output)
        self.assertIn(
            "Mode: cold resume\nVerified snapshot load: 0.80 s | 2.00 GiB\n"
            "Cold resume to document ready: 1.00 s",
            output,
        )
        self.assertNotIn("Corpus:", output)
        self.assertNotIn("/private", output)

    def test_no_snapshot(self):
        stats = {"ready_s": 1, "prefill": {"prefill_s": 1}}
        output = self.run_cli(stats, "--stats", "--label", "Long label\n" * 20)
        self.assertNotIn("Snapshot", output)
        self.assertTrue(
            all(len(line) < 68 for line in output.split("--- Document stats ---")[1].splitlines())
        )
