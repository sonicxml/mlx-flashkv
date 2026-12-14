import unittest

from bench.real_corpus import distinct
from bench.real_eval import SEEDS, score, tasks


class EvaluationTests(unittest.TestCase):
    def test_visible_only(self):
        for text in ("123456", " 123,456.\n", " 123456<|end_message|>"):
            self.assertTrue(score(text, "123456", True))
        for text in ("", "123456 888999", "x123456", "<|content_thinking|>123456", "1234567"):
            self.assertFalse(score(text, "123456", True))
        self.assertFalse(score("123456", "123456", False))

    def test_distinct(self):
        seen = set()
        text = "Some words here\n\nSome  words HERE\n\nOther paragraph"
        self.assertEqual(list(distinct(text, seen)), ["Some words here", "Other paragraph"])
        self.assertEqual(list(distinct(text, seen)), [])

    def test_coverage(self):
        for seed in SEEDS:
            records, queries = tasks(seed)
            self.assertEqual((records, queries), tasks(seed))
            self.assertEqual(len(records), 12)
            lookup = [(d[0], v) for k, d, _, v in queries if k == "lookup"]
            self.assertEqual(len(lookup), 6)
            self.assertEqual(len(dict(lookup)), 6)
            self.assertLess(min(lookup)[0], 0.04)
            self.assertGreater(max(lookup)[0], 0.96)
            self.assertEqual(sum(0.4 < d < 0.6 for d, _ in lookup), 2)
            for kind, ds, _, answer in queries:
                if kind != "lookup":
                    self.assertGreater(abs(ds[0] - ds[1]), 0.44)
                if kind == "maximum":
                    self.assertEqual(answer, max(dict(lookup)[d] for d in ds))
                elif kind == "join":
                    self.assertEqual(answer, dict(lookup)[ds[-1]])

    def test_decimal_grammar_is_label_blind(self):
        from types import SimpleNamespace

        import mlx.core as mx

        from bench.real_eval import decimal_answer, decimal_vocabulary

        class Tokenizer:
            def encode(self, text, add_special_tokens):
                return [1001] if text == " " else [int(text)]

            def decode(self, ids, **kwargs):
                return "".join(f"{i:03d}" for i in ids)

        def step(ids):
            logits = mx.zeros((1, 1, 1002))
            logits[0, 0, 1000] = 100
            logits[0, 0, 7 if ids.item() == 1001 else 999] = 42
            return logits

        tok = Tokenizer()
        a = SimpleNamespace(tokenizer=tok, _step_logits=step, cache=[])
        space, choices = decimal_vocabulary(tok)
        self.assertEqual(choices, list(range(1000)))
        self.assertEqual(decimal_answer(a, space, mx.array(choices)), ("007999", [7, 999]))
