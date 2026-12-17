import unittest

from bench.real_report import rates, report, summarize


class ReportingTests(unittest.TestCase):
    def test_worst_is_a_whole_seed(self):
        rows = [
            dict(hits=dict(lookup=6, join=0, maximum=1)),
            dict(hits=dict(lookup=1, join=5, maximum=3)),
        ]
        result = rates(rows, "hits")
        self.assertEqual(result["all"]["worst"], 7 / 15)
        self.assertEqual(result["all"]["mean"], 8 / 15)
        self.assertEqual(result["lookup"]["worst"], 1 / 6)
        self.assertEqual(result["join"]["worst"], 0)

    def test_partial_and_duplicate(self):
        row = {"seeds": [1, 2], "seed": 1}
        with self.assertRaises(ValueError):
            summarize([row, row])
        with self.assertRaises(ValueError):
            summarize([row])
        with self.assertRaises(ValueError):
            report([])
