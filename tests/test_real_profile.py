import unittest
from collections import Counter

from bench.real_profile import phase, useful_pairs


class ProfileTests(unittest.TestCase):
    def test_loop_count(self):
        self.assertEqual(
            Counter(map(phase, range(48))),
            dict(prelude=6, loop1=12, loop2=12, loop3=12, postlude=6),
        )

    def test_useful_pairs_excludes_skipped_keys(self):
        for offset in (0, 1023, 1049, 32768, 131072):
            dense = max(0, offset - 1023) // 32 * 32
            for n in (1, 19, 1024):
                for prefix in (dense, dense // 2):
                    self.assertEqual(
                        useful_pairs(n, offset, prefix),
                        sum(i + offset + 1 - dense + prefix for i in range(n)),
                    )
