import unittest

from bench.real_schedule import UniformAdapter, shortened


class ScheduleTests(unittest.TestCase):
    def test_only_body(self):
        for size in (3071, 3072, 3073, 131072 - 109, 1048576 - 109):
            starts = [
                i for i in range(0, size, 1024) if shortened(i, min(1024, size - i), size - 1024)
            ]
            self.assertEqual(starts, list(range(1024, size - 2047, 1024)))
            self.assertFalse(shortened(size, 1, 0))

    def test_no_snapshot(self):
        with self.assertRaises(ValueError):
            UniformAdapter()._snapshot_identity()
