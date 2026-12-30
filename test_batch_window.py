import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from batch_window import Request, measure, read_trace, replay, sweep

HERE = Path(__file__).parent


class BatchingTests(unittest.TestCase):
    def test_full_batch_closes_before_deadline(self):
        jobs = [Request(0, 8), Request(2, 4), Request(3, 9)]
        a, b = replay(jobs, 2, 8)
        self.assertEqual((a.start_us, a.end_us, b.start_us), (2000, 4048, 11000))

    def test_timer_does_not_reset_while_busy(self):
        jobs = [Request(0, 2000), Request(0, 2000), Request(1, 4)]
        a, b = replay(jobs, 2, 4)
        self.assertEqual(a.end_us, 14000)
        self.assertEqual(b.start_us, a.end_us)

    def test_inclusive_deadline(self):
        jobs = [Request(t, 1) for t in (0, 3, 4)]
        a, b = replay(jobs, 4, 3)
        self.assertEqual(a.requests, tuple(jobs[:2]))
        self.assertEqual(b.start_us, 7000)

    def test_zero_wait_takes_simultaneous_requests(self):
        self.assertEqual(len(replay([Request(0, 1)] * 2, 4, 0)), 1)

    def test_known_cost_and_padding(self):
        result = measure([Request(10, 100), Request(10, 300)], 2, 5)
        self.assertEqual(result.p95_ms, 3.8)
        self.assertEqual(result.padding_pct, 100 / 3)
        self.assertAlmostEqual(result.requests_per_s, 2 / .0038)

    def test_nearest_rank_excludes_one_outlier_at_twenty(self):
        jobs = [Request(i * 10, 100) for i in range(19)] + [Request(190, 10000)]
        self.assertEqual(measure(jobs, 1, 0).p95_ms, 2.3)

    def test_no_feasible_configuration(self):
        self.assertIsNone(sweep([Request(0, 2)], 2, [1], 1)["best"])

    def test_stable_fifo_and_no_overlap(self):
        rng = random.Random(42)
        for _ in range(100):
            arrivals = sorted(rng.randrange(100) for _ in range(50))
            jobs = [Request(t, rng.randrange(1, 500)) for t in arrivals]
            size = rng.randrange(1, 12)
            wait = rng.randrange(8)
            batches = replay(jobs, size, wait)
            self.assertEqual([r for b in batches for r in b.requests], jobs)
            free = 0
            for batch in batches:
                self.assertLessEqual(len(batch.requests), size)
                self.assertGreaterEqual(batch.start_us, free)
                self.assertGreaterEqual(batch.start_us, batch.requests[-1].at_ms * 1000)
                deadline = (batch.requests[0].at_ms + wait) * 1000
                self.assertLessEqual(batch.start_us, max(free, deadline))
                free = batch.end_us

    def test_bad_traces(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "bad.csv")
            for rows in ("", "-1,4", "3,0", "3,10\n2,20", "0,abc", "0,2,3"):
                path.write_text("at_ms,tokens\n" + rows)
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    read_trace(path)

    def test_cli_report(self):
        command = [sys.executable, "batch_window.py", "examples/bursts.csv", "--json"]
        report = json.loads(subprocess.check_output(command, cwd=HERE))
        self.assertEqual(report["requests"], 80)
        self.assertEqual(report["best"]["wait_ms"], 0)
        self.assertEqual(report["best"]["p95_ms"], 5.112)


if __name__ == "__main__":
    unittest.main()
