import json
from fractions import Fraction
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from batch_window import Request, measure, read_trace, replay, scale_trace, sweep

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

    def test_utf8_bom_before_csv_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "trace.csv")
            path.write_bytes(b"\xef\xbb\xbfat_ms,tokens\r\n0,64\r\n")
            self.assertEqual(read_trace(path), [Request(0, 64)])

    def test_bad_traces(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "bad.csv")
            for rows in ("", "-1,4", "3,0", "3,10\n2,20", "0,abc", "0,2,3"):
                path.write_text("at_ms,tokens\n" + rows)
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    read_trace(path)

    def test_cli_csv_quoting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "trace.csv")
            cmd = [sys.executable, "batch_window.py", str(path), "--json"]
            path.write_bytes(b"at_ms,tokens\n0,32\n")
            expected = json.loads(subprocess.check_output(cmd, cwd=HERE))
            for source in (b'"at_ms","tokens"\r\n"0","32"\r\n',
                           b'\xef\xbb\xbf"at_ms","tokens"\r\n"0","32"'):
                with self.subTest(valid=source):
                    path.write_bytes(source)
                    self.assertEqual(json.loads(subprocess.check_output(cmd, cwd=HERE)), expected)

            for source in (b'"at_"ms,tokens\n0,32\n',
                           b'at_ms,tokens\n0,16\n0,"32',
                           b'at_ms,tokens\n0,16\n0,"32\n',
                           b'at_ms,tokens\n0,16\n0,"3"2\n',
                           b'at_ms,tokens\n0,16\n"0" ,32\n'):
                with self.subTest(invalid=source):
                    path.write_bytes(source)
                    result = subprocess.run(cmd, cwd=HERE, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b"")
                    self.assertIn(b"error:", result.stderr)

    def test_mixed_trace_reproduces_readme(self):
        jobs = read_trace(HERE / "examples/mixed.csv")
        expected = [(1, 87.256, 390.0, 0.0), (8, 142.864, 316.4, 80.3),
                    (2, 40.920, 516.5, 39.7)]
        report = sweep(jobs, [8, 2, 8], [0, 0], 100)
        self.assertEqual([(r["size"], r["p95_ms"], round(r["requests_per_s"], 1),
                           round(r["padding_pct"], 1)) for r in report["results"]], expected)
        self.assertEqual(report["best"]["size"], 2)
        strict = sweep(jobs, [8, 2], [0], 40)
        self.assertIsNone(strict["best"])
        self.assertEqual(strict["results"], report["results"])

    def test_request_lengths_reverse_the_preferred_cap(self):
        mixed = read_trace(HERE / "examples/mixed.csv")
        bursts = read_trace(HERE / "examples/bursts.csv")
        self.assertEqual([r.at_ms for r in mixed], [r.at_ms for r in bursts])
        for jobs, winner, other in ((mixed, 2, 8), (bursts, 8, 2)):
            report = sweep(jobs, [8, 2], [0], 100)
            self.assertEqual(report["best"]["size"], winner)
            p95 = {r["size"]: r["p95_ms"] for r in report["results"]}
            self.assertLess(p95[winner], p95[other])

    def test_tie_favors_smaller_cap_regardless_of_order(self):
        jobs = [Request(0, 1), Request(0, 1)]
        for caps in ([2, 4], [4, 2, 4]):
            self.assertEqual(sweep(jobs, caps, [0], 10)["best"]["size"], 2)

    def test_cli_multiple_caps_before_path(self):
        cmd = [sys.executable, "batch_window.py", "--size", "8,2", "examples/mixed.csv",
               "--wait", "5", "0", "--budget", "100", "--json"]
        report = json.loads(subprocess.check_output(cmd, cwd=HERE))
        self.assertEqual([(r["size"], r["wait_ms"]) for r in report["results"]],
                         [(1, 0), (8, 5), (8, 0), (2, 5), (2, 0)])
        self.assertEqual(report["best"]["size"], 2)

    def test_cli_marks_only_the_winning_row(self):
        cmd = [sys.executable, "batch_window.py", "examples/mixed.csv",
               "--size", "8,2", "--wait", "0", "--budget"]
        for budget, expected in [("100", ["2"]), ("40", [])]:
            text = subprocess.check_output([*cmd, budget], cwd=HERE, text=True)
            rows = [line.split() for line in text.splitlines() if line.startswith("*")]
            # The legend also starts with an asterisk.
            self.assertEqual([row[1] for row in rows if row[1].isdigit()], expected)

    def test_help_explains_wait_argument_order(self):
        cmd = [sys.executable, "batch_window.py", "--help"]
        text = subprocess.check_output(cmd, cwd=HERE, text=True)
        self.assertIn("put the trace path before --wait", " ".join(text.split()))

    def test_cli_rejects_bad_caps(self):
        for caps in ("2,", "2,0", "2,-1", "2,abc"):
            cmd = [sys.executable, "batch_window.py", "examples/mixed.csv", "--size", caps]
            result = subprocess.run(cmd, cwd=HERE, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"batch caps", result.stderr)

    def test_cli_report(self):
        command = [sys.executable, "batch_window.py", "examples/bursts.csv", "--json"]
        report = json.loads(subprocess.check_output(command, cwd=HERE))
        self.assertEqual(report["requests"], 80)
        self.assertEqual(report["best"]["wait_ms"], 0)
        self.assertEqual(report["best"]["p95_ms"], 5.112)

    def test_spacing_scales_offsets_from_nonzero_origin(self):
        jobs = [Request(11, 1), Request(12, 7), Request(13, 3), Request(13, 4), Request(17, 5)]
        original = jobs[:]
        self.assertEqual(scale_trace(jobs, Fraction(1)), original)
        for factor, arrivals in ((Fraction(1, 2), [11, 11, 12, 12, 14]),
                                 (Fraction(3, 2), [11, 12, 14, 14, 20]),
                                 (Fraction(2), [11, 13, 15, 15, 23])):
            with self.subTest(factor=factor):
                scaled = scale_trace(jobs, factor)
                self.assertEqual([r.at_ms for r in scaled], arrivals)
                self.assertEqual([r.tokens for r in scaled], [1, 7, 3, 4, 5])
        self.assertEqual(jobs, original)

    def test_spacing_sweep_reproduces_readme(self):
        cmd = [sys.executable, "batch_window.py", "examples/mixed.csv", "--size", "8,2",
               "--wait", "0", "1", "3", "5", "--budget", "100", "--json"]
        original = json.loads(subprocess.check_output(cmd, cwd=HERE))
        self.assertEqual(set(original), {"requests", "budget_ms", "results", "best"})
        report = json.loads(subprocess.check_output(
            [*cmd, "--spacing-scale", "1/4,1/2,1,2,4"], cwd=HERE))
        self.assertEqual(set(report), {"scenarios"})
        scenarios = report["scenarios"]
        self.assertEqual([s["spacing_scale"] for s in scenarios], ["1/4", "1/2", "1", "2", "4"])
        self.assertEqual({k: v for k, v in scenarios[2].items() if k != "spacing_scale"}, original)
        self.assertIsNone(scenarios[0]["best"])
        self.assertEqual([(s["best"]["size"], s["best"]["wait_ms"], s["best"]["p95_ms"],
                           round(s["best"]["requests_per_s"], 1)) for s in scenarios[1:]],
                         [(2, 0, 95.920, 516.5), (2, 0, 40.920, 516.5),
                          (8, 0, 9.680, 348.3), (1, 0, 7.648, 176.1)])
        policies = [(r["size"], r["wait_ms"]) for r in original["results"]]
        for scenario in scenarios:
            self.assertEqual((scenario["requests"], scenario["budget_ms"]), (80, 100))
            self.assertEqual([(r["size"], r["wait_ms"]) for r in scenario["results"]], policies)
        self.assertEqual([next(r["p95_ms"] for r in s["results"]
                               if (r["size"], r["wait_ms"]) == (2, 0)) for s in scenarios],
                         [122.920, 95.920, 40.920, 9.488, 8.144])

    def test_spacing_winners_can_depend_on_the_trace_ending(self):
        jobs = read_trace(HERE / "examples/mixed.csv")
        report = sweep(scale_trace(jobs, Fraction(2)), [8, 2], [0, 1, 3, 5], 100)
        cap_two = next(row for row in report["results"]
                       if (row["size"], row["wait_ms"]) == (2, 0))
        self.assertEqual(round(cap_two["requests_per_s"], 1), 345.6)
        sparse = sweep(scale_trace(jobs, Fraction(4)), [8, 2], [0, 1, 3, 5], 100)
        throughputs = {row["requests_per_s"] for row in sparse["results"] if row["wait_ms"] == 0}
        self.assertEqual(len(throughputs), 1)
        for length, factor, winner in ((78, 2, 2), (79, 4, 8)):
            with self.subTest(length=length, factor=factor):
                result = sweep(scale_trace(jobs[:length], Fraction(factor)),
                               [8, 2], [0, 1, 3, 5], 100)
                self.assertEqual((result["best"]["size"], result["best"]["wait_ms"]), (winner, 0))

    def test_spacing_scales_canonicalize_and_deduplicate_in_order(self):
        cmd = [sys.executable, "batch_window.py", "examples/mixed.csv", "--size", "8,2",
               "--wait", "0", "--budget", "100", "--spacing-scale", "2,1/2,0.5,2/4,2/1,1/4"]
        report = json.loads(subprocess.check_output([*cmd, "--json"], cwd=HERE))
        expected = ["2", "1/2", "1/4"]
        self.assertEqual([s["spacing_scale"] for s in report["scenarios"]], expected)
        output = subprocess.check_output(cmd, cwd=HERE, text=True)
        sections = output.strip().split("\n\n")
        self.assertEqual([s.splitlines()[0] for s in sections], [f"Spacing scale {f}" for f in expected])
        self.assertEqual([s.count("80 requests | simulated | p95 budget 100 ms") for s in sections],
                         [1, 1, 1])
        self.assertIn("No configuration met this latency budget.", sections[-1])

    def test_cli_rejects_bad_spacing_scales(self):
        cmd = [sys.executable, "batch_window.py", "examples/mixed.csv"]
        for factors in ("", "1,", "0", "-1/2", "1,0", "1/0", "nan", "inf", "two"):
            with self.subTest(factors=factors):
                result = subprocess.run([*cmd, f"--spacing-scale={factors}", "--json"],
                                        cwd=HERE, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"spacing scales", result.stderr)
        for args in (["--json"], []):
            result = subprocess.run([*cmd, "--spacing-scale", "1/2,2", "--wait", "0", "-1", *args],
                                    cwd=HERE, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"wait_ms nonnegative", result.stderr)


if __name__ == "__main__":
    unittest.main()
