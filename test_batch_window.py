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

    def test_tied_arrival_order_can_change_the_winner(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ties.csv")
            for lengths, p95, winner in [
                ([64, 512, 64, 512], 10.144, 4),
                ([64, 64, 512, 512], 7.456, 2),
            ]:
                with self.subTest(lengths=lengths):
                    path.write_text("at_ms,tokens\n" + "".join(f"0,{n}\n" for n in lengths))
                    trace = read_trace(path)
                    self.assertEqual([r.tokens for r in trace], lengths)
                    report = sweep(trace, [2, 4], [0], 10)
                    self.assertEqual(report["best"]["size"], winner)
                    self.assertEqual([r["p95_ms"] for r in report["results"]], [11.456, p95, 8.144])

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
            best = sweep(jobs, caps, [5, 0], 10)["best"]
            self.assertEqual((best["size"], best["wait_ms"]), (2, 0))

    def test_rank_uses_exact_elapsed_when_float_throughput_ties(self):
        jobs = [Request(*row) for row in [(0, 1), (0, 2000), (10**17, 1), (10**17, 1)]]
        report = sweep(jobs, 2, [0], 20)
        one, two = report["results"]
        self.assertEqual(one["requests_per_s"], two["requests_per_s"])
        self.assertEqual(replay(jobs, 1, 0)[-1].end_us - replay(jobs, 2, 0)[-1].end_us, 2000)
        self.assertEqual(report["best"]["size"], 2)
        # The faster policy misses a tighter budget.
        self.assertEqual(sweep(jobs, 2, [0], 12)["best"]["size"], 1)

    def test_rank_uses_exact_p95_when_float_p95_ties(self):
        jobs = [Request(*row) for row in [(0, 10**20), (0, 10**20), (10**18, 1)]]
        report = sweep(jobs, 2, [0], 10**18, explain_p95=True)
        one, two = report["results"]
        self.assertEqual(one["p95_ms"], two["p95_ms"])
        self.assertEqual(replay(jobs, 1, 0)[-1].end_us, replay(jobs, 2, 0)[-1].end_us)
        self.assertEqual(two["p95_request"]["budget_margin_us"]
                         - one["p95_request"]["budget_margin_us"], 2000)
        self.assertEqual(report["best"]["size"], 2)

    def test_tie_prefers_shorter_wait_over_smaller_cap(self):
        jobs = [Request(*row) for row in
                [(0, 1), (1, 1), (1, 1), (1, 1), (100, 400), (100, 400)]]
        best = sweep(jobs, [2, 4], [0, 5], 10)["best"]
        self.assertEqual((best["size"], best["wait_ms"]), (4, 0))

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

    def test_p95_request_explains_queue_and_service(self):
        jobs = [Request(0, 10), Request(0, 10), Request(1, 10), Request(5, 1000)]
        explained = sweep(jobs, 2, [8], 10, explain_p95=True)
        baseline, cap_two = explained["results"]
        self.assertEqual(baseline["p95_request"], {
            "position": 4, "arrival_ms": 5, "batch_size": 1, "batch_max_tokens": 1000,
            "worker_wait_us": 1090, "batch_wait_us": 0, "service_us": 5000,
            "budget_margin_us": 3910, "same_latency_count": 1,
        })
        self.assertEqual(cap_two["p95_request"], {
            "position": 3, "arrival_ms": 1, "batch_size": 2, "batch_max_tokens": 1000,
            "worker_wait_us": 1060, "batch_wait_us": 2940, "service_us": 8000,
            "budget_margin_us": -2000, "same_latency_count": 1,
        })
        self.assertEqual(explained["best"], baseline)
        for row in explained["results"]:
            detail = row["p95_request"]
            total = sum(detail[field] for field in
                        ("worker_wait_us", "batch_wait_us", "service_us"))
            self.assertEqual(total / 1000, row["p95_ms"])
            self.assertEqual(detail["budget_margin_us"], 10000 - total)

    def test_p95_request_uses_rank_not_maximum_and_breaks_ties_by_position(self):
        # Sorted latencies decrease in arrival order. Rank 19 of 20 is job 2.
        jobs = [Request(i * 10, 20 - i) for i in range(20)]
        detail = sweep(jobs, 1, [0], 3, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["arrival_ms"], detail["service_us"],
                          detail["same_latency_count"]), (2, 10, 2057, 1))
        self.assertEqual(sweep(jobs[:-1], 1, [0], 3, explain_p95=True)["best"]
                         ["p95_request"]["position"], 1)
        tied = [Request(i * 10, 100) for i in range(20)]
        detail = sweep(tied, 1, [0], 3, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["same_latency_count"]), (19, 20))
        detail = sweep(tied[:1], 1, [0], 3, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["same_latency_count"]), (1, 1))
        # The tied group starts partway up the ranking.
        jobs = [Request(i * 10, 200 if i == 0 else 100 if i in (2, 8, 14) else 10)
                for i in range(20)]
        detail = sweep(jobs, 1, [0], 3, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["same_latency_count"]), (15, 3))
        # Identical requests are still separate observations; rank 2 is job 2.
        jobs = [Request(0, 100)] * 2
        detail = sweep(jobs, 2, [0], 3, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["batch_size"], detail["service_us"],
                          detail["same_latency_count"]), (2, 2, 2600, 2))

    def test_p95_same_latency_count_includes_different_breakdowns(self):
        # Both rows tie in each policy, with different queue and service times.
        jobs = [Request(0, 1200), Request(5, 1000)]
        for budget in (10, 5):
            with self.subTest(budget=budget):
                report = sweep(jobs, 2, [1], budget, explain_p95=True)
                baseline, cap_two = report["results"]
                for row, p95, earlier_wait in ((baseline, 5.6, 600), (cap_two, 6.6, 1600)):
                    detail = row["p95_request"]
                    self.assertEqual((row["p95_ms"], detail["position"],
                                      detail["same_latency_count"]), (p95, 2, 2))
                    self.assertEqual((detail["worker_wait_us"], detail["batch_wait_us"],
                                      detail["service_us"]), (earlier_wait, 0, 5000))
                self.assertEqual(report["best"], baseline if budget == 10 else None)
        # In the baseline, row 1 has no wait and all 5600 us is service.
        first, second = replay(jobs, 1, 0)
        self.assertEqual((first.start_us, first.end_us, second.start_us, second.end_us),
                         (0, 5600, 5600, 10600))
        # Stretching the arrivals removes the tie; the first row is now p95.
        spaced = sweep(scale_trace(jobs, Fraction(2)), 2, [1], 10, explain_p95=True)
        for row in spaced["results"]:
            detail = row["p95_request"]
            self.assertEqual((detail["position"], detail["same_latency_count"]), (1, 1))

    def test_p95_same_latency_count_includes_rows_after_selected_rank(self):
        # Rank 38 of 40 lies inside a nine-request group, not at its end.
        jobs = [Request(i * 10, tokens) for i, tokens in
                enumerate([100] * 30 + [1000] * 9 + [1200])]
        detail = sweep(jobs, 1, [0], 10, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["same_latency_count"]), (38, 9))

    def test_p95_same_latency_count_uses_exact_integer_latencies(self):
        tokens = 10**18
        low = 2000 + 3 * tokens
        high = low + 3
        # Adjacent exact service times collapse to the same float in milliseconds.
        self.assertEqual(low / 1000, high / 1000)
        budget = low // 1000 + 1
        jobs = [Request(0, tokens), Request(budget, tokens + 1)]
        detail = sweep(jobs, 1, [0], budget, explain_p95=True)["best"]["p95_request"]
        self.assertEqual((detail["position"], detail["service_us"],
                          detail["same_latency_count"]), (2, high, 1))

    def test_p95_request_budget_margin_is_exact_at_boundary(self):
        for tokens, margin in ((999, 3), (1000, 0), (1001, -3)):
            with self.subTest(tokens=tokens):
                report = sweep([Request(0, tokens)], 1, [0], 5, explain_p95=True)
                self.assertEqual(report["results"][0]["p95_request"]["budget_margin_us"],
                                 margin)
                self.assertEqual(report["best"] is not None, margin >= 0)
        # Integer microseconds still distinguish one us when float ms rounds to budget.
        budget = 10**14
        jobs = [Request(0, 33333333333332667)]
        for explain in (False, True):
            report = sweep(jobs, 1, [0], budget, explain_p95=explain)
            self.assertIsNone(report["best"])
            if explain:
                self.assertEqual(report["results"][0]["p95_request"]["budget_margin_us"], -1)

    def test_over_budget_counts_strict_misses_even_when_p95_qualifies(self):
        for misses in (0, 1, 2, 20):
            with self.subTest(misses=misses):
                jobs = [Request(10 * i, 4001 if i < misses else 4000) for i in range(20)]
                report = sweep(jobs, 1, [0], 5, cost_us=(1000, 1), explain_p95=True)
                row = report["results"][0]
                self.assertEqual(row["requests_over_budget"], misses)
                self.assertEqual(row["max_overrun_us"], 1 if misses else 0)
                self.assertEqual(row["p95_request"]["budget_margin_us"], 0 if misses <= 1 else -1)
                self.assertEqual(report["best"], row if misses <= 1 else None)

    def test_faster_qualifying_policy_can_have_more_misses(self):
        jobs = [Request(0, 1)] + [Request(10 * i, 1) for i in range(19)]
        report = sweep(jobs, 2, [1], 3, cost_us=(1599, 1), explain_p95=True)
        baseline, paired = report["results"]
        self.assertEqual((baseline["requests_over_budget"], paired["requests_over_budget"]), (1, 0))
        self.assertEqual(report["best"], baseline)

    def test_same_p95_can_hide_different_miss_counts(self):
        command = [sys.executable, "batch_window.py", "examples/bursts.csv",
                   "--size", "9", "--wait", "12", "14", "--budget", "17", "--explain-p95"]
        report = json.loads(subprocess.check_output([*command, "--json"], cwd=HERE))
        self.assertEqual([(r["p95_ms"], r["requests_over_budget"])
                          for r in report["results"][1:]], [(16.592, 0), (16.592, 4)])
        output = subprocess.check_output(command, cwd=HERE, text=True)
        self.assertIn("over budget", output)
        self.assertIn("9 12ms 37 11 0 0.000 3.592", " ".join(output.split()))
        self.assertIn("9 14ms 64 11 4 1.304 2.592", " ".join(output.split()))

    def test_worst_miss_can_be_in_the_middle_of_a_qualifying_trace(self):
        tokens = [4000] * 60
        tokens[9], tokens[29], tokens[49] = 4001, 4750, 4001
        jobs = [Request(i * 10, n) for i, n in enumerate(tokens)]
        best = sweep(jobs, 1, [0], 5, cost_us=(1000, 1), explain_p95=True)["best"]
        self.assertEqual(best["p95_request"]["budget_margin_us"], 0)
        self.assertEqual(best["requests_over_budget"], 3)
        self.assertIs(type(best["max_overrun_us"]), int)
        self.assertEqual(best["max_overrun_us"], 750)

    def test_same_p95_and_miss_count_can_hide_a_larger_overrun(self):
        command = [sys.executable, "batch_window.py", "examples/bursts.csv",
                   "--size", "10", "--wait", "13", "14", "--explain-p95", "--budget"]
        for budget, expected in [("17", [(4, 880), (4, 1880)]), ("18", [(0, 0), (2, 880)])]:
            report = json.loads(subprocess.check_output([*command, budget, "--json"], cwd=HERE))
            rows = report["results"][1:]
            self.assertEqual([r["p95_ms"] for r in rows], [16.88, 16.88])
            self.assertEqual([(r["requests_over_budget"], r["max_overrun_us"]) for r in rows],
                             expected)
            self.assertEqual(report["best"], rows[1])
        output = subprocess.check_output([*command, "17"], cwd=HERE, text=True)
        self.assertIn("max late", output)
        self.assertIn("10 13ms 71 12 4 0.880", " ".join(output.split()))
        self.assertIn("10 14ms 72 14 4 1.880", " ".join(output.split()))

    def test_explained_maximum_can_exceed_float_range_even_when_p95_fits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "trace.csv")
            path.write_text("at_ms,tokens\n" + "".join(f"{i * 10},1\n" for i in range(19))
                            + f"190,{10**312}\n")
            output = subprocess.check_output(
                [sys.executable, "batch_window.py", str(path), "--size", "1", "--wait", "0",
                 "--budget", "5", "--explain-p95"], cwd=HERE, text=True)
            self.assertIn(f"{3 * 10**309 - 3}.000", output)

    def test_p95_request_idle_worker_waits_to_form_a_batch(self):
        # Both arrivals see an idle worker; the partial batch waits 5ms.
        jobs = [Request(0, 100), Request(9, 100)]
        report = sweep(jobs, 2, [5], 20, explain_p95=True)
        detail = report["results"][1]["p95_request"]
        self.assertEqual((detail["worker_wait_us"], detail["batch_wait_us"],
                          detail["service_us"]), (0, 5000, 2300))

    def test_p95_request_cli_spacing_and_default_report_compatibility(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "trace.csv")
            path.write_text("at_ms,tokens\n11,10\n11,10\n12,10\n16,1000\n")
            command = [sys.executable, "batch_window.py", str(path), "--size", "2",
                       "--wait", "8", "--budget", "10", "--json"]

            def without_details(report):
                def plain(row):
                    return {k: v for k, v in row.items()
                            if k not in ("p95_request", "requests_over_budget", "max_overrun_us")}

                return {**report, "results": [plain(row) for row in report["results"]],
                        "best": plain(report["best"]) if report["best"] else None}

            for spacing in ([], ["--spacing-scale", "1/2,1,2"]):
                with self.subTest(spacing=spacing):
                    original = json.loads(subprocess.check_output([*command, *spacing], cwd=HERE))
                    explained = json.loads(subprocess.check_output(
                        [*command, *spacing, "--explain-p95"], cwd=HERE))
                    if spacing:
                        scenarios = explained["scenarios"]
                        self.assertEqual([s["results"][1]["requests_over_budget"]
                                          for s in scenarios], [1, 1, 1])
                        self.assertEqual([s["results"][1]["max_overrun_us"]
                                          for s in scenarios], [60, 2000, 6000])
                        self.assertEqual([without_details(s) for s in scenarios],
                                         original["scenarios"])
                        self.assertEqual([s["results"][1]["p95_request"] for s in scenarios], [
                            {"position": 3, "arrival_ms": 11, "batch_size": 2,
                             "batch_max_tokens": 1000, "worker_wait_us": 2060,
                             "batch_wait_us": 0, "service_us": 8000, "budget_margin_us": -60, "same_latency_count": 1},
                            {"position": 3, "arrival_ms": 12, "batch_size": 2,
                             "batch_max_tokens": 1000, "worker_wait_us": 1060,
                             "batch_wait_us": 2940, "service_us": 8000, "budget_margin_us": -2000, "same_latency_count": 1},
                            {"position": 3, "arrival_ms": 13, "batch_size": 2,
                             "batch_max_tokens": 1000, "worker_wait_us": 60,
                             "batch_wait_us": 7940, "service_us": 8000, "budget_margin_us": -6000, "same_latency_count": 1},
                        ])
                    else:
                        self.assertEqual(without_details(explained), original)

    def test_p95_request_cli_text_and_invalid_options(self):
        command = [sys.executable, "batch_window.py", "examples/mixed.csv",
                   "--size", "8,2", "--wait", "0", "--budget"]
        for budget, winner, margin in (("100", ["2"], "+59.080"), ("40", [], "-0.920")):
            with self.subTest(budget=budget):
                output = subprocess.check_output(
                    [*command, budget, "--explain-p95"], cwd=HERE, text=True)
                rows = [line.split() for line in output.splitlines() if line.startswith("*")]
                self.assertEqual([row[1] for row in rows if row[1].isdigit()], winner)
                self.assertEqual("No configuration met this latency budget." in output,
                                 not winner)
                self.assertIn("p95 request", output.lower())
                self.assertIn("same p95 counts exact latency matches, including shown request",
                              output)
                misses, large_misses = (0, 32) if budget == "100" else (7, 64)
                late, large_late = ("0.000", "51.712") if budget == "100" else ("3.880", "111.712")
                self.assertIn(f"2 0ms 76 2 {misses} {late} 32.776 0.000 8.144 {margin} 2 x 1024 tokens",
                              " ".join(output.split()))
                self.assertIn(f"8 0ms 77 1 {large_misses} {large_late} 139.712 0.000 3.152",
                              " ".join(output.split()))
        for options in (["--size", "0"], ["--wait", "-1"], ["--spacing-scale", "0"]):
            original = subprocess.run(
                [*command, "100", *options, "--json"], cwd=HERE, capture_output=True)
            explained = subprocess.run(
                [*command, "100", *options, "--json", "--explain-p95"], cwd=HERE,
                capture_output=True)
            self.assertEqual((original.returncode, explained.returncode), (2, 2))
            self.assertEqual(explained.stdout, b"")
            self.assertEqual(original.stderr.splitlines()[-1], explained.stderr.splitlines()[-1])
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder, "trace.csv")
            for data in ("at_ms,tokens\n", "at_ms,tokens\n0,bad\n"):
                trace.write_text(data)
                cmd = [sys.executable, "batch_window.py", str(trace), "--json"]
                original = subprocess.run(cmd, cwd=HERE, capture_output=True)
                explained = subprocess.run([*cmd, "--explain-p95"], cwd=HERE, capture_output=True)
                self.assertEqual((original.returncode, explained.returncode), (2, 2))
                self.assertEqual((original.stdout, explained.stdout), (b"", b""))
                self.assertEqual(original.stderr.splitlines()[-1], explained.stderr.splitlines()[-1])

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


class CostModelTests(unittest.TestCase):
    JOBS = [Request(0, 100), Request(1, 50)]

    def cli(self, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp, "two.csv")
            trace.write_text("at_ms,tokens\n0,100\n1,50\n")
            return subprocess.run([sys.executable, HERE / "batch_window.py", trace, "--size=2",
                                   "--wait=1", "--budget=4", *flags], capture_output=True, text=True)

    def test_manual_oracle_and_break_even(self):
        for size, wait, spans in ((1, 0, [(0, 1100), (1100, 1700)]), (2, 1, [(1000, 3100)])):
            batches = replay(self.JOBS, size, wait, cost_us=(100, 10))
            self.assertEqual([(b.start_us, b.end_us) for b in batches], spans)
        self.assertEqual(measure(self.JOBS, 2, 1, cost_us=(100, 10)).p95_ms, 3.1)
        for cost, cap in ((None, 2), ((100, 10), 1), ((1150, 3), 1), ((1151, 3), 2)):
            with self.subTest(cost=cost):
                self.assertEqual(sweep(self.JOBS, 2, [1], 4, cost_us=cost)["best"]["size"], cap)

    def test_model_reported_only_when_selected(self):
        plain = sweep(self.JOBS, 2, [1], 4)
        self.assertEqual(list(plain), ["requests", "budget_ms", "results", "best"])
        chosen = sweep(self.JOBS, 2, [1], 4, cost_us=(2000, 3))
        self.assertEqual(chosen.pop("cost_us"), {"per_batch": 2000, "per_padded_token": 3})
        self.assertEqual(chosen, plain)

    def test_cli_applies_and_labels_every_scenario(self):
        flags = ("--cost-us=100,10", "--spacing-scale=1,2")
        self.assertEqual(self.cli(*flags).stdout.count("100 us per batch + 10 us per padded token"), 2)
        got = json.loads(self.cli(*flags, "--json").stdout)["scenarios"]
        self.assertEqual([s["cost_us"] for s in got], [{"per_batch": 100, "per_padded_token": 10}] * 2)
        self.assertEqual([[r["p95_ms"] for r in s["results"]] for s in got], [[1.1, 3.1], [1.1, 2.1]])

    def test_cost_changes_existing_trace_winner_and_budget_margin(self):
        trace = read_trace(HERE / "examples/mixed.csv")
        cheap = sweep(trace, [8, 2], [0], 100, cost_us=(2000, 1), explain_p95=True)
        self.assertEqual(cheap["best"]["size"], 8)
        self.assertEqual(cheap["best"]["p95_request"]["budget_margin_us"], 93512)
        expensive = sweep(trace, [8, 2], [0], 100, cost_us=(2000, 6))
        self.assertIsNone(expensive["best"])

    def test_programmatic_costs_require_positive_integer_microseconds(self):
        for cost in ((True, 3), (1, 1.5), (0, 1), (3, -1)):
            with self.subTest(cost=cost), self.assertRaisesRegex(ValueError, "positive integers"):
                replay(self.JOBS, 2, 1, cost_us=cost)

    def test_bad_cost_exits_2(self):
        for bad in ("", "100", "1,2,3", "a,3", "1.5,3", "0,3", "100,0", "-1,3", "9" * 400 + ",3"):
            with self.subTest(bad=bad[:9]):
                done = self.cli("--cost-us=" + bad)
                self.assertEqual((done.returncode, done.stdout), (2, ""))
                self.assertIn("error:", done.stderr)
                self.assertNotIn("Traceback", done.stderr)


class WarmupTests(unittest.TestCase):
    @staticmethod
    def row(report, cap, wait):
        return next(r for r in report["results"] if (r["size"], r["wait_ms"]) == (cap, wait))

    def test_suffix_slices_arrival_order_before_sorting(self):
        trace = [Request(0, 1000), Request(100, 1)]
        report = sweep(trace, 1, [0], 4, warmup_requests=1)
        self.assertEqual((report["warmup_requests"], report["window_requests"]), (1, 1))
        self.assertEqual(report["results"][0]["window"],
                         {"p95_us": 2003, "requests_over_budget": 0})
        self.assertIsNone(report["best"])  # Full trace still fails.

    def test_split_batch_retains_prefix_and_inclusive_budget(self):
        trace = [Request(0, 100), Request(0, 1), Request(100, 1)]
        report = sweep(trace, 2, [5], 103, cost_us=(1000, 1000), warmup_requests=1,
                       explain_p95=True)
        row = self.row(report, 2, 5)
        self.assertEqual(row["window"], {"p95_us": 201000, "requests_over_budget": 1})
        self.assertEqual(row["p95_request"]["position"], 2)
        self.assertEqual(row["requests_over_budget"], 2)

    def test_window_does_not_change_full_trace_selection(self):
        trace = [Request(0, 200), Request(300, 1)]
        old = sweep(trace, 1, [0], 100, cost_us=(1000, 1000))
        new = sweep(trace, 1, [0], 100, cost_us=(1000, 1000), warmup_requests=1)
        self.assertIsNone(new["best"])
        self.assertEqual(new["results"][0]["window"], {"p95_us": 2000, "requests_over_budget": 0})
        new.pop("warmup_requests")
        new.pop("window_requests")
        new["results"][0].pop("window")
        self.assertEqual(old, new)

    def test_full_trace_can_qualify_when_window_fails(self):
        trace = [Request(i * 10, 1) for i in range(19)] + [Request(190, 4001)]
        report = sweep(trace, 1, [0], 5, cost_us=(1000, 1), warmup_requests=19)
        self.assertEqual(report["best"]["p95_ms"], 1.001)
        self.assertEqual(report["best"]["window"], {"p95_us": 5001, "requests_over_budget": 1})

    def test_nearest_rank_and_explicit_zero(self):
        trace = [Request(i * 10, 4000) for i in range(20)] + [Request(200, 4001)]
        for warmup, want in ((0, 5000), (1, 5000), (2, 5001), (20, 5001)):
            with self.subTest(warmup=warmup):
                report = sweep(trace, 1, [0], 5, cost_us=(1000, 1),
                               warmup_requests=warmup, explain_p95=True)
                row = report["results"][0]
                self.assertEqual(row["window"], {"p95_us": want, "requests_over_budget": 1})
                self.assertEqual(row["p95_ms"], 5.0)
                self.assertEqual(report["best"]["window"], row["window"])
        report = sweep([Request(0, 1), Request(0, 1)], 1, [0], 3, warmup_requests=1)
        self.assertEqual(report["results"][0]["window"], {"p95_us": 4006, "requests_over_budget": 1})

    def test_window_integer_p95_preserves_budget_boundary(self):
        budget = 10**14
        trace = [Request(0, 1), Request(1, budget * 1000)]
        report = sweep(trace, 1, [0], budget, cost_us=(1, 1), warmup_requests=1)
        self.assertEqual(report["results"][0]["window"],
                         {"p95_us": budget * 1000 + 1, "requests_over_budget": 1})

    def test_invalid_warmup_count(self):
        trace = [Request(0, 1), Request(1, 1)]
        for count in (-1, 2, 3, True, 1.0, "1"):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "warmup"):
                sweep(trace, 1, [0], 100, warmup_requests=count)
        with self.assertRaisesRegex(ValueError, "warmup"):
            sweep([], 1, [0], 100, warmup_requests=0)

    def test_cli_window_spacing_cost_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.csv"
            path.write_text("at_ms,tokens\n0,1\n1,1\n", encoding="utf-8")
            cmd = [sys.executable, str(HERE / "batch_window.py"), str(path),
                   "--size", "2", "--wait", "1", "--budget", "3"]
            def run(*flags):
                return subprocess.run([*cmd, *flags], text=True, capture_output=True)

            result = run("--spacing-scale", "1,2", "--cost-us", "1000,1", "--warmup-requests", "1",
                         "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            scenarios = json.loads(result.stdout)["scenarios"]
            self.assertEqual([s["window_requests"] for s in scenarios], [1, 1])
            self.assertEqual([self.row(s, 2, 1)["window"]["p95_us"] for s in scenarios],
                             [1002, 2001])
            text = run("--warmup-requests", "1", "--explain-p95")
            self.assertEqual(text.returncode, 0, text.stderr)
            self.assertIn("does not affect *", text.stdout)
            window_text = text.stdout.split("After 1 warmup requests", 1)[1].split("p95 request", 1)[0]
            self.assertIn("    1     0ms     3.006            1", window_text)
            for bad in ("-1", "2", "3", "1.0", "true"):
                with self.subTest(bad=bad):
                    invalid = run("--warmup-requests", bad)
                    self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
                    self.assertIn("error:", invalid.stderr)
                    self.assertNotIn("Traceback", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
