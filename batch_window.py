"""Replay a request trace on a single, simulated inference worker."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
from pathlib import Path


@dataclass(frozen=True)
class Request:
    at_ms: int
    tokens: int


@dataclass(frozen=True)
class Batch:
    start_us: int
    end_us: int
    requests: tuple[Request, ...]


def read_trace(path: Path) -> list[Request]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["at_ms", "tokens"]:
            raise ValueError("expected a CSV header of at_ms,tokens")
        trace = []
        for n, row in enumerate(rows, 2):
            try:
                arrival, tokens = map(int, row)
            except ValueError as exc:
                raise ValueError(f"line {n}: expected two integers") from exc
            if arrival < 0 or tokens < 1:
                raise ValueError(f"line {n}: invalid arrival or token count")
            if trace and arrival < trace[-1].at_ms:
                raise ValueError(f"line {n}: arrivals must be ordered")
            trace.append(Request(arrival, tokens))
        if not trace:
            raise ValueError("the trace has no requests")
        return trace


def replay(trace: list[Request], size: int, wait_ms: int,
           *, cost_us: tuple[int, int] | None = None) -> list[Batch]:
    """FIFO with a timer measured from the oldest unserved arrival."""
    if size < 1 or wait_ms < 0:
        raise ValueError("size must be positive and wait_ms nonnegative")
    base_us, token_us = (2000, 3) if cost_us is None else cost_us
    if type(base_us) is not int or type(token_us) is not int or min(base_us, token_us) < 1:
        raise ValueError("service costs must be positive integers")
    batches = []
    free_us = 0
    first = 0
    while first < len(trace):
        deadline = trace[first].at_ms + wait_ms
        limit = min(first + size, len(trace))
        # A full batch can launch early. Don't peek at the end of the
        # trace to flush a partial batch: a live worker wouldn't know.
        if limit - first == size:
            deadline = min(deadline, trace[limit - 1].at_ms)
        start = max(free_us, 1000 * deadline)
        end = first + 1
        while end < limit and trace[end].at_ms * 1000 <= start:
            end += 1
        members = tuple(trace[first:end])
        padded_tokens = len(members) * max(r.tokens for r in members)
        free_us = start + base_us + token_us * padded_tokens
        batches.append(Batch(start, free_us, members))
        first = end
    return batches


@dataclass(frozen=True)
class Result:
    size: int
    wait_ms: int
    batches: int
    p95_ms: float
    requests_per_s: float
    padding_pct: float


def _p95_request(batches: list[Batch], latency_us: int, tie_offset: int) -> dict:
    """Locate the selected latency's tie occurrence in FIFO order."""
    position = previous_end = 0
    for batch in batches:
        for request in batch.requests:
            position += 1
            arrival = 1000 * request.at_ms
            if batch.end_us - arrival != latency_us:
                continue
            if tie_offset:
                tie_offset -= 1
                continue
            return {
                "position": position, "arrival_ms": request.at_ms,
                "batch_size": len(batch.requests),
                "batch_max_tokens": max(r.tokens for r in batch.requests),
                "worker_wait_us": max(0, previous_end - arrival),
                "batch_wait_us": batch.start_us - max(previous_end, arrival),
                "service_us": batch.end_us - batch.start_us,
            }
        previous_end = batch.end_us
    raise AssertionError("p95 request not found in replay")


def _measure(trace: list[Request], size: int, wait_ms: int,
             *, budget_us: int | None = None, explain_p95: bool = False,
             warmup_requests: int | None = None,
             cost_us: tuple[int, int] | None = None) -> tuple[Result, int, int, dict]:
    if not trace:
        raise ValueError("a measurement needs at least one request")
    batches = replay(trace, size, wait_ms, cost_us=cost_us)
    latency = [b.end_us - r.at_ms * 1000 for b in batches for r in b.requests]
    details = {}
    if warmup_requests is not None:
        assert budget_us is not None
        # Slice in FIFO row order, even if the split falls inside a batch.
        window = sorted(latency[warmup_requests:])
        window_rank = (95 * len(window) - 1) // 100
        details["window"] = {
            "p95_us": window[window_rank],
            "requests_over_budget": len(window) - bisect_right(window, budget_us),
        }
    latency.sort()
    rank = (95 * len(latency) - 1) // 100
    p95 = latency[rank]
    if explain_p95:
        assert budget_us is not None
        example = _p95_request(batches, p95, rank - latency.index(p95))
        example["same_latency_count"] = latency.count(p95)
        example["budget_margin_us"] = budget_us - p95
        details["p95_request"] = example
        details["requests_over_budget"] = len(latency) - bisect_right(latency, budget_us)
        details["max_overrun_us"] = max(0, latency[-1] - budget_us)
    elapsed = batches[-1].end_us - 1000 * trace[0].at_ms
    used = sum(r.tokens for r in trace)
    padded = sum(len(b.requests) * max(r.tokens for r in b.requests) for b in batches)
    return (Result(size, wait_ms, len(batches), p95 / 1000,
                   1_000_000 * len(trace) / elapsed, 100 * (padded - used) / padded),
            elapsed, p95, details)


def measure(trace: list[Request], size: int, wait_ms: int,
            *, cost_us: tuple[int, int] | None = None) -> Result:
    return _measure(trace, size, wait_ms, cost_us=cost_us)[0]


def sweep(trace: list[Request], size: int | list[int], waits: list[int], budget: int,
          *, explain_p95: bool = False, cost_us: tuple[int, int] | None = None,
          warmup_requests: int | None = None) -> dict:
    if warmup_requests is not None and (
            type(warmup_requests) is not int or not 0 <= warmup_requests < len(trace)):
        raise ValueError("warmup requests must be a nonnegative integer less than trace length")
    sizes = [size] if isinstance(size, int) else size
    policies = [(1, 0)] + [(n, w) for n in sizes for w in waits]
    rows = []
    eligible = []
    budget_us = 1000 * budget
    for n, w in dict.fromkeys(policies):
        result, elapsed_us, p95_us, details = _measure(
            trace, n, w, budget_us=budget_us, explain_p95=explain_p95,
            warmup_requests=warmup_requests, cost_us=cost_us)
        row = {**asdict(result), **details}
        rows.append(row)
        if p95_us <= budget_us:
            eligible.append(((elapsed_us, p95_us, w, n), row))
    # Every policy completes the same requests. Least elapsed is highest throughput.
    best = min(eligible, key=lambda item: item[0])[1] if eligible else None
    report = {"requests": len(trace), "budget_ms": budget, "results": rows,
              "best": dict(best) if best else None}
    if warmup_requests is not None:
        report["warmup_requests"] = warmup_requests
        report["window_requests"] = len(trace) - warmup_requests
    if cost_us is not None:
        report["cost_us"] = {"per_batch": cost_us[0], "per_padded_token": cost_us[1]}
    return report


def scale_trace(trace: list[Request], factor: Fraction) -> list[Request]:
    """Scale offsets from the first arrival, rounding down to whole milliseconds."""
    if factor <= 0:
        raise ValueError("spacing scale must be positive")
    if not trace:
        return []
    origin = trace[0].at_ms
    return [Request(origin + (r.at_ms - origin) * factor.numerator // factor.denominator,
                    r.tokens) for r in trace]


def parse_cost_us(value: str) -> tuple[int, int]:
    try:
        base, per_token = map(int, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected two integer costs such as 2000,3") from exc
    return base, per_token


def parse_sizes(value: str) -> list[int]:
    try:
        sizes = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected batch caps such as 2,4,8") from exc
    if min(sizes) < 1:
        raise argparse.ArgumentTypeError("batch caps must be positive")
    return sizes


def parse_spacing_scales(value: str) -> list[Fraction]:
    try:
        factors = [Fraction(part) for part in value.split(",")]
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("expected spacing scales such as 1/2,1,2") from exc
    if any(factor <= 0 for factor in factors):
        raise argparse.ArgumentTypeError("spacing scales must be positive")
    return list(dict.fromkeys(factors))


def print_report(report: dict) -> None:
    print(f"{report['requests']} requests | simulated | p95 budget {report['budget_ms']} ms")
    if "cost_us" in report:
        print("hypothetical service cost: {per_batch} us per batch + "
              "{per_padded_token} us per padded token".format(**report["cost_us"]))
    print("  cap   wait  batches   p95 ms    req/s   padding")
    for r in report["results"]:
        mark = "*" if r == report["best"] else " "
        print(f"{mark}{r['size']:4} {r['wait_ms']:5}ms {r['batches']:6} "
              f"{r['p95_ms']:9.3f} {r['requests_per_s']:8.1f} {r['padding_pct']:8.1f}%")
    print("* highest throughput within budget" if report["best"]
          else "No configuration met this latency budget.")
    if "warmup_requests" in report:
        print(f"\nAfter {report['warmup_requests']} warmup requests "
              f"({report['window_requests']} measured; does not affect * or full-trace results)")
        print("  cap   wait    p95 ms  over budget")
        for r in report["results"]:
            window = r["window"]
            ms, us = divmod(window["p95_us"], 1000)
            print(f"{r['size']:5} {r['wait_ms']:5}ms {ms:5}.{us:03} "
                  f"{window['requests_over_budget']:12}")
    if "p95_request" in report["results"][0]:
        print("\np95 request per policy (times in ms; same p95 counts exact latency "
              "matches, including shown request.)")
        print("Over budget counts late requests. Max late is the largest overrun across all requests (ms).")
        print("  cap   wait  request  same p95  over budget  max late  earlier wait  batch wait   service    margin  batch")
        for r in report["results"]:
            p = r["p95_request"]
            ms, us = divmod(r["max_overrun_us"], 1000)
            print(f"{r['size']:5} {r['wait_ms']:5}ms {p['position']:7} {p['same_latency_count']:9} "
                  f"{r['requests_over_budget']:12} {ms:5}.{us:03} "
                  f"{p['worker_wait_us']/1000:13.3f} {p['batch_wait_us']/1000:11.3f} "
                  f"{p['service_us']/1000:9.3f} {p['budget_margin_us']/1000:+9.3f}  "
                  f"{p['batch_size']} x {p['batch_max_tokens']} tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--size", type=parse_sizes, default=[8], metavar="N[,N...]",
                        help="batch caps to compare, e.g. 2,4,8 (default: 8)")
    parser.add_argument("--wait", type=int, nargs="+", default=[0, 1, 2, 4, 8],
                        help="wait times in ms (put the trace path before --wait)")
    parser.add_argument("--budget", type=int, default=20, help="p95 target in ms")
    parser.add_argument("--spacing-scale", type=parse_spacing_scales, metavar="F[,F...]",
                        help="arrival-spacing multipliers, e.g. 1/2,1,2 (>1 stretches arrivals)")
    parser.add_argument("--cost-us", type=parse_cost_us, metavar="BASE,PER_TOKEN",
                        help="assumed positive integer microseconds per batch and per padded token")
    parser.add_argument("--explain-p95", action="store_true",
                        help="show the p95 request, count over budget and maximum overrun per policy")
    parser.add_argument("--warmup-requests", type=int, metavar="N",
                        help="also report latency after the first N requests (replay all requests)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("budget must be positive")
    try:
        trace = read_trace(args.trace)

        def run(requests: list[Request]) -> dict:
            return sweep(requests, args.size, args.wait, args.budget,
                         explain_p95=args.explain_p95, cost_us=args.cost_us,
                         warmup_requests=args.warmup_requests)

        if args.spacing_scale is None:
            report = run(trace)
        else:
            report = {"scenarios": [
                {"spacing_scale": str(factor),
                 **run(scale_trace(trace, factor))}
                for factor in args.spacing_scale
            ]}
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
        return
    if args.spacing_scale is None:
        print_report(report)
    else:
        for i, scenario in enumerate(report["scenarios"]):
            if i:
                print()
            print(f"Spacing scale {scenario['spacing_scale']}")
            print_report(scenario)


if __name__ == "__main__":
    main()
