"""Replay a request trace on a single, simulated inference worker."""
from __future__ import annotations

import argparse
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


def replay(trace: list[Request], size: int, wait_ms: int) -> list[Batch]:
    """FIFO with a timer measured from the oldest unserved arrival."""
    if size < 1 or wait_ms < 0:
        raise ValueError("size must be positive and wait_ms nonnegative")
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
        free_us = start + 2000 + 3 * padded_tokens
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


def measure(trace: list[Request], size: int, wait_ms: int) -> Result:
    if not trace:
        raise ValueError("a measurement needs at least one request")
    batches = replay(trace, size, wait_ms)
    latency = sorted(b.end_us - r.at_ms * 1000 for b in batches for r in b.requests)
    p95 = latency[(95 * len(latency) - 1) // 100]
    elapsed = batches[-1].end_us - 1000 * trace[0].at_ms
    used = sum(r.tokens for r in trace)
    padded = sum(len(b.requests) * max(r.tokens for r in b.requests) for b in batches)
    return Result(size, wait_ms, len(batches), p95 / 1000,
                  1_000_000 * len(trace) / elapsed, 100 * (padded - used) / padded)


def sweep(trace: list[Request], size: int | list[int], waits: list[int], budget: int) -> dict:
    sizes = [size] if isinstance(size, int) else size
    policies = [(1, 0)] + [(n, w) for n in sizes for w in waits]
    results = [measure(trace, n, w) for n, w in dict.fromkeys(policies)]
    eligible = [r for r in results if r.p95_ms <= budget]
    best = max(eligible, key=lambda r: (r.requests_per_s, -r.p95_ms, -r.wait_ms, -r.size),
               default=None)
    return {"requests": len(trace), "budget_ms": budget,
            "results": [asdict(r) for r in results],
            "best": asdict(best) if best else None}


def scale_trace(trace: list[Request], factor: Fraction) -> list[Request]:
    """Scale offsets from the first arrival, rounding down to whole milliseconds."""
    if factor <= 0:
        raise ValueError("spacing scale must be positive")
    if not trace:
        return []
    origin = trace[0].at_ms
    return [Request(origin + (r.at_ms - origin) * factor.numerator // factor.denominator,
                    r.tokens) for r in trace]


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
    print("  cap   wait  batches   p95 ms    req/s   padding")
    for r in report["results"]:
        mark = "*" if r == report["best"] else " "
        print(f"{mark}{r['size']:4} {r['wait_ms']:5}ms {r['batches']:6} "
              f"{r['p95_ms']:9.3f} {r['requests_per_s']:8.1f} {r['padding_pct']:8.1f}%")
    print("* highest throughput within budget" if report["best"]
          else "No configuration met this latency budget.")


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
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("budget must be positive")
    try:
        trace = read_trace(args.trace)
        if args.spacing_scale is None:
            report = sweep(trace, args.size, args.wait, args.budget)
        else:
            report = {"scenarios": [
                {"spacing_scale": str(factor),
                 **sweep(scale_trace(trace, factor), args.size, args.wait, args.budget)}
                for factor in args.spacing_scale
            ]}
    except (OSError, ValueError, csv.Error) as exc:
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
