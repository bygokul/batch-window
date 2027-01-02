# Batch Window

How long should an inference worker wait for a bigger batch? Replay the same arrivals with different batch sizes and wait times and see what happens to tail latency, throughput and wasted padding.

## Quickstart

Use Git and Python 3.10 or later. The simulator runs locally with the Python standard library. You don't need a model or GPU.

```sh
git clone https://github.com/bygokul/batch-window.git
cd batch-window
python3 batch_window.py examples/mixed.csv --size 8,2 --wait 0 --budget 100
```

Look for the star beside cap **2**. It has the highest throughput within the 100 ms p95 latency budget. Cap 8 misses the budget. The first row shows the one-request baseline.

## When smaller batches win

In this synthetic trace, one request in every eight is much longer than its neighbors. Every item in a batch gets padded to the length of its longest neighbor. Putting seven short requests beside a long one gets expensive.

| Policy on the mixed trace | p95 latency | Requests/s | Padding |
| --- | ---: | ---: | ---: |
| One at a time | 87.256 ms | 390.0 | 0.0% |
| Up to 8, no wait | 142.864 ms | 316.4 | 80.3% |
| Up to 2, no wait | 40.920 ms | 516.5 | 39.7% |

## When larger batches win

Keep the arrivals, batch caps and latency budget the same. Change only the request lengths.

```sh
python3 batch_window.py examples/bursts.csv --size 8,2 --wait 0 --budget 100
```

Now both caps meet the budget. Cap **8** has higher throughput and lower p95 latency (5.112 ms versus 6.920 ms for cap 2). Cap 8 uses more padding (18.2% versus 10.0%), but the worker starts 30 batches instead of 40. On this trace, the time saved starting fewer batches outweighs the cost of the extra padding.

These figures come from the simulator. They describe a deliberately simple cost model and say nothing about the speed of a particular GPU.

## Does cap 2 hold up on a longer mixed trace?

In the mixed trace, cap 2 meets the 100 ms p95 budget, but its queue grows at
the original arrival rate. Replay three copies of the ten bursts, keeping
the 12 ms spacing between burst starts across each join.

```sh
python3 - <<'PY'
from pathlib import Path
from batch_window import Request, print_report, read_trace, replay, sweep

trace = read_trace(Path("examples/mixed.csv"))
longer = [Request(r.at_ms + offset, r.tokens)
          for offset in (0, 120, 240) for r in trace]
# First ten bursts unchanged; later bursts start every 24 ms.
relieved = [Request(r.at_ms + 12 * max(0, i // 8 - 9), r.tokens)
            for i, r in enumerate(longer)]
for label, rows in (("short", trace), ("sustained", longer), ("relieved", relieved)):
    print(label)
    print_report(sweep(rows, size=[8, 2], waits=[0], budget=100))
    if label != "short":
        for cap in (2, 8):
            waits = [b.start_us - 1000 * r.at_ms
                     for b in replay(rows, cap, 0) for r in b.requests]
            print(f"Cap {cap} first-request waits (ms), bursts 10/14/30:",
                  [waits[8 * (n - 1)] / 1000 for n in (10, 14, 30)])
PY
```

| Simulated requests | Cap 2 throughput | Cap 2 p95 | Tested caps within budget |
| ---: | ---: | ---: | --- |
| 80 | 516.5 req/s | 40.920 ms | 1, 2 |
| 240 | 516.5 req/s | 106.664 ms | None |

With zero wait and cap 2, each eight-request burst takes four batches and 15.488 ms of
service. The worker falls another 3.488 ms behind every burst. Throughput
stays flat while requests wait longer. Before relying on a short replay,
check the same policy over a longer stretch of the same load.

Now keep the 240 requests, lengths, their order, caps, wait and cost the same,
but slow the arrivals after burst 10. With cap 2 and zero configured wait,
the first request of each burst waits this long for earlier work:

| Spacing after burst 10 | Burst 10 | Burst 14 | Burst 30 | Cap 2 p95 |
| --- | ---: | ---: | ---: | ---: |
| 12 ms (sustained) | 31.392 ms | 45.344 ms | 101.152 ms | 106.664 ms |
| 24 ms (relieved) | 31.392 ms | 0 ms | 0 ms | 36.904 ms |

With cap 2, the first request of burst 14 finds no earlier work waiting,
and another 16 bursts follow. Cap 8 instead falls further behind even at
24 ms spacing: its first-request wait grows from 115.136 ms at burst 10 to
166.656 ms at burst 30. Recovery and meeting p95 are different questions:
if more than 5% of all requests exceed the budget during overload, full-trace
p95 stays over budget even after the queue clears. Compare policies within
the same arrival schedule, not throughput across these two schedules.

## Keep the history when measuring a window

If you export a slice of a busy trace, a replay of that slice omits
any backlog carried into it. Every replay starts with an empty queue, so include
history starting at a known idle point when possible. Use
`--warmup-requests N` to replay the entire input but also report latency for
the rows **after** the first N requests.

For a file containing ten eight-request bursts of history followed by
twenty measured bursts:

```sh
python3 batch_window.py trace.csv --size 8,2 --wait 0 --budget 100 --warmup-requests 80
```

With the mixed example, construct three inputs with identical measured
arrivals and token counts. Replay the window alone, with ten preceding
bursts at 12 ms spacing, and with those preceding bursts spread 24 ms apart.

```sh
python3 - <<'PYCODE'
from pathlib import Path
from batch_window import Request, print_report, read_trace, sweep

trace = read_trace(Path("examples/mixed.csv"))
window = [Request(r.at_ms + offset, r.tokens)
          for offset in (240, 360) for r in trace]
dense = [Request(r.at_ms + 120, r.tokens) for r in trace]
slow = [Request(r.at_ms + 12 * (i // 8), r.tokens) for i, r in enumerate(trace)]
for label, rows, n in (("window alone", window, 0),
                       ("dense history", dense + window, 80),
                       ("slower history", slow + window, 80)):
    print(label)
    print_report(sweep(rows, size=[8, 2], waits=[0], budget=100, warmup_requests=n))
PYCODE
```

| Cap 2, zero wait | Window p95 | Window requests over 100 ms |
| --- | ---: | ---: |
| Window alone | 73.272 ms | 0 of 160 |
| Dense history | 108.152 ms | 28 of 160 |
| Slower history | 73.272 ms | 0 of 160 |

With the dense history, the worker finishes the preceding requests 34.880 ms
after the first measured arrival, and cap 2 stays overloaded. With the slower
history, cap 2 finishes before that arrival and matches the window-alone
latencies. This is a finite simulated trace; a cold-window pass does not
establish sustainable capacity.

The main table and star still use the **full trace**, as do the detailed
`--explain-p95` fields. The extra window table is advisory. For example,
with a 107 ms budget on the dense history input, cap 2's full-trace p95
(106.664 ms) qualifies even though the window p95 (108.152 ms) exceeds it.

`--warmup-requests` accepts a nonnegative integer smaller than the number of
rows. Zero reports the entire trace again. The boundary counts data rows in
arrival order, even inside a batch or between tied arrivals, and stays the
same under `--spacing-scale`. With `--json`, each report includes
`warmup_requests`, `window_requests` and a `window` object on each policy
(and the winning policy if any) with integer `p95_us` and
`requests_over_budget`. Compare `p95_us` to `1000 * budget_ms` for an
exact eligibility check in the window. Text displays milliseconds. Omitting
the flag leaves the existing output unchanged.

## How much does the assumed cost matter?

Repeat the quickstart with the same arrivals, token counts, policies and budget.
Keep the fixed cost at 2,000 microseconds per batch and change only the cost
per padded token.

```sh
python3 batch_window.py examples/mixed.csv --size 8,2 --wait 0 --budget 100 --cost-us 2000,1
python3 batch_window.py examples/mixed.csv --size 8,2 --wait 0 --budget 100 --cost-us 2000,6
```

| Assumed µs per padded token | Cap 2 p95 | Cap 8 p95 | Selected cap |
| ---: | ---: | ---: | --- |
| 1 | 7.496 ms | 6.488 ms | 8 |
| 3 (default) | 40.920 ms | 142.864 ms | 2 |
| 6 | 114.840 ms | 376.296 ms | None |

At 1 µs per padded token, cap 8 narrowly leads cap 2 on throughput
(680.9 vs 675.1 requests/s). At 6 µs, even the lowest p95 exceeds the
100 ms budget. Changing service time can also change which requests are
queued together, so the padding percentage can move.

`--cost-us BASE,PER_TOKEN` takes two positive integers in microseconds.
Every batch costs `BASE + PER_TOKEN × batch_size × longest_request_tokens`.
The same pair applies to the one-request baseline and every spacing scenario.
With this option, each JSON report includes `cost_us` with `per_batch` and
`per_padded_token`. Omit it to keep the original output. These are hypothetical
simulation inputs. They do not measure hardware.

## When arrival spacing changes the winner

Keep the request lengths, their order, the worker, the tested policies and the budget fixed. Only compress or stretch the time between arrivals in the mixed trace.

```sh
python3 batch_window.py examples/mixed.csv --size 8,2 --wait 0 1 3 5 --budget 100 --spacing-scale 1/4,1/2,1,2,4
```

With a 100 ms p95 budget, the simulator selects these policies on the 80-request trace:

| Arrival spacing | Cap 2, no wait p95 | Selected cap / wait | Selected p95 | Selected req/s |
| --- | ---: | ---: | ---: | ---: |
| 1/4 | 122.920 ms | None | — | — |
| 1/2 | 95.920 ms | 2 / 0 ms | 95.920 ms | 516.5 |
| 1 (original) | 40.920 ms | 2 / 0 ms | 40.920 ms | 516.5 |
| 2 | 9.488 ms | 8 / 0 ms | 9.680 ms | 348.3 |
| 4 | 8.144 ms | 1 / 0 ms | 7.648 ms | 176.1 |

Compressed arrivals increase the offered load: at 1/4 spacing even the lowest tested p95 exceeds the budget. Stretching the arrivals reduces queueing. At twice the original spacing, cap 8 narrowly beats cap 2 on throughput (348.3 versus 345.6 requests/s), even though cap 2 has lower p95. At four times the spacing, the three zero-wait policies have equal throughput; the baseline wins on p95.

Compare policies within each factor, not raw throughput across factors: slower arrivals can leave the same worker idle. These are results for this finite trace, not general rules for tuning batches. The final requests matter too: replay just the first 78 requests and cap 2 wins at twice the spacing by the lower-p95 tie-break. Replay the first 79 and cap 8 wins at four times the spacing.

The spacing factor is a positive number or fraction (e.g. `0.5` or `1/2`). The first arrival remains unchanged; each subsequent offset from that arrival is multiplied by the factor and rounded down to a whole millisecond. Smaller factors may create new arrival ties, which keep their original file order. The scaling is exact before rounding; it does not change token counts or service time. Each distinct factor is tested once, in the order given. Factor `1` reproduces the original trace.

The text output shows one table per factor. Add `--json` to get a `scenarios` array with each canonical `spacing_scale` string and the same fields as the default report (`requests`, `budget_ms`, `results`, `best`). Omitting `--spacing-scale` retains the original output format.

### One setting for several loads

Suppose the worker has to keep the same batch cap and wait as traffic changes.
Which settings meet a 7 ms p95 budget at **both** spacings? Check every row.
A star marks the highest throughput within budget at one spacing.

```sh
python3 batch_window.py examples/bursts.csv --size 2,8 --wait 1 4 --budget 7 \
  --spacing-scale 1/2,2 --explain-p95 --json | python3 -c '
import json, sys
scenarios = json.load(sys.stdin)["scenarios"]
passing = [
    {(r["size"], r["wait_ms"]) for r in s["results"]
     if r["p95_request"]["budget_margin_us"] >= 0}
    for s in scenarios
]
print(sorted(set.intersection(*passing)))
'
```

The result is `[(8, 1)]`. Only cap 8 with a 1 ms wait meets both targets.
Its simulated p95 is 6.040 ms at half spacing and 4.728 ms at double spacing.
It wins neither sweep. The half-spacing winner (8, 4) takes 7.440 ms at
double spacing. The double-spacing winner (2, 4) takes 40.280 ms at half spacing.

Change `--wait 1 4` to `--wait 4` and the same two stars remain, but the
result is `[]`. This check includes the one-at-a-time baseline and uses
full-trace latency. It covers only the spacings tested.

Try an intermediate load. Keep `--wait 4` and raise `--budget` to 8.
The result is now `[(8, 4)]`. Change `--spacing-scale 1/2,2` to
`--spacing-scale 1/2,1,2` and it becomes `[]`. At the original spacing,
cap 8 with a 4 ms wait takes 8.016 ms at p95.

## Inspect the request at p95

The table says which policies qualify, but not how an individual request reached
the budget. Add one flag to inspect the request at the nearest-rank p95:

```sh
python3 batch_window.py examples/mixed.csv --size 8,2 --wait 0 --budget 100 --explain-p95
```

For each policy (including those that miss the budget), the report shows the
request's position in the input data, its wait behind earlier batches, the
additional wait before its own batch starts, the batch's service time and the
signed remaining p95 budget. Same p95 counts the requests in that policy's
replay whose total latency exactly equals its p95, including the request shown.

| Cap | Request | Same p95 | Over budget | Max late | Earlier wait | Batch wait | Service | Margin | Batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 76 | 1 | 0 | 0.000 ms | 85.064 ms | 0.000 ms | 2.192 ms | +12.744 ms | 1 × 64 |
| 8 | 77 | 1 | 32 | 51.712 ms | 139.712 ms | 0.000 ms | 3.152 ms | -42.864 ms | 4 × 96 |
| 2 | 76 | 2 | 0 | 0.000 ms | 32.776 ms | 0.000 ms | 8.144 ms | +59.080 ms | 2 × 1024 |

The cap 8 observation waits longer behind earlier batches, even though its
own service is shorter than cap 2's. Cap 2's p95 request shares its batch
with a 1024-token request. The example describes **one request per policy**,
not independent p95s of queue and service time or a general diagnosis.

**Over budget** (`requests_over_budget` on each explained JSON result and
winner) counts requests whose latency strictly exceeds the budget. A miss
by one microsecond counts as much as a miss by a second. To meet a nearest-rank
p95 target, the number of misses must be at most the request count divided
by 20, rounded down.
Among qualifying policies, the simulator still ranks by throughput.

Try two waits that meet the same p95 target.

```sh
python3 batch_window.py examples/bursts.csv --size 9 --wait 12 14 --budget 17 --explain-p95
```

Both waits give a simulated p95 of 16.592 ms. With a 12 ms wait, all 80
requests finish within 17 ms of arrival. With a 14 ms wait, the last
partial batch starts 2 ms later and four requests exceed 17 ms. The
nearest-rank p95 is the 76th latency out of 80, so it misses those four.

**Max late** shows how far the slowest request exceeded the budget, or zero
if none did. The table uses milliseconds. Explained JSON results and the
winner use integer microseconds (`max_overrun_us`).

```sh
python3 batch_window.py examples/bursts.csv --size 10 --wait 13 14 --budget 17 --explain-p95
```

Both waits give a simulated p95 of 16.880 ms and four late requests.
The slowest requests wait 13 or 14 ms before 4.880 ms of service.
The 14 ms wait wins on throughput (678.7 vs 633.0 requests/s), but its
worst overrun is 1.880 ms versus 0.880 ms. This pair came from a search
over caps and waits. It illustrates a tradeoff without estimating how
often it occurs.

Equal total latencies can have different breakdowns. For example, replay
`0,1200` and `5,1000` under the one-at-a-time baseline: both requests take
5.600 ms. The first spends all of it in service; the second waits 0.600 ms
before 5.000 ms of service. Row 2 is shown with a count of 2. A count of 1
means the p95 latency is unique, not that the request is typical.

With `--json`, each result and the winning result (if any) include a
`p95_request` object. `position` is the 1-based data row, excluding the CSV
header; tied latencies are ordered by that position. `same_latency_count`
counts all requests matching p95 in exact integer microseconds, including
the selected request. `arrival_ms` reflects
the scenario's scaled arrival if applicable. `worker_wait_us` (the earlier
wait column) measures
time from arrival until preceding batches finish (zero if none are pending);
this interval is not a measurement of hardware utilization. `batch_wait_us`
measures any additional wait before this request's batch starts. Those two
waits and `service_us` sum to the reported p95 in microseconds. The object
also includes `batch_size`, `batch_max_tokens`, and `budget_margin_us`
(negative means over budget; zero qualifies). Budget eligibility uses exact
integer microseconds, even when displayed milliseconds round to the budget.
Without the flag, the report format is unchanged.

## Bring a trace

Use a UTF-8 CSV with integer arrival times in milliseconds and positive token counts. Order rows by arrival and preserve queue order within each millisecond. The simulator serves ties in file order. It rejects malformed quoting, such as an unclosed quote or a space after a closing quote.

### Keep the original order for tied arrivals

Suppose four requests entered the queue in this order. Save them as `ties.csv`.

```csv
at_ms,tokens
0,64
0,512
0,64
0,512
```

```sh
python3 batch_window.py ties.csv --size 2,4 --wait 0 --budget 10
```

Cap 4 wins at 8.144 ms p95. Both caps pad the short requests to 512 tokens. Cap 2 pays the 2 ms batch cost twice and misses the budget at 10.144 ms.

Swap the middle two rows, as a secondary sort by token count would, and rerun. Cap 2 now pairs equal lengths and wins at 7.456 ms. Cap 4 still takes 8.144 ms. The simulator replayed a different queue.

If the original order is unknown, try another plausible order for tied rows. A change in winner means this trace alone can't settle the choice.

### How the last request can change the winner

Save these three requests as `trace.csv` in the project directory.

```csv
at_ms,tokens
0,400
0,400
5,400
```

```sh
python3 batch_window.py trace.csv --size 2 --wait 1 --budget 10
```

Cap 2 gets the star. Change only the last row to `6,400` and rerun. Now the one-at-a-time baseline wins. Both settings still meet the budget. Their p95 values stay at 4.4 ms for cap 2 and 6.4 ms for the baseline. With just three requests, p95 is the maximum latency.

Throughput depends on when the worker finishes the whole trace. With cap 2, the last request waits 1 ms for a partner that never arrives. Cap 2 finishes at 9.2 ms on the first trace and 10.2 ms on the second. The baseline stays busy until 9.6 ms either way. Try `--wait 0 1` on both traces. Cap 2 with zero wait wins both.

### Compare more settings

```sh
python3 batch_window.py examples/bursts.csv --size 4 --wait 0 2 5 --budget 10 --json
python3 -m unittest -v
```

Use commas between batch caps and spaces between wait times. Each cap runs with each wait time. The table includes the one-at-a-time baseline and shows each distinct pair once, even when it misses the budget.

The star marks the highest throughput among the tested settings that meet your p95 budget. Ties favor lower p95, then a shorter wait, then a smaller cap. Selection uses exact integer microseconds, so rows that look tied after rounding may not be. When nothing qualifies, the JSON field `best` is null.

## What the clock measures

One FIFO worker starts when the batch fills or the oldest request reaches its deadline, whichever comes first. If the worker is busy, the clock keeps running. A zero wait still batches requests that are already queued.

By default a batch takes 2,000 microseconds plus 3 microseconds per padded token. All requests in it finish together. The p95 is the nearest-rank latency from arrival to completion. Throughput counts completed requests from the first arrival to the last completion, including idle time. A short trace can exaggerate end effects.

The model covers a single padded inference pass. It leaves out network time, streaming decode, KV caches and concurrent workers.
