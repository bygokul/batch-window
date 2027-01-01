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

Compare policies within each factor, not raw throughput across factors: slower arrivals can leave the same worker idle. These are results for this finite trace, not general rules for tuning batches. With compressed arrivals, a queue can grow over time, so p95 depends on trace length. The final requests matter too: replay just the first 78 requests and cap 2 wins at twice the spacing by the lower-p95 tie-break. Replay the first 79 and cap 8 wins at four times the spacing.

The spacing factor is a positive number or fraction (e.g. `0.5` or `1/2`). The first arrival remains unchanged; each subsequent offset from that arrival is multiplied by the factor and rounded down to a whole millisecond. Smaller factors may create new arrival ties, which keep their original file order. The scaling is exact before rounding; it does not change token counts or service time. Each distinct factor is tested once, in the order given. Factor `1` reproduces the original trace.

The text output shows one table per factor. Add `--json` to get a `scenarios` array with each canonical `spacing_scale` string and the same fields as the default report (`requests`, `budget_ms`, `results`, `best`). Omitting `--spacing-scale` retains the original output format.

## Bring a trace

Use a UTF-8 CSV with integer arrival times in milliseconds and positive token counts. Rows must be ordered by arrival. Ties keep file order. Malformed quoting, such as an unclosed quote or a space after a closing quote, is rejected.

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

The star marks the highest throughput among the tested settings that meet your p95 budget. Ties favor lower p95, then a shorter wait, then a smaller cap. When nothing qualifies, the JSON field `best` is null.

## What the clock measures

One FIFO worker starts when the batch fills or the oldest request reaches its deadline, whichever comes first. If the worker is busy, the clock keeps running. A zero wait still batches requests that are already queued.

A batch takes 2,000 microseconds plus 3 microseconds per padded token. All requests in it finish together. The p95 is the nearest-rank latency from arrival to completion. Throughput counts completed requests from the first arrival to the last completion, including idle time. A short trace can exaggerate end effects.

The model covers a single padded inference pass. It leaves out network time, streaming decode, KV caches and concurrent workers.
