# Batch Window

How long should an inference worker wait for a bigger batch? Replay the same arrivals with different batch sizes and wait times and see what happens to tail latency, throughput and wasted padding.

Try two batch caps on the same trace. In each run the worker can start immediately. Which one can keep p95 latency under 100 ms?

```sh
python3 batch_window.py examples/mixed.csv --size 8,2 --wait 0 --budget 100
```

Python 3.10 or later is enough. No packages, models or GPU required.

## When smaller batches win

In this synthetic trace, one request in every eight is much longer than its neighbors. Every item in a batch gets padded to the length of its longest neighbor. Putting seven short requests beside a long one gets expensive.

| Policy on the mixed trace | p95 latency | Requests/s | Padding |
| --- | ---: | ---: | ---: |
| One at a time | 87.256 ms | 390.0 | 0.0% |
| Up to 8, no wait | 142.864 ms | 316.4 | 80.3% |
| Up to 2, no wait | 40.920 ms | 516.5 | 39.7% |

Try the same command with `examples/bursts.csv`. The arrival times are identical. Only the lengths change.

These figures come from the simulator. They describe a deliberately simple cost model and say nothing about the speed of a particular GPU.

## Bring a trace

Use a CSV with integer arrival times in milliseconds and positive token counts. Rows must be ordered by arrival. Ties keep file order.

```csv
at_ms,tokens
0,64
0,128
3,32
```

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
