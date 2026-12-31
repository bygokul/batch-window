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

## Bring a trace

Use a UTF-8 CSV with integer arrival times in milliseconds and positive token counts. Rows must be ordered by arrival. Ties keep file order.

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
