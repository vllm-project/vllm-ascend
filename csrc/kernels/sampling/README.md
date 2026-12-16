# Experimental Moon filter for small Top-K

Moon scans 248,320 FP32 logits per row using 32 lanes. Each lane retains 32 score and ID pairs plus bounds on omitted values. The merge accepts a row only when the K cutoff beats every omitted bound and the shortlist contains a lower witness. A tie across the Top-P cutoff keeps the largest eligible token IDs. Supplying P=1 still runs the FP32 prefix calculation. Omitting P skips it.

## Calling and retrying

Use `moon_or_stock` with the original NPU filter as the stock callable. The caller must pass the batch-invariant setting. This experimental entry leaves default routing unchanged. The CMake extension targets A2 and A3. The 950PR measurements below use the standalone build.

The eager entry checks contiguous FP32 scores, int32 K, optional FP32 P, device, alignment and batch 1–128. Inputs must be finite or negative infinity. Compilation, graph capture, custom fills, standalone Top-P, batch-invariant execution, missing extensions and unsupported metadata use stock directly.

Each row needs 9,216 scratch bytes and 32 status bytes. Only the status prefix is copied to the host, once per batch. A zero status indicates an incomplete shortlist or unsupported parameter. A missing or inconsistent success count also invalidates the batch. The wrapper discards the candidate and runs stock on the original logits for every row. The raw output of a declined row is uninitialized. Never sample it.

## Standalone measurements

CANN 9.2.2, FP32 standard normal, K=20, optional P=.95. Median wall time in microseconds across three seed medians, five warmups and 20 calls per seed. The standalone eager adapter includes allocation, synchronization and recovery. Each pair is stock / Moon. The last column forces one row to decline. These measurements predate the torch operator integration and do not measure vLLM throughput.

| Hardware | B | K and P | K only | One decline |
|---|---:|---:|---:|---:|
| A2 910B3 partition (10 AIV) | 1 | 448.62 / 411.62 | 448.37 / 404.57 | 444.07 / 807.55 |
| A2 910B3 partition (10 AIV) | 16 | 1681.81 / 521.63 | 1678.41 / 513.54 | 1679.60 / 2142.05 |
| A2 910B3 partition (10 AIV) | 96 | 7900.35 / 1125.29 | 7890.59 / 1116.97 | 7896.84 / 8973.74 |
| A2 910B3 partition (10 AIV) | 128 | 10348.00 / 1367.99 | 10343.85 / 1362.69 | 10340.68 / 11650.70 |
| A3 910_9382 (48 AIV) | 1 | 413.00 / 212.88 | 413.39 / 211.95 | 408.03 / 609.42 |
| A3 910_9382 (48 AIV) | 16 | 464.12 / 261.53 | 466.40 / 258.19 | 456.50 / 715.21 |
| A3 910_9382 (48 AIV) | 96 | 1920.95 / 496.56 | 1920.27 / 515.09 | 1906.88 / 2425.19 |
| A3 910_9382 (48 AIV) | 128 | 2720.23 / 608.23 | 2710.50 / 603.16 | 2710.23 / 3317.66 |
| 950PR 9579 (56 AIV) | 1 | 77.43 / 61.73 | 76.80 / 59.86 | 78.28 / 134.57 |
| 950PR 9579 (56 AIV) | 16 | 585.94 / 88.47 | 585.50 / 87.36 | 587.79 / 673.01 |
| 950PR 9579 (56 AIV) | 96 | 1934.08 / 272.53 | 1932.16 / 270.38 | 1933.32 / 2201.37 |
| 950PR 9579 (56 AIV) | 128 | 2735.20 / 363.70 | 2732.37 / 360.31 | 2731.05 / 3093.36 |

A single declined row erases the measured advantage at every tested batch size. Device-side recovery and a serving benchmark are needed before considering default routing.

## Validation

Build the extension, then run the one-card test.

```bash
pytest -sv tests/e2e/pull_request/one_card/model_runner_v2/test_small_k_filter.py
```

Check the output bitwise against the stock implementation. Include mixed batches, equal logits, large K, standalone Top-P and split ties. Passing these fixtures does not prove equivalence at every FP32 rounding boundary.
