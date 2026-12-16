# Experimental Moon filter for small Top-K

Moon scans 248,320 FP32 logits per row using 32 lanes. Each lane retains 32 score and ID pairs plus bounds on omitted values. The merge accepts a row only when the K cutoff beats every omitted bound and the shortlist contains a lower witness. A tie across the Top-P cutoff keeps the largest eligible token IDs. Supplying P=1 still runs the FP32 prefix calculation. Omitting P skips it.

## Calling and retrying

On the enabled NPU route, call `moon_or_stock(logits, k, p, apply_top_k_top_p, batch_invariant=batch_invariant)`. Pass the registered `apply_top_k_top_p` from `vllm_ascend.worker.v2.sample.apply_top_k_top_p`. Its private NPU helper does not accept `mask_value`. This experimental entry leaves default routing unchanged. The CMake extension targets A2 and A3. The 950PR measurements below use the standalone build.

The eager entry checks contiguous FP32 scores, int32 K, optional FP32 P, device, alignment and batch 1–128. Inputs must be finite or negative infinity. Compilation, TorchScript tracing, FX `make_fx` tracing, graph capture, custom fills, standalone Top-P, batch-invariant execution, missing extensions and unsupported metadata use stock directly.

Each row needs 9,216 scratch bytes and 32 status bytes. Only the status prefix is copied to the host, once per batch. A zero status indicates an incomplete shortlist or unsupported parameter. Each row must return eight identical counts in the range 1–31. The kernel writes all eight words even on decline. The status allocation is uninitialized, so this check cannot detect a skipped write that leaves a valid-looking block. The wrapper discards the candidate and runs stock on the original logits for every row. The raw output of a declined row is uninitialized. Never sample it.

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

## Registered operator measurements

The following run used the A2 and A3 devices above with CANN 9.2.2, PyTorch 2.10.0 and torch-npu 2.10.0.post7. A standalone harness loaded the C++ binding with `torch.ops.load_library` and ran the sampler functions from source with the fused NPU route enabled. The Moon column includes dispatch, allocation, the eager status read and any retry. This run did not load a packaged vLLM-Ascend wheel or generate tokens.

Each pair is stock / Moon in microseconds for K=20 and P=0.95. For each CPU generator seed (0, 1, 2), copy standard normal FP32 logits to the NPU, warm up five times and time 20 synchronized calls per implementation. Report the median of the three medians. To force a retry, set every logit in row zero to zero. This also increases stock latency, so compare within each column.

| Device | B | Normal inputs | One all-equal row |
|---|---:|---:|---:|
| A2 | 1 | 409.83 / 258.51 | 5685.44 / 5901.28 |
| A2 | 16 | 1662.79 / 348.00 | 6937.57 / 7237.79 |
| A2 | 96 | 7831.02 / 895.61 | 13055.64 / 13894.48 |
| A2 | 128 | 10258.34 / 1115.44 | 15460.98 / 16496.58 |
| A3 | 1 | 411.35 / 164.16 | 5699.07 / 5855.77 |
| A3 | 16 | 467.92 / 162.79 | 5731.84 / 5892.57 |
| A3 | 96 | 1893.45 / 329.47 | 7170.62 / 7601.20 |
| A3 | 128 | 2724.56 / 428.99 | 7956.21 / 8422.48 |

At B=8, after one warmup, 12 synchronized raw calls with discarded outputs increased live NPU allocations by 96,251,904 bytes with tensor captures in the command handler. Capturing addresses instead reduced that delta to zero on both devices. This measures live allocations, not peak or reserved memory.

## Validation

Build the extension, then run the one-card test.

```bash
pytest -sv tests/ut/worker/v2/sample/test_moon.py
pytest -sv tests/e2e/pull_request/one_card/model_runner_v2/test_small_k_filter.py
```

Check the output bitwise against the stock implementation. Include mixed batches, equal logits, large K, standalone Top-P and split ties. Passing these fixtures does not prove equivalence at every FP32 rounding boundary.
