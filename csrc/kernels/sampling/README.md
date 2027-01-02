# Moon filtering for Top-K up to 128

Moon filters 248,320 FP32 logits per row. It preserves the input and returns a fresh tensor with masked positions set to negative infinity. Top-K includes every score tied at the cutoff. When Top-P splits a tie, the highest eligible token IDs survive. Explicit P=1 still runs the FP32 prefix calculation. Omitting P skips it.

## Automatic V2 route on Ascend 910B3, 910_9382 and 950PR_9579

The registered filter receives device tensors, not the active request slots.
Tensor shapes cannot tell us whether every K fits Small or Wide. The V2
runner has the active slots and published CPU parameters, so it selects
the capacity for one sampler call without changing the model or upstream
filter signature. The device operator still reads each row's own K and P.
Recheck slot ordering and parameter publication if MRV2 changes how it
expands rows or reuses slots. A copied context cannot reuse the decision
on another thread or after the sampler returns.

For a single 910B3, 910_9382 or 950PR_9579 running FULL_DECODE_ONLY, the worker enables a separate device operator when the model vocabulary has 248,320 entries. It excludes speculative decoding, grammar masks, batch-invariant mode, additional ranks (including data parallel replicas), compilation, TorchScript and FX tracing, and active stream capture. Request slots must publish matching host and device metadata. The runner checks the active host indices on the owner thread. A mixed batch with a disabled K or a K outside 1 to 128 uses the stock filter. Standalone Top-P, custom fill values and unsupported layouts also keep the stock path.

The operator handles 1 to 128 contiguous FP32 rows with finite maxima, no NaNs or positive infinities, and 32-byte aligned inputs. It uses int32 K and optional FP32 P. For batches with K up to 31, it re-reads the original row on the NPU when the 32nd score equals the Kth score. With K alone it keeps all boundary ties. With P it counts the tied entries and reconstructs the prefix before selecting IDs. All launches use the caller stream. No device status is copied to the host for dispatch.

The normalization order was checked with CANN 9.2.2 on A2/A3 and 9.3.0.P250 on 950PR_9579. An explicit P=1 can drop scores whose probabilities underflow to zero. When ties leave more than 4,096 candidates on A2/A3 or 5,120 on 950PR_9579, recovery uses CANN's finite `-1e30` padding in the first partial reduction block. For extreme scores near or below that value, padding can contribute to normalization, unlike an exact softmax over unpadded candidates. Test other runtime versions against CANN before extending support. The timing tables below describe the earlier standalone and eager paths.

### Why 32 candidates suffice for K up to 31

1. **Scan.** Each of 32 lanes reads interleaved stripes of 256 logits. It computes a maximum and a group index for each group of 64, then writes its best 32 pairs. A group omitted by one lane already has 32 groups ahead of it or tied with it. Merging the lane lists therefore recovers the global top 32 group maxima, up to ties.
2. **Gather.** The Kth group maximum is a lower bound on the Kth token score. At least K distinct tokens reach that bound. The kernel gathers the retained groups that reach it, at most 2,048 scores, and ranks individual tokens. If an omitted group could still reach the token cutoff, the retained groups already supply 32 tokens at or above that cutoff. A strictly lower 32nd token rules this out.
3. **Write or repair.** Small writes eight output tiles of 31,040 FP32 values per completed row and a positive status. Otherwise a single writer publishes a packet of 32 score and ID pairs. The next kernel skips completed rows. For K alone it compares the row against the inclusive cutoff. For K+P it counts the tied scores, combines their multiplicity with the higher scores, and computes how many to retain. The final pass drops the lowest IDs first within the split tie.

The small device path reserves 9,248 bytes per row including status. A zero status is an internal signal to repair on the same stream. The status is not a validity flag for the final device output. The operator requires the same published K and P values on host and device. Direct callers must uphold these preconditions.

### Batches with a maximum K from 32 to 128

The worker chooses one operator for the active batch from host request metadata.
The wide operator still reads each row's own K and optional P on the device.
It reserves 4,424 32-bit words per row (17,696 bytes), including status.
Wide writes 16 output tiles of 15,520 FP32 values per row on the normal path.

The scan groups 64 logits at a time. Rank groups by their maxima and consider
the first K groups. Each contributes at least one token at or above the Kth
group maximum. Every omitted token is bounded by the next group maximum.
A token cutoff strictly above that bound excludes ties from omitted groups.
If selection cannot certify the result, the repair kernel reads the original
row on the same stream. A repair does not require the host to poll row status.
This rank argument alone does not establish FP32 Top-P parity.

### Measuring the installed operator

Run the following on an idle 910B3, 910_9382 or 950PR_9579 with the installed wheel and its native dependencies.

```bash
TASK_QUEUE_ENABLE=1 python benchmarks/benchmark_moon.py
TASK_QUEUE_ENABLE=1 python benchmarks/benchmark_moon.py --top-k 128 --batches 64 --profile ./moon-traces
```

Arm A calls the stock NPU operator. Arm B calls Small or Wide including recovery. The script checks outputs and input preservation before timing. Each batch uses the chosen K (default 20), with P either absent or 0.95. It measures normal random scores, one all-equal row and an all-equal batch. The JSON reports the number of rows sent to repair, median host submission and synchronized wall time in microseconds per call, and peak allocated NPU bytes above the input baseline for one call. The inactive split byte delta describes the warmed allocator before and after that call, not long-term fragmentation. It is null when the counter is unavailable. Each timed block queues eight calls. Optional traces use separate calls after timing. Model execution and the Python routing check are outside these operator measurements.

### Reproduce offline generation on one NPU

Pass `--check-only` to `benchmark_moon_generation.py` for the worker
regression check. It compares token IDs against stock and checks the
operator calls for Small, mixed Wide, two bypass batches and Small again.
It does not produce a throughput summary.

Install the wheel containing both Moon operators in a V2 environment that
can already serve Qwen3.5. Initialize CANN, ATB and the model's FLA custom
operators before starting Python. Revision `2cfc423` was tested with Qwen3.5-2B on
910B3 and Qwen3.5-0.8B on 910_9382 using vLLM `d85892a`, CANN 9.2.2,
PyTorch 2.13.0 and torch-npu 2.13.0. Set MODEL to the local model directory.
From the checkout containing this benchmark, run

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
python benchmarks/benchmark_moon_generation.py --model "$MODEL" --output moon.jsonl
```

Use a new output file for every run. The script runs both arms in the
same in-process worker and restores the automatic route after each arm.
A scheduler guard admits the entire cohort before decoding. The control
disables Moon. During the excluded validation pass, the benchmark checks
the actual operator and batch size at each step, compares FP32 words
against CANN and counts repairs. The control and batches with K=129 or
disabled K must issue zero Moon calls.

The measured cases are B=64 with K=20, 40, 128 and mixed K, plus B=1
with K=20. Each request generates 40 tokens with temperature 1 and P=0.95.
The six timed pairs alternate order and run without the operator observer.
Timing includes enqueue, generation and ordering the results by request.
Worker configuration and ID comparisons are outside timing. Stock and
Moon token IDs must agree in each pair.

The JSONL file contains configuration, individual pairs (repeat -1 is
validation), and a final summary. Discard files without the summary.
Throughput divides all timed output tokens by total wall time per arm.
Gain is the median of the six paired percentage changes. These numbers
measure fixed-admission offline generation and exclude HTTP serving.

## Explicit eager helper on A2 and A3

On the enabled NPU route, call `moon_or_stock(logits, k, p, apply_top_k_top_p, batch_invariant=batch_invariant)`. Pass the registered `apply_top_k_top_p` from `vllm_ascend.worker.v2.sample.apply_top_k_top_p`. Its private NPU helper does not accept `mask_value`. This helper is separate from the automatic V2 route. The CMake extension targets A2 and A3. The 950PR measurements below use the standalone build.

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

A single declined row erases the measured advantage at every tested batch size. The automatic route therefore handles those rows on the device.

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

## Offline generation on one A3

The eager wrapper in this change reduced throughput at every batch size tested. It reads device status on every sampling step, even when every row succeeds. The automatic route bypasses this eager wrapper.

We measured Qwen3.5-0.8B in BF16 with vLLM 0.34.0, vLLM-Ascend 0.34.0rc1, CANN 9.2.2, PyTorch 2.10.0 and torch-npu 2.10.0.post7. We loaded a separate binding with the kernel, binding source and Python wrapper from `cdd16fd`. A process-local hook at `torch_npu.npu_top_k_top_p` selected one of three paths during real generation.

- **Stock** calls the original NPU filter directly.
- **Eager** calls `moon_or_stock` with the original filter available for recovery.
- **Deferred** is a separate offline experiment outside this change. It selects candidate rows on device, temporarily keeps the original logits for declined rows and checks all status words on the host after generation. Any decline discards all output and repeats the whole batch with stock. Only validated output can be returned. This experiment cannot stream tokens safely before validation.

Median aggregate output tokens/s, including prompt processing and validation. Changes are medians of within-round throughput ratios against stock.

| Batch | Stock | Eager | Eager change | Deferred | Deferred change | Deferred wins |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 191 | 148 | -23.46% | 190 | -2.35% | 1/6 |
| 16 | 2602 | 1716 | -33.96% | 2685 | +3.26% | 6/6 |
| 32 | 4072 | 2810 | -30.97% | 4433 | +8.75% | 6/6 |
| 64 | 5774 | 4173 | -27.73% | 6561 | +13.64% | 6/6 |
| 96 | 7247 | 5108 | -29.05% | 8112 | +11.89% | 6/6 |

At batch 96, clearing one status word on the second step forced a full retry in six additional trials. Median completion time rose from 0.848 s for stock to 1.607 s including retry (3824 tokens/s). All three paths and the forced retries produced the same token IDs within each round. No unforced declines occurred. This checks the sampled sequences only.

### Measurement procedure

1. Use in-process `LLM.generate`, TP=1, text only, prefix caching off, `TASK_QUEUE_ENABLE=1`, model length 256, 96 sequences maximum, 2048 batched tokens and `FULL_DECODE_ONLY` graphs. Capture sizes were 1 and 96 for the single-request run and the independent repeat below. The batch sweep also captured 16, 32 and 64.
2. Use short numbered prompts cycling through tides, clouds, photosynthesis, Python, arithmetic and a lighthouse. Generate 64 tokens per request with EOS ignored, temperature 1, K=20, P=0.95 and seed `5000 + 100 * round + request_index` (zero-based). Exclude one warmup round. Run each of the six method orders once, using the same inputs and seeds across methods in each round.
3. Divide batch size times 64 by elapsed wall time around generation, validation and any retry. Compare every output token ID before aggregating. For latency, take the median across requests within each run, then across runs.

An independent 12-round run at batch 96 gave 7230 / 5077 / 8058 tokens/s for stock / eager / deferred. Deferred won all 12 rounds (+11.45% median paired change). Median time per output token after the first was 11.82 / 17.42 / 10.41 ms. Engine time to first token was 87.18 / 96.33 / 88.90 ms. These internal timestamps precede deferred validation. They do not measure client-visible latency. Online serving, natural stopping, other models and packaged integration remain untested in this experiment.

### A3 filter profiling and deferred control

Does delaying validation explain the throughput gain on its own? We added the same device-side row selection, status accumulation and final CPU check to the stock filter. Since CANN returns no Moon status, the control used preallocated success flags (eight int32 ones per row per step). This measures the cost of the extra work around CANN. It leaves CANN internals unchanged.

We repeated the offline procedure above with 40 output tokens, up to 128 sequences and 4096 batched tokens. Each batch size had its own decode graph. We ran all six orders of stock, wrapped CANN and deferred Moon. All paired output IDs matched and no retries occurred. Rates are median aggregate output tokens/s. Changes are median paired differences relative to **unmodified stock**.

| Batch | Stock | Wrapped CANN | CANN vs stock | Deferred Moon | Moon vs stock |
|---:|---:|---:|---:|---:|---:|
| 16 | 2401 | 2373 | -1.64% | 2427 | +0.75% |
| 64 | 5417 | 5353 | -1.48% | 6112 | +12.76% |
| 96 | 6908 | 6729 | -2.07% | 7631 | +10.53% |
| 112 | 7089 | 6939 | -2.00% | 8136 | +14.89% |

At batch 112 the deferred gain over stock ranged from +13.79% to +15.29%. At batch 16 the range crossed zero (-2.16% to +7.58%). The deferred path still requires validation before releasing any output.

#### Replay of captured logits

During warmup we saved FP32 logits, K and P at filter calls 2, 20 and 39 for each batch size. We compared `torch_npu.npu_top_k_top_p` and `torch.ops._C_ascend._try_moon` on identical inputs. All 12 snapshots passed the status check and produced bitwise identical masked logits.

For each snapshot, warm up each operator eight times. Alternate order over eight pairs of blocks. Record NPU events around 20 queued calls per block, synchronize the end event and divide elapsed time by 20. The table shows medians across the 24 blocks per operator per batch size. These raw calls exclude wrapper validation, row selection and recovery.

| Batch | CANN (µs) | Moon (µs) | Ratio of medians |
|---:|---:|---:|---:|
| 16 | 420.42 | 29.83 | 14.10x |
| 64 | 1666.25 | 101.23 | 16.46x |
| 96 | 1867.22 | 137.15 | 13.61x |
| 112 | 2603.16 | 190.22 | 13.69x |

#### CPU and NPU trace at batch 112

We separately profiled 24 queued raw calls per operator on the last snapshot (call 39) with `torch_npu.profiler`. The CPU region covers submission only. We synchronized once after that region. Times below are totals over all 24 calls.

| Operator | CPU submission (ms) | First kernel start to last kernel end (ms) | Sum of kernel durations (ms) |
|---|---:|---:|---:|
| CANN | 1.386 | 62.401 | 62.264 |
| Moon | 1.728 | 4.299 | 4.298 |

The CANN trace attributed 60.200 ms (96.7% of filter kernel time) to `SortAiCore` and 2.064 ms to `ApplyTopKTopPWithSorted`. Moon spent 3.044 ms in `moon_scan` and 1.254 ms in `moon_finish`. The 14.49x ratio compares summed filter kernel durations for this snapshot. The full-model experiment above includes the rest of the model and the validation cost.

## Validation

Build the extension, then run the one-card test.

```bash
pytest -sv tests/ut/worker/v2/sample/test_moon.py
pytest -sv tests/e2e/pull_request/one_card/model_runner_v2/test_small_k_filter.py
```

Check the output bitwise against the stock implementation. Include mixed batches, equal logits, large K, standalone Top-P and split ties. Passing these fixtures does not prove equivalence at every FP32 rounding boundary.
