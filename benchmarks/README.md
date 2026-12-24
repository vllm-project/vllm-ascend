# vLLM Ascend Benchmarks

## Introduction

This document outlines the benchmarking methodology for vllm-ascend, aimed at evaluating the performance under a variety of workloads. The primary goal is to help developers assess whether their pull requests improve or degrade vllm-ascend's performance.

## Overview

**Benchmarking Coverage**: We measure latency, throughput, and fixed-QPS serving on the Atlas 800I A2 (see [quick_start](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) to learn more supported devices list), with different models(coming soon).

- Latency tests
    - Input length: 32 tokens.
    - Output length: 128 tokens.
    - Batch size: fixed (8).
    - Models: Qwen2.5-7B-Instruct, Qwen3-8B.
    - Evaluation metrics: end-to-end latency (mean, median, p99).

- Throughput tests
    - Input length: randomly sample 200 prompts from ShareGPT dataset (with fixed random seed).
    - Output length: the corresponding output length of these 200 prompts.
    - Batch size: dynamically determined by vllm to achieve maximum throughput.
    - Models: Qwen2.5-VL-7B-Instruct, Qwen2.5-7B-Instruct, Qwen3-8B.
    - Evaluation metrics: throughput.
- Serving tests
    - Input length: randomly sample 200 prompts from ShareGPT dataset (with fixed random seed).
    - Output length: the corresponding output length of these 200 prompts.
    - Batch size: dynamically determined by vllm and the arrival pattern of the requests.
    - **Average QPS (query per second)**: 1, 4, 16 and inf. QPS = inf means all requests come at once. For other QPS values, the arrival time of each query is determined using a random Poisson process (with fixed random seed).
    - Models: Qwen2.5-VL-7B-Instruct, Qwen2.5-7B-Instruct, Qwen3-8B.
    - Evaluation metrics: throughput, TTFT (time to the first token, with mean, median and p99), ITL (inter-token latency, with mean, median and p99).

**Benchmarking Duration**: about 800 seconds for single model.

## Quick Use

### Prerequisites

Before running the benchmarks, ensure the following:

- vllm and vllm-ascend are installed and properly set up in an NPU environment, as these scripts are specifically designed for NPU devices.

- Install necessary dependencies for benchmarks:
  
  ```shell
  pip install -r benchmarks/requirements-bench.txt
  ```
  
- For performance benchmark, it is recommended to set the [load-format](https://github.com/vllm-project/vllm-ascend/blob/5897dc5bbe321ca90c26225d0d70bff24061d04b/benchmarks/tests/latency-tests.json#L7) as `dummy`, It will construct random weights based on the passed model without downloading the weights from internet, which can greatly reduce the benchmark time.
- If you want to run a customized benchmark, feel free to add your own models and parameters in the [JSON](https://github.com/vllm-project/vllm-ascend/tree/main/benchmarks/tests), let's take `Qwen2.5-VL-7B-Instruct`as an example:

  ```json
  [
  {
    "test_name": "serving_qwen2_5vl_7B_tp1",
    "qps_list": [
      1,
      4,
      16,
      "inf"
    ],
    "server_parameters": {
      "model": "Qwen/Qwen2.5-VL-7B-Instruct",
      "tensor_parallel_size": 1,
      "swap_space": 16,
      "disable_log_stats": "",
      "disable_log_requests": "",
      "trust_remote_code": "",
      "max_model_len": 16384
    },
    "client_parameters": {
      "model": "Qwen/Qwen2.5-VL-7B-Instruct",
      "backend": "openai-chat",
      "dataset_name": "hf",
      "hf_split": "train",
      "endpoint": "/v1/chat/completions",
      "dataset_path": "lmarena-ai/vision-arena-bench-v0.1",
      "num_prompts": 200
    }
  }
  ]
  ```
  
this Json will be structured and parsed into server parameters and client parameters by the benchmark script. This configuration defines a test case named `serving_qwen2_5vl_7B_tp1`, designed to evaluate the performance of the `Qwen/Qwen2.5-VL-7B-Instruct` model under different request rates. The test includes both server and client parameters, for more parameters details, see vllm benchmark [cli](https://github.com/vllm-project/vllm/tree/main/vllm/benchmarks).

- **Test Overview**
    - Test Name: serving_qwen2_5vl_7B_tp1

    - Queries Per Second (QPS): The test is run at four different QPS levels: 1, 4, 16, and inf (infinite load, typically used for stress testing).

- Server Parameters
    - Model: Qwen/Qwen2.5-VL-7B-Instruct

    - Tensor Parallelism: 1 (no model parallelism is used; the model runs on a single device or node)

    - Swap Space: 16 GB (used to handle memory overflow by swapping to disk)

    - disable_log_stats: disables logging of performance statistics.

    - disable_log_requests: disables logging of individual requests.

    - Trust Remote Code: enabled (allows execution of model-specific custom code)

    - Max Model Length: 16,384 tokens (maximum context length supported by the model)

- Client Parameters

    - Model: Qwen/Qwen2.5-VL-7B-Instruct (same as the server)

    - Backend: openai-chat (suggests the client uses the OpenAI-compatible chat API format)

    - Dataset Source: Hugging Face (hf)

    - Dataset Split: train

    - Endpoint: /v1/chat/completions (the REST API endpoint to which chat requests are sent)

    - Dataset Path: lmarena-ai/vision-arena-bench-v0.1 (the benchmark dataset used for evaluation, hosted on Hugging Face)

    - Number of Prompts: 200 (the total number of prompts used during the test)

### Run benchmarks

#### Use benchmark script

The provided scripts automatically execute performance tests for serving, throughput, and latency. To start the benchmarking process, run command in the vllm-ascend root directory:

```shell
bash benchmarks/scripts/run-performance-benchmarks.sh
```

Once the script completes, you can find the results in the benchmarks/results folder. The output files may resemble the following:

```shell
.
|-- serving_qwen2_5_7Bvl_tp1_qps_1.json
|-- serving_qwen2_5_7Bvl_tp1_qps_16.json
|-- serving_qwen2_5_7Bvl_tp1_qps_4.json
|-- serving_qwen2_5_7Bvl_tp1_qps_inf.json
|-- throughput_qwen2_5_7Bvl_tp1.json
```

These files contain detailed benchmarking results for further analysis.

#### Use benchmark cli

For more flexible and customized use, benchmark cli is also provided to run online/offline benchmarks
Similarly, let's take `Qwen2.5-VL-7B-Instruct` benchmark as an example:

##### Online serving

1. Launch the server:

    ```shell
    vllm serve Qwen2.5-VL-7B-Instruct --max-model-len 16789
    ```

2. Running performance tests using cli
  
    ```shell
    vllm bench serve --model Qwen2.5-VL-7B-Instruct\
    --endpoint-type "openai-chat" --dataset-name hf \
    --hf-split train --endpoint "/v1/chat/completions" \
    --dataset-path "lmarena-ai/vision-arena-bench-v0.1" \
    --num-prompts 200 \
    --request-rate 16
    ```

##### Offline

- **Throughput**

  ```shell
  vllm bench throughput --output-json results/throughput_qwen2_5_7B_tp1.json \
  --model Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 1 --load-format dummy \
  --dataset-path /github/home/.cache/datasets/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 200 --backend vllm
  ```

- **Latency**
  
  ```shell
  vllm bench latency --output-json results/latency_qwen2_5_7B_tp1.json \
  --model Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 1 \
  --load-format dummy --num-iters-warmup 5 --num-iters 15
  ```

## KV-pool CPU metadata microbenchmark

[`benchmark_kv_pool_metadata.py`](benchmark_kv_pool_metadata.py) compares two
AscendStore implementations of scheduler request filtering and layerwise leased
GVA (global virtual address) preparation. It loads the actual source modules and
uses real NumPy arrays with an immediate mock store. It does not start a model,
contact a storage service, or execute NPU operations. Its timings cover CPU
metadata preparation, not KV transfer, serving throughput, TTFT, or a complete
scheduler step.

### Environment and usage

Use a configured vLLM/vLLM-Ascend environment with NumPy and the dependencies
needed to import the scheduler and worker modules. Both source revisions must
be compatible with the same installed vLLM and dependency versions. A standalone
Python installation is insufficient even though the measured work runs on CPU.

Run from the candidate vLLM-Ascend checkout. The following Linux shell example
uses the revision before the metadata lookup optimization as its baseline;
replace `BASELINE_REF` to compare another compatible revision:

```shell
BASELINE_REF=24a76e84394ae3427195e3715fc08e90769d398c
git worktree add --detach ../vllm-ascend-kv-pool-baseline "$BASELINE_REF"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_TARGET_DEVICE=empty
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python3 benchmarks/benchmark_kv_pool_metadata.py \
  --baseline-root ../vllm-ascend-kv-pool-baseline \
  --candidate-root . \
  --warmup 3 --rounds 5 --iterations 3 \
  --output benchmarks/results/kv-pool-metadata.json
```

`--baseline-root`, `--candidate-root`, and `--output` are required. The positive
integer options `--warmup`, `--rounds`, and `--iterations` default to 3, 5, and 3.
Each round runs baseline, candidate, candidate, baseline (ABBA), giving 30 timed
samples per variant and scenario with the defaults. Reset and result validation
run outside the timing window; only the target method call is timed. The
scheduler's asynchronous-load callback is replaced with an ID recorder to
isolate filtering work.

### Scenarios and results

The script runs 26 scenarios:

- Eight filtering cases: 128/512/1,024/4,096 unfinished requests, with all or half
  already present in the scheduled cached-request list. This is a scheduling
  relationship, not a measured external KV-cache hit rate.
- Fourteen sparse filtering cases: 128 or 4,096 scheduled cached IDs and 0, 1, or
  4 unfinished IDs. Nonempty cases match the head or tail of the cached list, or
  remain pending because their IDs are absent from it.
- Four layerwise GVA cases: 128/512/2,048/8,192 restored blocks.

Read `cases[].baseline` and `cases[].candidate` in the output JSON for
`median_ms`, interpolated `p95_ms`, `samples`, and every raw sample in `raw_ms`.
Each case also records `verified_operations`: callback count/order fingerprints
or GVA fingerprints and store operation counts. Assertions check equivalent
results between variants and validate each timed call; there is no automatic
performance pass/fail threshold.

The JSON records Python/platform information, source roots, target-file SHA256
hashes, loaded module paths, and Git revisions when available. Use these fields
to verify which implementations were compared. Compare results within the same
environment and workload, including sparse cases that may have constant-factor
tradeoffs; local metadata speedups do not establish end-to-end serving gains.

## Decode in-graph HostTask steady-state histograms

`benchmarks/benchmark_decode_host_task.py` times the decode in-graph HostTask
callback itself (not serving throughput): it captures one FULL-like graph per
plan shape on a joined generic `torch.Stream` and replays it N times, then reads
the C++ log2 histograms through `decode_host_task.stats()` and prints per-phase
mean, bucket upper bounds, segment counts and bytes. It needs an NPU and
`libgather_row_decode_host_task.so` (it calls `HiSparseNPUOps` directly, which
mirrors the decode path):

```shell
# recommended A2 run (mapped 1M-row host, 512-plan rotation, device 4):
python benchmarks/benchmark_decode_host_task.py --device 4 --label opt
# env-remap form: logical 0 is physical 4; never combine with --device 4:
ASCEND_RT_VISIBLE_DEVICES=4 python benchmarks/benchmark_decode_host_task.py --device 0 --label opt
# pageable host for continuity with the old 512-row numbers:
python benchmarks/benchmark_decode_host_task.py --device 4 --host pageable --host-rows 512 \
  --plan-ring 1 --kinds batch1,batch1_64,batch4,empty
```

Defaults are the realistic comparison point: `--kinds steady,dense,batch4,empty`,
`--host mapped`, `--host-rows 1048576`, `--plan-ring 512`, `--warmup 50`,
`--replays 2000`. All kinds use the A2 HMA geometry (`row_bytes` 656, `hot_block`
128, `hot_stride` 335,872, `attention_block_stride` 512, `top_k` 2048):

| Kind | Rows | Pairs | Segments | D2H/cb | H2D/cb | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `steady` | 1 | 35 | 14 | 16,388 B | 22,960 B | 7x2 + 7x3 slots in 14 distinct 128-slot blocks, random sources over the host pool; matches steady 2200-token C5 hybrid callbacks (34-36 pairs, 13-16 segments/cb, ~23 KB H2D/cb) |
| `dense` (alias `fresh`) | 1 | 130 | 2 | 16,388 B | 85,280 B | slots 0..129 in blocks 0/1 (128 + 2 split at the padded block gap), random sources; matches the fresh 31-step profile shape |
| `batch4` | 4 | 128 | <=128 | 65,552 B | 83,968 B | 4x32 pairs in random unique slots (scatter/segment regression guard) |
| `batch1` / `batch1_64` / `scatter1` | 1 | 24 / 64 / 128 | <=pairs | 16,388 B | pairs x 656 B | the previous scattered single-row kinds, kept for continuity |
| `empty` | 1 | 0 | 0 | 16,388 B | 0 B | zero-counts plan (signal-only callback path) |

Why the benchmark was changed:

- The previous `batch1`/`batch1_64`/`batch4` plans were random single-slot
  scatter (24/64/128 segments) on a 512-row pageable host with no warmup, and
  the benchmark hardcoded device 0. Real model callbacks are rows=1 and sit on
  two very different shapes: steady callbacks cluster into ~13-16 short
  segments per callback while the fresh 31-step profile had 130 pairs in 2
  segments. A synthetic 128-segment scatter is dominated by `submit` and cannot
  predict a steady callback.
- `--plan-ring 512` builds 512 distinct plans with random source rows over the
  whole host pool and cycles one per replay. Without rotation, replaying one
  fixed plan 2000 times makes the source rows L1/L2-warm and understates `pack`.
  The next plan is copied into the device plan tensors with `Tensor.copy_()`
  immediately before each `graph.replay()`. `copy_` is called without
  `non_blocking=True` and the source is pageable CPU memory, so it is a
  host-blocking copy (not an explicit `torch.npu.synchronize()`) issued on the
  current stream; `graph.replay()` is also enqueued on the current stream, so
  the copy is ordered before the replay's captured D2H mirror tasks and each
  replay reads its own plan (confirmed by the per-plan `batch4` segment sums
  matching the expected sum over the rotated ring). The copy and its host wait
  are outside the callback timer. `--plan-ring 1` is kept as the static
  hot-plan control (no per-replay copy). Wall time includes the rotation copies
  and per-50-replay synchronizes; do not read `pack` or `total` from wall time.
  The C1 base/opt arms both used the same ring-512 rotation protocol.
- `--host mapped` uses `allocate_mapped_host` (pinned + AIV mapped, as in the
  model). `--host pageable` keeps the old allocation style.
- Device safety: `--device` is a logical index. With `ASCEND_RT_VISIBLE_DEVICES`
  unset the default is physical 4; when the env is set, logical 0 is the first
  visible physical id. Physical 0/1 is refused unless `--allow-device-0-1` is
  passed (dedicated CI only), and passing `--device 4` while the env remaps a
  single id is rejected as out of range, so the two forms cannot be combined.
  The resolved logical/physical ids and the loaded library SHA-256 are printed
  and stored in the JSON.

Output and assertions:

- `mean_us` comes from the C++ sum counters divided by callbacks (`total`,
  `pre`, legacy alias `d2h`, `pack`, `submit`, `sync`, `other = total - pre -
  pack - submit - sync`). `pre`/`d2h` is the callback's fixed prologue measured
  before `BuildCompactPairs` (callback entry, context bind/guard, arena lock);
  it is **not** the transfer time of the pre-recorded D2H plan-mirror tasks
  (those bytes are counted separately in `d2h_bytes` and execute in the captured
  graph before the callback). `p50`/`p99` are log2 histogram bucket **upper
  bounds** (true value in
  `(2**(bucket-1), 2**bucket]`) and are keyed `bucket_upper_bound_us`;
  `segments_bucket_upper_bound` bounds `1 + segments` because
  `hist_segments` records `1 + segment_count`. `global_max_us` is the
  cumulative running max (`total_max_ns`, not a delta) and is **inherited
  across shapes** in one process: `steady` sets it from its own callbacks, while
  `dense`, `batch4` and `empty` report the running max including earlier shapes
  (e.g. a `dense` global max can be a `steady` sample). The per-case window max
  is only available as `window_max_upper_bound_us` (highest non-empty delta
  bucket bound; it can move up by one log2 bucket when a single higher sample
  appears without the p99 bucket bound changing).
- Every case asserts shape and counters and aborts on mismatch: `callbacks ==
  replays`, `empty_callbacks` (== replays for `empty`), pairs, segments,
  D2H/H2D bytes, `handshake_signals == callbacks`, `batch_fallbacks == 0`,
  `sync_sum_ns == 0`, `guard_skips == 0`, `guard_query_errors == 0`, `errors ==
  0`, `enqueue_armed >= 1`, no budget/geometry/device-mismatch rejections, and
  the `steady` (35 pairs / 14 segments) and `dense` (130 pairs / 2 segments)
  per-callback shapes. A run where the library is unavailable or `prepare`
  refuses is a failed run, never "no effect".

Reading the results: the flat benchmark is a screening tool and says nothing
about end-to-end serving. **Benchmark numbers are not model numbers:** with the
mapped 1M-row/ring-512 host on A2, this session's `steady` callback mean was
36-39 us (`submit` ~28-31 us, `pack` ~3.3-3.6 us; C1 screening arms on a more
loaded host ranged up to ~43 us), whereas prior 2200-token model runs logged a
steady callback mean of 53-60 us (`submit` 39-46 us, `pack` 8.5-10 us; prior
campaign evidence, not re-measured here). The model callback includes the 6 GiB
host pool/NUMA placement and concurrent serving load; the benchmark's
mapped/rotating rows can also remain partly cache-resident (512-plan working
set ~12 MB for `steady`, ~44 MB for `dense`), so its `pack` likely understates
the model's cold-row `pack`. Do not substitute benchmark means for model
callback or e2e numbers. A previous `batch1` callback (24 scattered rows / 24
segments) cost ~150-170 us in the C3b sync build and ~83 us in the C5
handshake+batch build (`sync_us`=0; H2D completion is waited on the copy stream
via the per-payload device value flag, and `aclrtMemcpyBatchAsync` replaces the
per-segment submits when available). Model-level results are different from
this microbenchmark: at 1M/DEV_BUF=32768 every hybrid arm is slower than Triton
and no arm was <= A (A n=7 33.743±0.023 s; C3b sync +1.14% n=2; C5
handshake+watchdog+batch +1.07% n=2, p99 +14.2%; C4b +0.89% n=1; 9-sample
hybrid family mean 34.089±0.044 s = +1.03%, p99 ~+10-14%; batch only lowers
callback 64->53 us without changing decode time). All-layer staging: C5all n=3
mean 35.7466±0.0331 s = **+5.94%** (B1 35.7341 s = +5.90%); earlier
all-handshake +6.19% (35.807 s, n=1) and all-sync +6.2% (35.83 s, n=1).
Triton with the derived default `device_buffer_size` (None ->
2*top_k = 4096 at top_k=2048) is the fastest end-to-end configuration: 18.643 s
vs 33.75 s at 32768 (-44.8%) and 18.3665 s at 2048 (only 1.5% faster, 5.3x
misses / 2.34 GB H2D); single A/B runs, A/A noise 0.11%. Hybrid at 8192: C5
21.098 s (+7.41% vs A@8192 19.643 s), C3 (earlier sync hybrid build, cand_c3,
tree 9c36917e) hybrid 21.663 s (+10.3%).
