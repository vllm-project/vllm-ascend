# Qwen4 DFlash2 adaptive verification on A3

Temporary experiment material for PR #27959. Run on an A3 host with two available
devices, PP1, TP2, DP1, PCP/DCP1, the Qwen4 W4A8C8 target and DFlash2 selector
checkpoint. The experiment worker selects the candidate PLE backend before
model initialization. The upstream AV checks still execute. Startup logs `Qwen4 AV experiment ready`
only after the expected speculator, AV manager and captured cost tables are checked. This is an
experimental path pending model-level numerical and ACLGraph validation.

## 1. Prepare the host

Use an A3 development container or environment with the CANN, Torch, Torch-NPU
and Triton versions required by this checkout. Follow the repository
[installation instructions](../../../docs/source/getting_started/installation.md)
for native extensions and the [Qwen4 tutorial](../../../docs/source/tutorials/models/Qwen4-35B-A3B.md)
for Engram host memory and HCCL settings. Confirm both devices and free device
and host memory with `npu-smi info`. Stop other workloads on the two selected dies.

From a fresh workspace, check out the PR and its verified vLLM revision:

```bash
git clone -b feat/qwen4-dflash2-adaptive-verification https://github.com/lcz479/vllm-ascend.git
cd vllm-ascend
git rev-parse HEAD
cat .github/vllm-main-verified.commit
git clone https://github.com/vllm-project/vllm.git ../vllm-av
git -C ../vllm-av checkout "$(cat .github/vllm-main-verified.commit)"
(cd ../vllm-av && VLLM_TARGET_DEVICE=empty pip install -e .)
pip install -e .
python -m pip show vllm vllm-ascend
```

In an existing environment verify the editable installations resolve to these
checkouts. The launcher checks the imported Ascend source path and the vLLM
revision when a Git checkout is available, and records the resolved paths. Use the same checkpoint revisions for every case. The examples use
local checkpoint paths to avoid fetching during each restart. Set the paths
to the downloaded target and draft directories.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export ASCEND_ENABLE_USE_FABRIC_MEM=1
TARGET=/models/Qwen4-35B-A3B-w4a8c8
DRAFT=/models/Qwen4-35B-A3B-Dflash2
SCRIPT=benchmarks/scripts/qwen4_av/experiment.py
```

Use the target and draft paths from the actual machine, or the default model
IDs Eco-Tech/Qwen4-35B-A3B-w4a8c8 and RadixArk/Qwen4-35B-A3B-Dflash2.
Configure HCCL socket interfaces if required by the local environment.
Record the NPU type, CANN version, Python package versions, checkpoint hashes,
commit hashes and environment settings next to the results.

## 2. Validate correctness before timing

The experiment launcher and metrics parser also have a lightweight CPU check.

```bash
python benchmarks/scripts/qwen4_av/test_experiment.py
```


Run the PLE/GDN operator regressions first, with the repository's NPU test dependencies installed.

```bash
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_triton_ple_spec.py -k adaptive
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_recoverssm_commit_npu.py -k adaptive
python -m pytest -sv tests/e2e/nightly/single_node/model_runner_v2/test_qwen4_dflash2_av.py \
  --qwen4-av-target "$TARGET" --qwen4-av-draft "$DRAFT"
```

The model test accepts local checkpoint paths and defaults to the original model IDs. It compares greedy output for
K=3/7, exercises mixed prefill/decode, real estimator updates, forced zero,
partial and full budgets and partial FULL replay. It must pass on both TP
ranks. Preserve failures and investigate before interpreting speedups.

## 3. Start an experimental service manually

```bash
python "$SCRIPT" serve --modes av7 --model "$TARGET" --draft "$DRAFT" --concurrency 1 8 32
```

From another terminal, verify readiness and one completion:

```bash
curl -f http://127.0.0.1:18440/health
curl -f http://127.0.0.1:18440/v1/completions -H 'Content-Type: application/json'   -d '{"model":"qwen4-av","prompt":"Explain gravity.","max_tokens":64,"temperature":0}'
curl -fsS http://127.0.0.1:18440/metrics | grep spec_decode
```

Change `--modes` to ar, fixed3, fixed5, fixed7, av3 or av7. Only the AV
service uses the explicit experiment worker. Stop the manual service before
running the matrix. The service binds loopback and the experiment keeps the
stock AV allocator, estimator and sampler. The test-only forced budget and
refit hooks are absent from the service.

## 4. Run performance comparisons

First run a small smoke matrix, using distinct result directories for each
invocation. All modes share model length, concurrency capacity, chunked
prefill, block geometry, quantization and graph configuration.

```bash
python "$SCRIPT" bench --modes fixed7 av7 --model "$TARGET" --draft "$DRAFT"   --concurrency 1 8 --input-lengths 1024 --requests 16 --warmup 8   --repeats 1 --output-dir results/smoke
```

Run the full matrix after the smoke test. The default uses six modes,
C1/8/32, 1K/8K prompts, 256 output tokens, 128 requests and three repeats.
Each case launches its own server, calibrates graphs, executes a separate
warmup, scrapes raw counters around the timed run, uses the vLLM benchmark JSON for
exact timed-window speculative counts, and shuts down. The timed command
skips the extra readiness completion because the separate warmup has already
exercised inference. If a service or client exceeds its timeout, increase
`--start-timeout` or `--bench-timeout` only after checking the case logs.
It can take considerable time because this configuration loads each model
and captures graphs 108 times. Increase requests if the estimator receives
too few decode steps to refit naturally.

```bash
python "$SCRIPT" bench --model "$TARGET" --draft "$DRAFT" --output-dir results/full
```

To extend to C64/32K, after the initial matrix passes and memory permits:

```bash
python "$SCRIPT" bench --modes fixed7 av7 --model "$TARGET" --draft "$DRAFT"   --concurrency 64 --input-lengths 32768 --max-model-len 33792   --requests 256 --output-dir results/long
```

Random inputs control batch shapes. For workload and task quality evaluation,
reuse the same real prompt set (Math500, code or conversations) with
`vllm bench serve` or your existing evaluation harness against each manual
service and report results separately. Keep the dataset, seed, output limit,
temperature and arrival schedule constant across modes. Greedy exact token
comparison belongs to the correctness runs. For non-greedy sampling compare
quality and acceptance distributions over multiple seeds instead.

## 5. Collect AV diagnostics

Run a separate debug pass to inspect actual verify budgets and the graph
shape. Do not use this pass as the performance measurement.

```bash
python "$SCRIPT" diagnostic --modes av3 av7 --model "$TARGET" --draft "$DRAFT"   --input-lengths 1024 --concurrency 8 --requests 64 --output-dir results/diagnostics
```

Each `steps.csv` row is a rank-local real AV batch record with scheduled and
admitted candidates, actual query count, padded token count, graph request
capacity and dispatch mode. Retain the rank prefix when grouping. TP ranks
can log the same logical batch, so do not sum rank-local rows for global
throughput. Full logs also contain startup group capability diagnostics,
calibration tables and estimated draft/verify costs for selected budgets.
If partial budgets occur only in eager mode, inspect graph bucket selection.
If no partial budget is observed, the workload has not yet demonstrated the
trimming path even if the service produced correct output.

For actual Draft/Verify, QLI/GBSA preparation, HCCL timing and synchronization
analysis, launch a separate profiling service and collect a short NPU trace.

```bash
python "$SCRIPT" serve --modes av7 --model "$TARGET" --draft "$DRAFT"   --concurrency 8 --profile-dir results/av7-trace
```

In another terminal, warm up the service, then collect a small representative
request batch using the profiler endpoints.

```bash
curl -f -X POST http://127.0.0.1:18440/start_profile
vllm bench serve --backend openai --endpoint /v1/completions   --base-url http://127.0.0.1:18440 --model qwen4-av --tokenizer "$TARGET"   --dataset-name random --random-input-len 1024 --random-output-len 256   --num-prompts 16 --max-concurrency 8 --temperature 0 --ignore-eos
curl -f -X POST http://127.0.0.1:18440/stop_profile
```

Use the [service profiling guide](../../../docs/source/developer_guide/performance_and_debug/service_profiling_guide.md)
to inspect the traces per rank. Correlate target/draft timelines with graph
shape and identify HCCL, QLI/GBSA, copies and host synchronization. The
profiler is a diagnostic workload and its latency is excluded from the
primary comparison.

## 6. Interpret and preserve results

- `runs.csv` has one row per measured run with throughput, TTFT, TPOT,
  draft and accepted tokens, acceptance rate and verified-token metrics from the pinned benchmark JSON. An empty or incoherent
  speculative counter result is a failed experiment. Raw metrics snapshots
  retain all counters for diagnostics.
- `summary.csv` provides medians and sample standard deviations of run
  throughput, median/p95 TPOT and median TTFT.
- Each case contains benchmark JSON and console logs, server logs and exact
  serving command. The root contains experiment parameters.
- `steps.csv` in the separate diagnostic runs records budgets and dispatch
  shapes. Compare admitted versus scheduled candidates, and actual versus
  padded target tokens. A smaller admitted budget alone may not reduce the
  padded shape or the target time.
- Compare AV to the best fixed K for each workload. Check output correctness
  first, then throughput and tail latency. Investigate regressions with the
  profiler before tuning the estimator. Record accuracy, acceptance and
  per-position metrics from the raw snapshots as applicable.

If the service exits or stalls, inspect its case log, verify the installed
source revision and checkpoint target layers, available memory, group
capability checks and graph capture. The benchmark stops on a failed service
or incomplete request run and preserves the previous case results. Restart
using a new result directory after resolving the error.

This runbook and the experiment worker are temporary development material.
After collecting correctness and performance evidence, attach the results to
PR #27959 and remove or consolidate the experiment-only material as part of
the reviewed production implementation.
