# DeepSeek V4.1 fusion validation

The implementation and tests are available as complete repository files:

| Purpose | Source |
| --- | --- |
| Indexer RMSNorm/bias/RoPE/INT8 cache publication | `vllm_ascend/ops/triton/indexer_k_fusion.py` |
| C2 pooling with RMSNorm/bias | `vllm_ascend/ops/triton/compressor/compressor_triton.py` |
| Production integration | `vllm_ascend/models/deepseek_v41/indexer.py`, `compressor.py` |
| Device accuracy, scale preservation and graph replay | `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_k_fusion.py` |
| Launcher validation and model dispatch | `tests/ut/ops/test_indexer_k_fusion.py`, `tests/ut/models/test_deepseek_v41_indexer_k_fusion.py` |
| Warmup registration and signature coverage | `tests/ut/model_executor/warmup/test_jit_warmup_indexer_k_fusion.py`, `test_jit_warmup_c2_pool.py` |
| Operator benchmark | [benchmark_deepseek_v41_fusions.py](benchmark_deepseek_v41_fusions.py) |
| Benchmark orchestration tests | `tests/ut/benchmarks/test_deepseek_v41_fusions.py` |

## 1. Prepare the environment

Use the same prepared Ascend container and installed vLLM revision for all
comparisons. Record the model checkpoint/revision, quantization, TP/PP/PCP,
speculation and graph settings, device product and software versions. Check
that Python imports the intended vllm_ascend checkout. The commands below
assume the repository root, an installed compatible Ascend native extension,
torch_npu and triton-ascend, and a real checkpoint config.json.

```bash
mkdir -p results/dsv41-fusions
npu-smi info > results/dsv41-fusions/hardware.txt
python -m pip freeze > results/dsv41-fusions/packages.txt
git rev-parse HEAD > results/dsv41-fusions/revision.txt
python -c 'import vllm_ascend; print(vllm_ascend.__file__)'
```

Preserve the exact serving command and config.json separately. Do not use
dummy weights for model quality evaluation. Supplying real dimensions to the
operator tests does not mean that the complete model has been evaluated.

## 2. Run correctness checks first

Benchmark-orchestration tests use only Python's standard library and can run
without the full vLLM/NPU test environment:

```bash
python tests/ut/benchmarks/test_deepseek_v41_fusions.py -v
```

Run the production integration tests in a fully prepared repository UT
environment:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/test_indexer_k_fusion.py \
  tests/ut/models/test_deepseek_v41_indexer_k_fusion.py \
  tests/ut/model_executor/warmup/test_jit_warmup_indexer_k_fusion.py \
  tests/ut/model_executor/warmup/test_jit_warmup_c2_pool.py \
  tests/ut/benchmarks/test_deepseek_v41_fusions.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/models/test_deepseek_v41_cache.py \
  tests/ut/attention/test_dsa_v41_cp.py
```

Run device acceptance on each applicable hardware family:

```bash
set -o pipefail
python -m pytest -sv \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_k_fusion.py \
  --dsv41-model-config /path/to/DeepSeekV4.1/config.json \
  --junitxml=results/dsv41-fusions/device.xml \
  2>&1 | tee results/dsv41-fusions/device.log
```

This includes bias, physical layouts, native INT8 equality, FP16 scales,
small nonzero scale preservation, dequantization, C2 incomplete/padded rows,
ring state and graph replay with changed slots. On A5, ordinary-cache
indexer cases are skipped; C2 runs. A5 packed/folded publication and full
production PCP behavior also need their model/integration checks.

## 3. Measure each operator separately

```bash
python benchmarks/benchmark_deepseek_v41_fusions.py \
  --model-config /path/to/DeepSeekV4.1/config.json \
  --operation both \
  --tokens 1 16 128 1024 \
  --bias-dtypes none bf16 fp32 \
  --c2-modes ring gather \
  --requests 1 --c2-start 1 \
  --warmup 5 --rounds 20 --device 0 \
  --output results/dsv41-fusions/operators.json
```

Token counts above are examples. Replace them with observed workload sizes.
For C2, --requests and --c2-start select a balanced synthetic metadata layout;
use multiple invocations to cover observed request counts, odd/even starts and
ring wrap. For example, a start of 31 crosses the 32-row ring boundary. Each
token count must be at least the request count. Gather mode supplies synthetic
gathered predecessors; it does not measure distributed PCP communication.

The benchmark reads D/R/head_dim/epsilon from config.json (including nested
text_config). Inputs and metadata are synthetic. It does not load model weights.
Pointer dtypes are BF16 projections/weights, FP32 angles, INT32 slots and the
selected bias dtype for Indexer; C2 uses FP32 projections/ring and BF16 weights.

Comparisons:

- Indexer baseline: native RMSNorm, optional in-place bias, the production
  partial-RoPE adapter, native dynamic quantization and two production scatters.
  Fused: the public ordinary-cache wrapper. Both exclude wk GEMM.
- C2 baseline: projected pooling followed by native RMSNorm and optional
  in-place bias. Fused: projected pooling with norm/bias. Both exclude projection
  GEMMs and use identical initial ring state and controls.

Every case checks outputs before measuring. INT8 and ring-state comparisons
are exact. Indexer scales must remain positive and satisfy a strict relative
comparison with zero absolute tolerance on these random normal inputs.
C2 uses the documented BF16 combined-tolerance and maximum-error gates.
Incorrect results abort measurement.

The script excludes first-call compilation via validation/warmup, restores
state outside timing, synchronizes before events and uses ABBA ordering.
Each round yields two samples per implementation. JSON includes raw samples,
median/p95 microseconds, speedup (baseline/fused), latency reduction, model
config hash, imported implementation paths/hashes and software/device metadata.
There is no automatic speedup pass threshold. Repeat runs and report variance.

These timings are eager NPU event measurements of single calls. They include
the multi-operation submission gaps in the original path and are not ACL
graph replay latency or end-to-end TTFT/TPOT. A5 skips the inapplicable ordinary
indexer benchmark and reports that skip explicitly.

## 4. Model performance and quality

The unfused baseline is the PR base, 4872e417af49c3a8b28747a79681dc42514ca65e.
The earlier PR head d241afc already contains both fusions, so it is not an
unfused baseline. Use separate compatible checkouts/environments and identical
deployment settings, preferably in baseline/candidate/candidate/baseline order.

Keep the known-working DeepSeek V4.1 serving command. Run the same frozen
request set with the same input/output lengths, arrival rate, concurrency,
cache policy, speculation and graph mode. Warm up before timed requests.
Record throughput and TTFT/TPOT/ITL distributions, failures and memory use.
Use the repository [benchmark guide](README.md) and the installed vLLM CLI.

For model quality, use the repository [AISBench guide](../docs/source/developer_guide/evaluation/using_ais_bench.md)
and [DeepSeek V4.1 guide](../docs/source/tutorials/models/DeepSeek-V4.1-Flash.md).
Run the same frozen GPQA evaluation set, prompt/chat template, output budget,
answer extraction and generation settings for baseline and candidate. Save
per-question predictions, extracted answers, scores, failures and truncations.
When sampling is enabled, use repeated runs and report uncertainty. Do not
replace model quality with speculative acceptance counts or an isolated
operator pass. This script does not implement a model-quality evaluator.

## 5. Warmup compilation evidence

The logical warmup domains are 12 Indexer keys and 14 C2 keys per applicable
dimension/layout configuration. They are not measured backend compilations.
Run a fresh process with a separate Triton cache directory for a cold-cache
trial, then restart with the same directory for a warm-cache trial. Preserve
the deployment's other caches/settings and record any additional cache layers.

Instrument the deployed Triton version in each worker/rank to distinguish
JIT misses, disk artifact loads and backend compilation. Record signatures,
constexpr values, pointer dtypes/alignment, options and loaded source hashes.
Record actual tensor dimensions/strides and cache layout outside timed runs.
Separate dummy runs, explicit registry warmup, graph capture and serving.
The worker orders these in compile_or_warm_up_model; existing warmup logs alone
do not establish per-kernel backend compilation counts. Tracing should be
disabled during performance measurement. No new serving tracing option or
compilation-count collector is added by this benchmark.

| Phase | Indexer JIT misses / disk loads / backend builds | C2 JIT misses / disk loads / backend builds |
| --- | --- | --- |
| Dummy runs | Fill from actual worker trace | Fill from actual worker trace |
| Explicit warmup | Fill from actual worker trace | Fill from actual worker trace |
| Graph capture | Fill from actual worker trace | Fill from actual worker trace |
| Serving | Fill from actual worker trace | Fill from actual worker trace |

Report uncovered serving specializations with their shapes, alignment and
options. CPU mocks, test-case counts, elapsed startup time and cache-file
counts are insufficient to fill this table.
