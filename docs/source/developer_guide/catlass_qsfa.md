# CATLASS FP8 sparse attention

The optional CATLASS QSFA backend implements paged FP8 sparse attention on Ascend
950DT (architecture 3510). Install the pinned DSL version in the serving
environment:

```bash
pip install ascend-catlass==2.3.0
```

The same dependency is available through the `vllm-ascend[catlass]` extra.
Enable it with `--kv-cache-dtype fp8` and
`--additional-config '{"ascend_fusion_config":{"fusion_ops_catlass_qsfa":true}}'`.
The option defaults to `false`. Enabling it on eligible hardware with a missing
or different DSL version raises an installation error during metadata-builder
initialization.

Each node logs `Executing CATLASS FP8 sparse attention.` after its first
successful CATLASS dispatch. This confirms execution, rather than just configuration.

## Supported inputs and fallback

The backend accepts causal prefill, chunked prefill, decode and mixed batches
with TP1 and DCP1, including speculative verification labeled as chunked prefill.
PCP is supported after the existing KV exchange. Eligibility follows the tensor
and cache contract, rather than a model-name allowlist:

- BF16 latent queries `[T, 64, 512]` and rotary queries `[T, 64, 64]`.
- A contiguous FP8 E4M3FN cache `[pages, 128, 1, 656]`. Each record contains
  512 FP8 latent bytes, 64 BF16 rotary values and four FP32 dequantization scales.
- INT32 sparse indices `[T, 1, 2048]`, INT32 page tables, sequence lengths and
  cumulative query offsets on the same NPU.
- Variable query lengths, empty requests and trailing PCP/graph padding.
  Live requests require positive KV lengths. At most 1,280 pages (163,840
  tokens) per request.

The result is BF16 `[T, 64, 512]`. Unsupported geometry or dtypes,
oversized sequences and explicit block-table overrides
use the existing DeviceOperator path. No TileLang dependency or dispatch is
introduced.

PCP prefill reuses the indexer's global causal sparse indices and the complete
KV cache after exchange. The query offsets describe rank-local rows; selected
indices already exclude keys after each query's actual position. The kernel
retains the same right-aligned causal mask as DeviceOperator. Padding does not
extend the last request's query length. The kernel skips trailing padded query
and index rows and writes zero output for those rows, preserving the allocated
shape required by PCP collectives.

When decode metadata also includes trailing dummy request slots, eager MTP
dispatch takes views of the live prefix of the existing page tables, sequence
lengths and device query offsets. Dummy request boundaries do not become live
queries, and this trimming introduces no device-to-host synchronization.

The fast softmax path guards positive scores above 32, nonfinite denominators,
and nonempty heads whose denominator is below `2**-90`. A negative score below
-32 alone does not trigger replay: its tiny probability may be negligible beside
the other keys. The denominator check protects heads where underflow would
affect the result, while empty sparse selections retain zero output.
Multi-query cores record this guard separately for each query and replay
only affected queries with stable online softmax. A single outlier therefore
does not replay all queries assigned to that core. Guard flags are refreshed on
each invocation, including graph replay; padded queries do not trigger replay.
The guard workspace uses 64 bytes per allocated query plus 64 bytes per active
core. Inputs where every query needs stable softmax still pay the replay cost.

## Graph capture and compilation

Both eager execution and decode graph capture use the same kernel. Graph
capture requires the full configured page-table width to fit within 1,280
columns. Larger tables use the existing backend because a captured kernel
cannot fall back when sequence lengths grow during replay. The kernel reads
live device query boundaries during replay, including empty padded requests and
changes to the total live prefix. An entirely padded allocation produces zero
output; padded log-sum-exp values are negative infinity when requested.

The metadata builder supplies existing CPU query offsets so dispatch avoids a
device-to-host readback. Compiled executors are cached per process and device
for the finite launch variants. A file lock serializes cold compilation across
PCP processes sharing a CATLASS cache directory; CATLASS 2.2.1 does not provide
that locking itself. Compilation and launch occur on the current NPU stream.

## Validation

CPU dispatch and fallback tests:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/attention/test_catlass_qsfa.py
```

On an idle Ascend 950 device, run the numerical, graph-replay and concurrent
cold-compilation tests:

```bash
pytest -q tests/e2e/pull_request/one_card/test_catlass_qsfa.py
pytest -q tests/e2e/pull_request/one_card/test_catlass_qsfa_prefill.py
pytest -q tests/e2e/pull_request/one_card/test_catlass_qsfa_padding.py
pytest -q tests/e2e/pull_request/one_card/test_catlass_qsfa_selective_replay.py
pytest -q tests/e2e/pull_request/one_card/test_catlass_qsfa_negative_guard.py
```

These tests compare prefill and decode output with a PyTorch reference and
prefill output with the native NPU operator, exercise ragged
requests and page tables wider than 1,024 columns, and replay changed request
boundaries. Prefill cases include 40k KV context and 2,048 local query rows with
PCP head/tail query partitions. Padding tests poison unused queries and sparse
indices, compare valid rows with unpadded execution, and replay graphs with
changing live prefixes and entirely empty batches. Selective replay tests inject
outliers in either AIV's heads, check query guard flags and an FP32 reference,
and replay changed outliers and poisoned padding. Negative-tail tests check both
AIV halves in single-wave decode and multi-wave prefill, including harmless
negative outliers, whole-head underflow and empty selections. Model accuracy and paired
latency/throughput measurements remain necessary before claiming a performance
improvement for a deployment.
