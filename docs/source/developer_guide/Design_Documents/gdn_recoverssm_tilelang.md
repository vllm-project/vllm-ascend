# TileLang GDN RecoverSSM on Ascend A5 and A3

RecoverSSM retains a checkpoint and compact replay records instead of storing a
full SSM state for each speculative token. Verify produces output and replay;
after sampling, Plan, Compact and Commit persist the accepted state. This trades
recovery work for cache capacity; kernel speed alone does not establish a model
throughput gain.

## Supported integration targets

| Target | State / activations | Tensor parallelism | Speculation |
| --- | --- | --- | --- |
| A5 Qwen4Exp (Flash Next) | BF16 or FP32 checkpoint, BF16 activations/conv | Must divide GDN K/V head counts | MTP3 |
| A3 Qwen3.5-397B-A17B | Explicit FP32 checkpoint, BF16 activations/conv | TP4 or TP8 (local HK/HV = 4/16 or 2/8) | MTP3 |

K/V head dimensions are 128; replay records are FP32. Historical end-to-end
evidence covers A5 Next with BF16 state and TP2, and A3 397B with FP32 state,
P TP8 / D TP4. Other admitted A5 shapes are tensor-kernel contracts, not a claim
that every deployment has been benchmarked. A3 Next and Qwen3.6-35B are not
enabled by this optional integration.

Use the same explicit state precision in each performance/accuracy group:

```text
# A5 Next: BF16 state as in the measured baseline
--use-replayssm --mamba-ssm-cache-dtype bfloat16
--additional-config '{"gdn_recoverssm_backend":"tilelang"}'

# A3 397B: auto can resolve to BF16 and is intentionally rejected
--use-replayssm --mamba-ssm-cache-dtype float32
--additional-config '{"gdn_recoverssm_backend":"tilelang"}'
```

These are configuration fragments, not complete deployment commands. Existing
constraints remain: BF16 activations, PP=PCP=DCP=1, and MooncakeConnectorV2 or
MooncakePullConnector for PD. With prefix caching use Mamba `align`; without it
use `none`. This implementation does not enable additional parallel modes.

## Boundaries and extension points

- `models/qwen_gdn_recoverssm_config.py` validates the optional model/hardware
  combination before worker execution. The default Triton path remains unchanged.
- `models/qwen4_exp/` owns Next-specific pooled cache layout, PLE and QSA-only
  MTP config isolation. Target recovery flags must not leak into PLE or draft
  cache builders; copying a draft config must not mutate the target.
- `ops/gdn_recoverssm_backend.py` chooses Verify and binds the Commit callable
  once at layer/cache initialization. It translates cache ownership into tensor
  arguments; operator modules do not import model or worker contexts.
- `ops/tilelang_recoverssm/` contains A5 kernels. The BF16 four-token fast path
  and FP32/strided fallback retain their own precision boundaries.
- `ops/tilelang_recoverssm_a3/` retains the A3 397B FP32 implementation, including
  the measured Q/K normalization/rounding boundary. Its recovery chain uses the
  existing Triton Plan plus TileLang Verify/Compact/Commit; it is not described
  as an entirely TileLang chain.

To add A3 Next, implement and numerically validate its local head ratio 3 and
checkpoint layout behind the same Verify/bound-Commit interface, then extend
model admission and tests. Do not route it into the 397B ratio-4 kernel by simply
removing a model check. The cache, metadata, commit and PD lifecycle can be reused.

## Same-stream execution and optional recovery graphs

Commit runs on the caller's stream before subsequent MTP work. There is no
dedicated recovery stream, event scheduler, core-limit setting, or dynamic
cross-group merge. Every cache group retains its own page table and address
descriptors, even when groups share accepted-token counts.

Optional synchronous graph replay is selected with:

```text
--additional-config '{"gdn_recoverssm_backend":"tilelang","gdn_recoverssm_execution_config":{"capture_commit":true}}'
```

`capture_commit` defaults to `false`. Graphs include all group jobs in sequence,
not a merged physical cache. Accepted counts are staged once per replay. Startup
uses a temporary NULL-page cache to measure graph memory, releases its contexts,
deducts the measured footprint plus 150 MiB from the KV budget, then captures
against real cache owners. Only int32 accepted-count buckets are prepared.
An unexpected runtime signature uses same-stream eager execution with a warning;
it never captures a new graph during a request. Align boundary postprocessing
still follows Commit on the same stream.

Mooncake publishes only persistent convolution and checkpoint views. Replay is
decoder-local. The original three-view runner descriptor and its pooled page
pitch remain intact; transfer address planning also handles unequal P/D TP.

## Validation and performance interpretation

CPU tests exercise tensor layouts, independent group pages, padded/empty requests,
startup graph lifecycle and budgeting, early model/precision rejection, PLE/draft
isolation, and persistent PD address copies. NPU execution is not implied by CPU
tests or syntax validation. Hardware correctness coverage is provided in:

- `tests/e2e/nightly/single_node/ops/singlecard_ops/test_tilelang_gdn_recoverssm.py`
- `tests/e2e/nightly/single_node/ops/singlecard_ops/test_tilelang_gdn_commit.py`
- `tests/e2e/nightly/single_node/ops/singlecard_ops/test_qwen35_recoverssm_tilelang_a3.py`

For model validation, compare Off and TileLang with identical weights, state
precision, natural-text input, sampling and graph buckets. Warm up all exercised
shapes before measurement. Measure MTP accepted/draft counter deltas rather than
inferring acceptance from timing. Keep performance runs separate from short trace
runs. Report same-concurrency overhead separately from capacity/throughput at the
chosen TPOT limit, including actual decode concurrency and cache preemptions.
