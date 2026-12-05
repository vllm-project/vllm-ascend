# TileLang GDN RecoverSSM on Ascend A5 and A3

RecoverSSM retains a checkpoint and compact replay records instead of storing a
full SSM state for each speculative token. Verify produces output and replay;
after sampling, Plan, Compact and Commit persist the accepted state. This trades
recovery work for cache capacity; kernel speed alone does not establish a model
throughput gain.

## Supported integration targets

| Target | State / activations | Tensor parallelism | Speculation |
| --- | --- | --- | --- |
| A3 Qwen4Exp (Flash Next) | BF16 checkpoint, activations and conv | TP2 (local HK/HV = 8/24) | MTP3 |
| A5 Qwen4Exp (Flash Next) | BF16 or FP32 checkpoint, BF16 activations/conv | Must divide GDN K/V head counts | MTP3 |

K/V head dimensions are 128 and replay records are FP32. A3 FP32 (Qwen3.5-397B)
TileLang adaptation is split into a follow-up PR and currently falls back to
Triton automatically. Validate each target against its own Off and Triton baselines.

TileLang is selected automatically at layer initialization whenever `--use-replayssm`,
MTP3, a supported Ascend A3/A5 geometry, and a TileLang package are present,
falling back to Triton otherwise. Set `VLLM_ASCEND_GDN_RECOVERSSM_BACKEND=triton`
to force Triton for A/B comparison. Use identical checkpoint precision in every
comparison group.

```text
# A3 Next TP2 or A5 Next: BF16 state (TileLang auto-selected)
--use-replayssm --mamba-ssm-cache-dtype bfloat16
```

These are configuration fragments, not complete deployment commands. Existing
constraints remain: BF16 activations, PP=PCP=DCP=1, and MooncakeConnectorV2 or
MooncakePullConnector for PD. With prefix caching use Mamba `align`; without it
use `none`. This implementation does not enable additional parallel modes.

## Boundaries and extension points

- `device/hardware_profile.py` declares `GDNRecoverSSMTileLangFamily` (`A3` /
  `A5` / `NONE`) so shared business logic never branches on device-name strings.
- `models/qwen_gdn_recoverssm.py` synthesizes a model-agnostic
  `GDNRecoverSSMContract` from model/TP/cache config and validates compile-time
  geometry via `ops/tilelang/gdn_recoverssm/contract.py` before worker execution.
  The default Triton path remains unchanged.
- `models/qwen4_exp/` owns Next-specific pooled cache layout, PLE and QSA-only
  MTP config isolation. Target recovery flags must not leak into PLE or draft
  cache builders; copying a draft config must not mutate the target.
- `models/qwen_gdn_recoverssm_backend.py` resolves `GDNRecoverSSMOps` (verify,
  commit binder, and explicit verify capability flags such as
  `supports_fused_norm`, `needs_exp_a_log`, and `needs_step_meta`) once at
  layer initialization. `attention/gdn.py` consumes capability flags only.
- `ops/tilelang/qwen/gdn_recoverssm/` holds the model-agnostic TileLang operator
  package for Qwen model families, aligned with `ops/tilelang/` and `ops/triton/`:
  - `contract.py` / `dispatcher.py` define shared ABI constants and dispatch by
    `(GDNRecoverSSMTileLangFamily, GDNRecoverSSMContract)`.
  - `a5/` contains Ascend 950 kernels (`tilelang.ascend.language`,
    `target="ascend"`), keeping BF16 fast-path and FP32/strided SIMT boundaries.
  - `a3/` contains Ascend 910C kernels (`tilelang.language`, `target="ascendc"`,
    `platform="A3"`): one unified dynamic multilayer BF16 Compact kernel,
    unified Commit entry (BF16 backward and FP32 forward), and unified Verify
    entry (BF16 Cube+Vector with optional fused norm and FP32 Vector).
- A pure speculative batch can write Verify output and gated RMSNorm directly
  to the attention output. Mixed or unsupported inputs run the layer's ordinary
  norm once. Reloading weights refreshes the derived FP32 exp(A_log) in place
  to preserve graph-captured addresses.

## Same-stream execution

Commit runs synchronously on the caller's stream before subsequent MTP work.
There is no dedicated recovery stream, event scheduler, core-limit setting, or
dynamic cross-group merge. Every cache group retains its own page table and
address descriptors, even when groups share accepted-token counts. Align
boundary postprocessing still follows Commit on the same stream. Optional
synchronous Commit Graph capture is deferred to a follow-up PR to keep this
integration minimal on shared worker and graph code.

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
