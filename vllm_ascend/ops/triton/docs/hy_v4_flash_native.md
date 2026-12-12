# HY4 optimized operator family

## Description and ownership

This split adds iHC, local vocabulary/expert masking and optimized target input
preparation. Shared attention, C8 cache access, IndexPool, Engram hashes and
common RoPE kernels are owned by prerequisite PR #25711. They are imported
rather than copied. CATLASS attention is under `ops/catlass/hy_v4_flash`.

| Module | Inputs | Outputs and dtype |
| --- | --- | --- |
| `ihc.py` | channel states, norms, gates and residuals | BF16 states and FP32 gates/reductions |
| `vocab.py` | token IDs and vocabulary shard boundaries | integer local indices and masks |
| `moe.py` | selected expert IDs, expert map and routing weights | masked BF16/FP32 weights |
| `native_inputs.py` | token IDs, embedding table, preallocated output; request mapping, positions and RoPE tables | strided embedding output; integer three-axis positions |

The iHC reference applies FP32 gate arithmetic, sigmoid and weighted channel
reduction, followed by explicit BF16 rounding. Local vocabulary and expert masks
use exact shard/routing arithmetic. Target embedding maps discarded negative
speculative IDs to row zero. Prefill positions read the multi-axis table only
for non-linear prefill requests; linear text and decode use absolute position
plus the request delta. Both input wrappers preserve output padding.

## Contracts and integration

Production callers use public wrappers. Embedding eligibility is checked by
ModelState: one TP rank, unquantized registered embedding, valid device/dtype,
compatible shapes and positive strides. Callers supply valid nonnegative IDs
below the table size; discarded negative IDs retain the original row-zero rule.
RoPE preparation uses the existing executor-owned positions, request mappings,
staged tables, deltas and linear flags. The wrapper changes no allocation or
request lifetime. PP and multimodal handling remain model adapters.

The wrappers target Ascend 950PR/DT. A2/A3 execution is unqualified. iHC reads
its source tensors and returns new results. Vocabulary/expert masks return new
outputs. Input preparation writes only active output rows; untouched padding and
strided backing columns are covered by tests. No shared cache writer is added.

All numerical kernel bodies originate from #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`. The two native input kernels are
moved to this module without changing their bodies or launch options. This is
model-local integration, not a global upstream kernel override. No new runtime
configuration, warmup registry or tiling policy is introduced.

## Specialization

Existing constexpr widths, strides, channel geometry and compiler options are
preserved. Embedding uses one grid row per token and 256-column tiles. Prefill
positions use one program per mapping entry and 1024-token tiles, preserving the
original three-axis stride. Changes in these values, pointer dtype/alignment or
compiler options can compile a new specialization. Tensor contents and grid
changes alone do not. Cold compilation and steady model performance require
separate measurements.

## Tests

CPU contracts cover native wrapper launch grids, empty embedding inputs,
strided outputs and position-buffer extent. Model suites cover CATLASS dispatch,
causal lengths, graph selection and fused execution. Shared cache/IndexPool and
Engram tests remain in #25711 rather than duplicated in this PR. CPU mocks do not
establish compiled-kernel accuracy.

| NPU family | Shapes and boundaries | Independent reference |
| --- | --- | --- |
| iHC | 1/48/96/192 tokens, four channels, hidden 3072 | FP32 gates/reduction with explicit BF16 rounding and residuals |
| First iHC | 1/48/96 tokens, padding IDs and strided hidden rows | CPU gate-table lookup and ordered accumulation |
| Vocabulary / local expert mask | 1/48/96/513 rows, shard ends and signed expert IDs | Exact CPU shard arithmetic and masking |
| Target embedding | 1/48/96 tokens, discarded IDs, hidden 3072, strided outputs | Exact CPU table lookup, untouched padding and backing columns |
| Prefill positions | 1/48/96 tokens per request, permuted mapping, text/multiaxis/decode | Exact CPU position construction and untouched output padding |

The canonical nightly file supplies the registered A5 PR entry point:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/test_native_inputs.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

Integer results and movement are exact. Floating comparisons require at least
99% of values within combined relative/absolute tolerance and all values within
the maximum error. BF16 uses rtol/atol `2**-6`, max error 1; FP32 uses rtol
`2**-10`, atol `2**-16`, max error 0.01. Tests invoke production wrappers.
Operator passing does not supply a whole-model score or an ITL improvement.
