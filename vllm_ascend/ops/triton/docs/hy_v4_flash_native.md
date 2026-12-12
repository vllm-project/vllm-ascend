# HY4 native operator family

## Description

- **Function**: HY4-native MLA, packed FP8 KV access, sparse page selection,
  normalization/rotary fusion, iHC and model-input preparation.
- **Formula**: Sparse MLA is softmax of FP32 scaled QK logits plus the learned
  zero-value sink, followed by FP32 PV and BF16 projection. IndexPool preserves
  the checkpoint's gated pooling, transform, FP8 rounding and causal group/tail
  selection. Exact formulas and wrappers remain those of #24524.
- **Algorithm flow**: Prepare request-local positions/hashes, write packed cache
  rows, select completed groups and causal tails, gather or directly address the
  selected C8 pages, compute attention, then apply gated projections/residuals.
- **Supported modes**: The native C8/MXFP and CATLASS paths target Ascend 950PR/DT.
  A2/A3 are unqualified. Target graph and eager Prefill are separate execution
  modes. Compatibility is determined by each retained public launch wrapper.

## Parameters

| Module | Inputs / attributes | Outputs | Dtype and format |
| --- | --- | --- | --- |
| `attention_ops.py` | MLA queries, selected KV/indices, sinks and scale | attention context / normalized projections | BF16/FP32, with packed C8 native branches |
| `cache.py` | packed rows, page tables, logical selections and page geometry | selected KV, QK, or stable-packed views | uint8 C8, BF16 rotary and FP32 group scales |
| `indexpool_ops.py` | query/head weights, pool pages and visibility | causal logical token IDs / updated pool rows | BF16/FP8 and INT32/INT64 indices |
| `ihc.py` | channel states, norms, gates and residuals | iHC state / combined head | BF16 with FP32 reductions |
| `prepare.py` | token IDs, request boundaries, histories and layout constants | request-local hashes / embedding metadata | integer-exact metadata |
| `rope.py` | positions, rotary geometry and Q/K projections | three-axis positions / rotated Q/K | integer positions, BF16 projections |
| `vocab.py`, `moe.py` | shard/expert boundaries and model tokens | local vocabulary/expert masks | integer indices, BF16/FP32 values |
| `window_flash256.py` | supported SWA query/cache/metadata layout | expanded-window context | 256-wide native layout |

## Constraints

Wrappers retain their source dtype, stride, device, alignment, batch and geometry
checks. Packed C8 is 512 FP8 latent bytes, 64 BF16 rotary elements and four FP32
scales; target rows also carry the existing indexer/position sidecar. Logical and
physical pages are distinct and must be translated through the correct per-rank
table. Invalid candidates and inactive requests stay masked. The verified C8
batch-selection policy is not generalized by this split.

NPU-only public wrappers select supported paths before launching kernels.
Mutating operators write only the caller-provided cache/input/output regions;
read-only mapped Engram rows and target KV used by DFly are owned by the two
prerequisite PRs. Graphs require executor-owned stable buffers and explicit
capture/replay qualification. JIT specializations follow existing dimensions,
strides, dtypes and constexpr geometry; this split does not change tiling or
introduce a new startup warmup registry.

## Origin and differences

All kernel bodies originate from HY4 PR #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`; no new numerical kernel is designed
here. Model imports are renamed to the native entry points. Existing Engram and
DFly kernels are reused rather than included again. This is model-specific
integration, not a replacement of an upstream vLLM kernel in the global override
table. Accuracy and performance must be established for the new composition.

## Test cases

CPU reference/layout suites live under `tests/ut/models/test_hy_v4_flash_*.py`.
The independent host-wrapper suite under
`tests/ut/ops/triton/hy_v4_flash/` also runs without the target-model prerequisite.
It covers rejected/preallocated outputs, empty input, cache-writer dispatch
thresholds, buffer ownership, strided RoPE copies, C8 page eligibility and
IndexPool batch sizes beyond one metadata program. CPU launch mocks establish
host contracts only; they do not establish compiled-kernel numerical accuracy.

The canonical NPU references are in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py`.
The PR entry point imports those same cases, avoiding divergent copies, and is
registered on the A5 runner with an estimated duration. The existing C8 gather
suite separately covers page sizes 64/128, six queries and 2048 candidates.

| Family | Real shapes and boundary cases | Independent reference |
| --- | --- | --- |
| C8 write | 1/48/96/256/512/1024 rows, 1000-byte target rows, 512 FP8 latent values, 64 BF16 rotary values, four FP32 scales | CPU byte concatenation, optional BF16 RMSNorm output, one/three position axes, repeated writes and untouched slots |
| C8 QK / compact read | 6x4x2048, 48x8x512 and 96x16x33 query/head/candidate shapes; permuted physical pages, duplicate IDs, internal holes, fully masked requests | CPU FP8 conversion and scale broadcast, logical-to-physical address calculation, dense FP32 QK and stable compaction |
| Paged IndexPool metadata | B1/B8/B16/B32/B129, six verification rows, non-unit position strides, group boundaries 2043/2044/2048 and position 133119 | CPU causal group filtering/sorting, four-token expansion, dense-prefix and tail handling |
| iHC | 1/48/96/192 tokens, four channels, hidden size 3072 | CPU FP32 gate arithmetic, sigmoid and weighted channel reduction, explicit BF16 rounding and residual output |
| First iHC | 1/48/96 tokens, invalid/padded vocabulary IDs and strided hidden rows | CPU gate-table lookup, ordered FP32 accumulation and residual construction |
| RoPE packing | 1/48/96 tokens, 4/32/128 query heads and 64 rotary channels | Exact CPU concatenation/copy, with input immutability and the singleton no-copy decision |
| Vocab / local MoE mask | 1/48/96/513 rows; original/added shard boundaries, padding and signed expert IDs | Exact CPU shard arithmetic and local-expert masking, including output dtype conversion |

Movement, packed bytes, masks, indices and scales are compared exactly.
Floating arithmetic uses the shared quality bar: at least 99% of elements meet
the combined tolerance, and all elements meet the maximum-error limit. BF16
uses rtol/atol `2**-6`, max error 1; FP32 uses rtol `2**-10`, atol `2**-16`, max
error 0.01. No production wrapper or kernel is replaced during NPU comparisons.

Run CPU contracts and both hardware entry points from the repository root:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_c8_cache.py
```

Whole-model qualification uses real P W4A4 / D W4A8, official AISBench stable
performance and complete AIME/GPQA; operator tests alone cannot supply model
scores or a throughput improvement claim.

### Specialization and mutation review

This testing follow-up adds no kernel, override, warmup registration or runtime
configuration. Existing wrappers keep their grid choices and compile options.
Writer variants retain token-count tiles, indexer/norm presence and row/position
geometry. QK retains head/candidate tiles and the query/candidate geometry;
IndexPool retains query count, visibility strides and group geometry. RoPE/iHC
retain widths, channels and strides. Runtime scalars already marked
`do_not_specialize` stay unchanged. The tests exercise both writer implementations
and multi-program IndexPool grids without changing that specialization domain.

Writers mutate only selected cache rows; normalized keys use separate output
storage. Readers, compactors, iHC, RoPE and masking wrappers allocate outputs or
reuse explicitly supplied outputs. Repeated-write and preallocated-output cases
check these effects across invocations. Cold compilation, cache restoration and
steady model performance still require separate measurements; numerical E2E
timings must not be reported as an ITL improvement.

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.cache import gather_c8_rows

# cache: contiguous packed bytes; table: per-request physical pages.
rows = gather_c8_rows(cache, table, block_size, logical_positions)
```
