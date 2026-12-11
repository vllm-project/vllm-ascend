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
NPU page-reading cases use page sizes 64/128, six queries and 2048 candidates,
including duplicate/reordered pages and invalid selections. Test execution is
pending at draft creation:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_c8_cache.py
```

Whole-model qualification uses real P W4A4 / D W4A8, official AISBench stable
performance and complete AIME/GPQA; operator tests alone cannot supply model
scores or a throughput improvement claim.

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.cache import gather_c8_rows

# cache: contiguous packed bytes; table: per-request physical pages.
rows = gather_c8_rows(cache, table, block_size, logical_positions)
```
