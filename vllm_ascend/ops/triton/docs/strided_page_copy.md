# Strided page gather and scatter

## Description

- **Function**: copy selected logical pages directly between a strided cache
  and a fresh contiguous scratch tensor. This experimental operator has no
  validated device or performance claim yet; production callers default off.
- **Formula**: gather `scratch[i,...] = cache[index[i],...]`; scatter
  `cache[index[i],...] = scratch[i,...]`.
- **Algorithm flow**: iterate selected-page tiles with a physical vector-core
  scale one-dimensional grid. Each program advances by the grid size. Dense
  page interiors use direct linear addresses; ordered positive inner strides
  use logical coordinate decomposition. Copy bits as uint16/uint32.
- **Supported modes**: eager candidate only. Atlas hardware and compiler
  compatibility await real validation; graph capture is not qualified.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache | input for gather, output for scatter | Privately owned nonoverlapping pages | BF16/FP32 | Rank 3 or 4, ordered positive strides |
| indices | input | In-range page IDs; distinct for scatter | INT32/INT64 | Rank 1, positive stride |
| scratch | gather output, scatter input | Exact selected-page snapshot | Same as cache | Contiguous `[len(indices), *cache.shape[1:]]` |

## Constraints

Inner axes and pages must not overlap. Page and inner-axis padding are allowed.
Source indices may repeat; scatter destinations must be distinct. Indices must
be in range; bounds masks prevent invalid memory access but are not a substitute
for the caller's index/ownership contract. Empty selections make no launch.
Scratch must not share storage with cache or indices. The selected device must
report a positive vector core count; no fixed SoC count is assumed.

Complete every source gather before starting any related scatter. Stream launch
order supplies the global boundary for permutations; no host synchronization is
introduced. Copying preserves integer bit patterns, including signed zero and
nonfinite payloads. The caller owns fallback: metadata eligibility can be tested
with `can_copy_strided_pages`, while direct unsupported calls raise before
cache writes. No PyTorch tensor-computation fallback exists in the primitive.

## Origin and Differences

- **Origin**: new selected-page data movement primitive. The reference is
  `index_select(0, indices)` and `index_copy_(0, indices, scratch)`.
- **Differences**: uses explicit cache strides and compact scratch without
  whole-cache contiguous materialization; does not fuse tree path selection,
  convolution canonicalization, or acceptance logic.

## Test Cases

Real device validation is pending. Before enabling, compare gather outputs and
the entire physical backing storage after scatter against a predeclared CPU
integer-bit oracle. Cover observed FP32 `[579,32,128,128]` caches, selected counts
3/24/96/192, real page-padding strides, BF16 convolution layouts, source/destination
permutations, repeated sources, identity maps, strided IDs, nonzero storage offsets,
inner padding, empty selections, NaN payloads, signed zero, and untouched holes.
The NPU reference has previously canonicalized NaN payloads and cannot be the
sole nonfinite byte oracle. Numerical tolerance remains zero.

Also validate real single/batched APC helpers with the default-off keyword
enabled, all source reads preceding writes, and existing convolution semantics.
No test execution or speedup is claimed by this document.
