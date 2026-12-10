# C1 candidate block selection

## Description

- **Function**: Summarize dense C1 MQA logits by block, count visible tokens
  in the selected blocks, and map sparse MQA TopK indices back to logical
  token positions.
- **Formula**: For block size B and visible length L, the first ceil(L/B)-1
  block scores are the maximum of their B logits. The final visible block
  gets +inf so TopK keeps the causal tail. The compact length is the sum of
  `clamp(L - candidate_id * B, 0, B)` over nonnegative candidate IDs. Restore
  maps compact index i to `candidate_id[i // B] * B + i % B`, optionally
  adding the row offset. Invalid indices map to -1.
- **Algorithm flow**: The maximum kernel first builds task records in global
  workspace, then assigns up to 16,384 logits per task to vector cores.
  SIMD reductions process full blocks and the last visible block. The
  length and restore kernels distribute row tiles persistently over vector
  cores and use SIMD reduction and gather, respectively. All three kernels
  are vector-only and use no Cube or Cube-to-Vector transfers.
- **Supported products**: Ascend 950PR and 950DT.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| logits | Input | Dense MQA scores | BF16 | [T,W], inner stride 1 |
| visible | Input | Valid token count per row | INT32 | Contiguous [T] |
| block_size | Attribute | Candidate block size | Integer | 8 or 16 |
| block scores | Output | One score per visible block, row stride padded to 1024 bytes | BF16 | [T,padded block count] |
| block counts | Output | Number of visible blocks per row | INT32 | [T], backed by storage rounded up to four elements |
| candidates | Input | Chronologically sorted candidate IDs padded with -1 | INT32 | [T,N], inner stride 1 |
| compact lengths | Output | Number of valid tokens covered by the candidates | INT32 | Contiguous [T] |
| indices | Input/output | Sparse TopK indices before and after restore | INT32 | [T,K], inner stride 1 |
| offsets | Input | Optional position shift | INT32 | Contiguous [T], consumed when has_offset is true |
| has_offset | Attribute | Specialize restore for offset use | Boolean | V4.1 uses false |

## Constraints

- Inputs must reside on the same NPU. T is positive and valid lengths are
  in [0,W]. Only the prefix specified by each block count is initialized.
  Restore requires candidate and index row strides divisible by eight
  elements. Sparse MQA supplies indices within the compact bounds.
- The maximum kernel selects staging depth using available vector UB.
  TileLang allocates its task records, task count and core offsets as launch
  workspace. The maximum kernel uses 8*T*ceil(W/16384) + 4 + 32*V bytes,
  where V is the number of vector cores. The other two kernels use UB
  temporaries and caller-visible outputs.
- The compile keys are (W,B) for block max, (N,B) for compact length and
  (K,N,B,has_offset) for restore. Device vector-core count and UB size also
  affect generation. T is dynamic, as are the row strides declared in the
  kernel definitions. V4.1 calls these operators within its existing DSA
  custom-op boundary. ACL Graph capture requires the matching kernel
  variants to be available. This path uses the existing DeepInfer launch
  options and external cache delivery, with no upstream warmup registration.

## Origin and Differences

- **Origin**: DeepSeek DeepInfer, revision
  a679bb86ce36e883a98a97733492b686e5b9a08e,
  deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py.
- **Differences**: vLLM Ascend owns the output allocations, Python launch
  wrappers and DeepSelect sequencing. The Ascend JIT kernel bodies and
  compilation options are preserved from the prior V4.1 integration.

## Test Cases

The single-card test uses independent PyTorch references for all outputs.
It checks both block sizes and V4.1 candidate and TopK widths, an empty row,
full and partial last blocks, invalid indices, and changed inputs across
ACL Graph replay. Valid BF16 block maxima and INT32 outputs are checked
exactly.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_candidate_blocks.py
```

## Example

The C1 indexer calls candidate_block_max, selects sorted candidate blocks
with DeepSelect and computes candidate_compact_lengths. After the sparse
MQA TopK, restore_candidate_indices_ updates the shared output indices.
