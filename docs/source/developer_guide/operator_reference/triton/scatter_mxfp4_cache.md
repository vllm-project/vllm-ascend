# scatter_mxfp4_cache

Insert packed index keys and scales into the MiniMax cache.

[Implementation](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/msa/msa_m3_mxfp4_cache.py#L37) · [Caller](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/minimax_m3/ops/msa_m3_mxfp4.py)

## Description

- **Function**: `scatter_mxfp4_cache` copies packed index keys and their E8M0
  scales into caller-owned paged cache buffers. It does not quantize data.
- **Production caller**: `insert_mxfp4_index_cache` quantizes newly produced
  BF16/FP16 index keys with `npu_dynamic_mx_quant`, then calls this wrapper.
  Fused prepare uses `pack_mxfp4_query_and_insert_cache` to quantize contiguous
  index Q and new K rows in one call; it inserts K and returns packed Q/scales
  for IndexScore. Grouping stays on the last dimension in either path.
- Each program starts at its program ID and advances by the grid size. It uses
  64-bit token and slot indices to copy a packed key and its scales. Negative slots
  represent graph padding and perform no writes. All other cache slots retain
  their previous bytes.
- **Supported modes**: the model's MXFP4 path is restricted to Ascend 950.
  Other devices retain their existing index-score paths.

## Parameters

| Parameter | Input/Output | Description | Data type |
| --- | --- | --- | --- |
| `packed` | Input | Packed new keys, `[T,D/2]`; two FP4 E2M1 values per byte | uint8 |
| `scales` | Input | One E8M0 scale per 32 logical elements, `[T,D/32]` | uint8 bytes or E8M0 |
| `slot_mapping` | Input | Physical slot per new token, `[T]` | int32 or int64 |
| `key_cache` | In-place output | Managed paged keys, `[P,128,D/2]` | uint8 |
| `scale_cache` | In-place output | Managed scales, `[P,128,D/64,2]` | E8M0 |

## Constraints

Logical `D` is 64 or 128. Packed data and both cache buffers must be contiguous;
scales use the same token order as keys. Nonnegative slots must be unique within
a call and below `P*128`; the model's slot allocator owns these bounds. The
wrapper avoids reading device slot values on the host. A zero-token call does
not launch a kernel. Input buffers and cache regions must not overlap.

The public wrapper supports graph capture with persistent inputs and outputs.
Replay may change packed bytes, scales, and slot values in place. The caller
orders writes before IndexScore on the execution stream. Cache allocation,
prefix reuse, and lifetime belong to vLLM's cache manager; IndexScore only reads
the packed cache and scales through its BBND input view.

## CANN consumer contract

The standard `cann_ops_transformer.ops.msa_index_score` binding receives Q/K
as FP4 E2M1 and their separate scales as E8M0. Cached K is viewed as
`[P,128,1,D/2]`, and its scales as `[P,128,1,D/32]`, without copying. Native
packing uses `scale_alg=0` and groups each logical head independently.
Prequantized Q from fused prepare bypasses a second quantization.

This indexer setting is independent of A8C4 main attention. MXFP4 index Q/K
uses group-32 E8M0 scales; A8C4 main K/V uses a separate group-16 BF16-scale
contract. Enabling the indexer setting does not enable A8C4 or change weight
quantization. Deployments that combine the features must validate their shared
prepare path as well as the two individual operators.

With supported aligned TopK, the adapter forwards `return_choice=1`, `topk`,
`init_blocks`, and `local_blocks` alongside the paged sequence metadata.
The operator returns ascending logical block IDs and `-1` padding. Decode
counts nonnegative entries for the GBSA consumer. Unsupported fusion cases
retain the separate score/TopK path; they still use the same packed operands.

## Origin and Differences

This is a model-specific copy kernel. It writes separate packed-key and scale
regions, unlike the ordinary BF16 index-key scatter. It leaves model weights
and the main attention K/V cache in their configured formats.

## JIT specialization and warmup

Packed/scale widths, their row strides, and the power-of-two copy width are
constexpr values. Supported contiguous inputs yield two width configurations.
Pointer dtype/alignment can also specialize. The grid is capped at the number
of vector cores. The token count is a runtime loop bound excluded from JIT specialization.
Token data and slot values are runtime contents. No additional warmup
registry is introduced; normal model dummy execution/capture reaches the
wrapper. Slot mappings are contiguous one-dimensional int32/int64 tensors;
the wrapper rejects strided mappings and mismatched destination scale capacity
before launching the copy.

## Integration checks

Run the MiniMax sparse attention and fused preparation integration tests.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/models/minimax_m3/test_msa_m3.py \
    tests/ut/models/minimax_m3/test_fused_sparse_prepare.py
```

The PR records the completed hardware checks and full-model evaluation.
