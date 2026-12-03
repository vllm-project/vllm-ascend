# Fused VocabParallelEmbedding (`ascend_fused_vocab_parallel_embedding`)

## Description

- **Function**: Fuses vocabulary-range masking (original and added vocabulary), local shard index calculation, embedding lookup, and out-of-range zero-filling for standard tensor-parallel (`tp_size > 1`) `AscendVocabParallelEmbedding`.
- **Entry point**: `torch.ops.vllm.ascend_fused_vocab_parallel_embedding` registered in `vllm_ascend/ops/vocab_parallel_embedding.py`.
- **Implementation**: Single persistent 1D Triton kernel (`_fused_vocab_parallel_embed_kernel`) sized to `min(total_tiles, vector_core_num)` across `(token, hidden_tile)` work items. Uses `int64` index arithmetic and `do_not_specialize_on_alignment=["input_ptr"]` to avoid serving-time recompilation on unaligned input slices.

## Dispatch & Constraints

- Enabled on Ascend A2/A3/A5 when `tp_size > 1`, `HAS_TRITON` is true, `quant_method` is unpatched `UnquantizedEmbeddingMethod`, inputs are `int32`/`int64` NPU tensors, and weights are contiguous 2D `bf16`/`fp16`/`fp32` NPU tensors on the same device.
- Ascend 310P (`HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS`) and weights stored in device-internal non-ND formats (`is_internal_npu_format(weight)`) automatically fall back to the PyTorch mask + `F.embedding` + `masked_fill_` implementation without breaking `torch.compile(fullgraph=True)`.
- Empty inputs (`M == 0` or `H == 0`) and empty vocabulary shards (`weight.shape[0] == 0`) return without launching the kernel.
