# TileLang operator layout

TileLang operator implementations live under `vllm_ascend/ops/tilelang/`, with
their operator documents in `docs/`.

This inventory covers every non-`__init__.py` Python module under this package,
including launch wrappers, utilities, and TileLang kernel definitions.

Warmup uses the shared upstream JIT registry. The generic
`ascend_jit_warmup.py` stays at the package root.

## Adding or moving an operator

Paths below are relative to `vllm_ascend/ops/tilelang/`.

| Operator ownership | Implementation | Operator document |
| --- | --- | --- |
| Model-layer, attention, runner, or utility operator | `<operator>.py` or `<functional-dir>/<operator>.py` | `docs/<operator>.md` |

Group related operators by function or algorithm family. Do not name a
directory after a model just because it is the only caller.

Use the [operator documentation template](docs/tilelang_description_specification.md)
for each operator. When adding or moving a module, update this
inventory, production imports, warmup registrations, tests and mock targets,
and documentation examples and links together.

## GDN RecoverSSM adapter

The adapter exposes the same Verify and Commit entry points for Triton and
TileLang. It registers warmup after KV cache initialization and loads the
TileLang operator package only when the selected backend requires it.
The adapter reuses the Qwen4 GDN target selector for warmup, Verify and
Commit. Without TileLang, MTP1 through MTP3 skip TileLang warmup and use
Triton for both Verify and Commit. Other models and draft counts retain Triton.

With TileLang on supported hardware, MTP1 through MTP3 use Chunked Verify
for eligible BF16 inputs. The adapter checks the actual Q/K and checkpoint
views and selects Triton Recurrent Verify for other supported layouts.
Commit is selected independently. MTP1 and MTP2 use TileLang Commit for
BF16 checkpoints and Triton for FP32. MTP3 uses TileLang Commit for both.

The [attention context](../../attention/recoverssm_gdn.py) owns the layer
caches, plan storage and shared address tables. The adapter registers warmup
and resolves per-device kernels without storing them in the context.

## Shared infrastructure

| Module | Purpose |
| --- | --- |
| [ascend_jit_warmup.py](ascend_jit_warmup.py) | Ascend `VllmTileLangJitKernel` adapter with NPU device ownership and ACL Graph capture checks. |

## Operators

| Module | Production callers | Documentation |
| --- | --- | --- |
| [gdn_recoverssm_adapter.py](gdn_recoverssm_adapter.py) | GDN attention, group commit and Qwen model warmup | [GDN RecoverSSM adapter](#gdn-recoverssm-adapter) |
| [candidate_block_max.py](candidate_block_max.py) | DeepSeek V4.1 C1 indexer | [Candidate block scores](docs/candidate_block_max.md) |
| [mla_preprocess/nope_decode_preprocess.py](mla_preprocess/nope_decode_preprocess.py) | GLM MLA decode via SFA | [Fused MLA NoPE decode preprocessing](docs/mla_nope_decode_preprocess.md) |
| [mla_preprocess/fused_rmsnorm_kv_cache.py](mla_preprocess/fused_rmsnorm_kv_cache.py) | [NoPEDecodeNorm](mla_preprocess/nope_decode_preprocess.py) | [Fused MLA NoPE decode preprocessing](docs/mla_nope_decode_preprocess.md) |
| [mla_preprocess/nope_decode_eligibility.py](mla_preprocess/nope_decode_eligibility.py) | GLM SFA layer and cache layout selection | [Fused MLA NoPE decode preprocessing](docs/mla_nope_decode_preprocess.md) |
| [candidate_compact_lengths.py](candidate_compact_lengths.py) | DeepSeek V4.1 C1 indexer | [Visible token counts](docs/candidate_compact_lengths.md) |
| [restore_candidate_indices.py](restore_candidate_indices.py) | DeepSeek V4.1 C1 indexer | [Logical token indices](docs/restore_candidate_indices.md) |
| [pool_key_indexer/pool_key_indexer.py](pool_key_indexer/pool_key_indexer.py) | [KeyPool indexer](../../attention/indexer_kpool.py) dispatch | [PoolKeyIndexer](docs/pool_key_indexer.md) |
| [pool_key_indexer/pool_cache_layout.py](pool_key_indexer/pool_cache_layout.py) | FP8 page layout and decode scheduling | [PoolKeyIndexer](docs/pool_key_indexer.md) |
| [pool_key_indexer/pool_score.py](pool_key_indexer/pool_score.py) | Query factors and scores for visible pools | [PoolKeyIndexer](docs/pool_key_indexer.md) |
| [pool_key_indexer/pool_topk_select.py](pool_key_indexer/pool_topk_select.py) | Pool selection and token indices | [PoolKeyIndexer](docs/pool_key_indexer.md) |
| [gdn_recoverssm/_jit.py](gdn_recoverssm/_jit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm` (shared `AscendTileLangJitKernel` adapter) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/verify.py](gdn_recoverssm/verify.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM verify) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/commit.py](gdn_recoverssm/commit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM commit) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/compact.py](gdn_recoverssm/compact.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm.commit` (conv history DMA compaction) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [kimi/kda_recoverssm.py](kimi/kda_recoverssm.py) | [Kimi KDA](../kimi_kda.py) speculative decode | [KDA RecoverSSM Verify](docs/kda_recoverssm.md) |
| [qsfa/packed_fp8_attention.py](qsfa/packed_fp8_attention.py) | [AscendSFAImpl](../../attention/sfa_v1.py) for GLM-5.3-Flash prefill and decode | [Quantized sparse flash attention (QSFA)](docs/qsfa.md) |
| [qsfa/packed_fp8_attention_kernel.py](qsfa/packed_fp8_attention_kernel.py) | [PackedQsfa](qsfa/packed_fp8_attention.py) | [Quantized sparse flash attention (QSFA)](docs/qsfa.md) |
| [qsfa/sparse_attention_macros.py](qsfa/sparse_attention_macros.py) | [QSFA kernel](qsfa/packed_fp8_attention_kernel.py) | [Quantized sparse flash attention (QSFA)](docs/qsfa.md) |
