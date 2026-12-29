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

The adapter selects the backend for warmup, Verify and Commit after KV cache
initialization. Qwen4 retains its MTP1-3 dispatch. For Qwen3.6-35B on A5,
enable `--use-replayssm --mamba-ssm-cache-dtype bfloat16` with BF16 activations
and TileLang installed. The target supports one to seven draft tokens from
MTP or DFlash2. To verify seven DFlash2 drafts, use a compatible
`DFlash2DraftModel` checkpoint and the following speculative configuration.

```bash
--speculative-config '{"method":"dflash","model":"<draft-checkpoint>","num_speculative_tokens":7}'
```

The current token plus seven drafts occupy eight target positions, even when
a request supplies fewer drafts. The target uses Chunked Verify. An eight-position
window uses SIMD state replay and separate convolution compaction for
compatible BF16 caches with prefix caching enabled or disabled. A crossing
request saves its page boundary within the same state kernel. Windows of
five to seven positions retain the fused generic Commit. Windows above four require two value heads per key head.
Other head ratios for these windows retain Triton. The worker warms the
actual metadata groups and cache layouts before ACL Graph capture.
The draft model keeps its own attention backend and query layout.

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
| [candidate_compact_lengths.py](candidate_compact_lengths.py) | DeepSeek V4.1 C1 indexer | [Visible token counts](docs/candidate_compact_lengths.md) |
| [restore_candidate_indices.py](restore_candidate_indices.py) | DeepSeek V4.1 C1 indexer | [Logical token indices](docs/restore_candidate_indices.md) |
| [gdn_recoverssm/_jit.py](gdn_recoverssm/_jit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm` (shared `AscendTileLangJitKernel` adapter) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/verify.py](gdn_recoverssm/verify.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM verify) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/commit.py](gdn_recoverssm/commit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM commit) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/compact.py](gdn_recoverssm/compact.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm.commit` (conv history DMA compaction) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [kimi/kda_recoverssm.py](kimi/kda_recoverssm.py) | [Kimi KDA](../kimi_kda.py) speculative decode | [KDA RecoverSSM Verify](docs/kda_recoverssm.md) |
