# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder, MambaPrefillCheckpointMetadata
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


def build_mamba_prefill_checkpoints(
    builder: MambaPrefillCheckpointBuilder,
    common: CommonAttentionMetadata,
    prefill_rows: list[int],
    targets: dict[int, tuple[int, int]] | None,
) -> MambaPrefillCheckpointMetadata | None:
    """Build checkpoint metadata for native and dedicated destinations in active prefill row order."""
    if targets and len(targets) == len(prefill_rows):
        return bind_mamba_prefill_checkpoint_blocks(common, prefill_rows, None, targets)

    native = builder.build(common, prefill_rows)
    if native is None:
        return bind_mamba_prefill_checkpoint_blocks(common, prefill_rows, None, targets) if targets else None

    checkpoint = bind_mamba_prefill_checkpoint_blocks(common, prefill_rows, native, targets) if targets else native
    # A native row can have a planned offset but no physical page.
    checkpoint.checkpoint_offsets.masked_fill_(checkpoint.state_indices == NULL_BLOCK_ID, 0)
    return checkpoint


def bind_mamba_prefill_checkpoint_blocks(
    common: CommonAttentionMetadata,
    prefill_rows: list[int],
    native: MambaPrefillCheckpointMetadata | None,
    targets: dict[int, tuple[int, int]],
) -> MambaPrefillCheckpointMetadata:
    """Bind physical destinations without changing block-table row addressing."""
    if not targets.keys() <= set(prefill_rows):
        raise RuntimeError("Mamba prefill checkpoint target has no active prefill row")
    device = common.query_start_loc.device
    query_lens_all = common.query_start_loc_cpu.diff().tolist()
    query_lens = [query_lens_all[row] for row in prefill_rows]
    offsets = list(native.offsets) if native is not None else [0] * len(prefill_rows)
    page_ids = [NULL_BLOCK_ID] * len(prefill_rows)
    for index, row in enumerate(prefill_rows):
        target = targets.get(row)
        if target is None:
            continue
        offset, block_id = target
        if not 0 < offset < query_lens[index]:
            raise RuntimeError("Mamba prefill checkpoint offset outside the query")
        if block_id == NULL_BLOCK_ID:
            raise RuntimeError("Mamba prefill checkpoint target has no reserved block")
        offsets[index] = offset
        page_ids[index] = block_id

    checkpoint_offsets, state_indices = async_tensor_h2d([offsets, page_ids], dtype=torch.int32, device=device).unbind(
        0
    )
    if native is not None:
        state_indices = torch.where(state_indices != NULL_BLOCK_ID, state_indices, native.state_indices)
    return MambaPrefillCheckpointMetadata(
        checkpoint_offsets=checkpoint_offsets,
        state_indices=state_indices,
        offsets=offsets,
        query_lens=query_lens,
    )
