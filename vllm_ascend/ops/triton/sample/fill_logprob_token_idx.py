import torch
from vllm.triton_utils import tl, triton


# fix an error from upstream kernel and patch here
@triton.jit
def _fill_logprob_token_ids_kernel(
    # [batch_size, 1 + num_cols]
    out_token_ids_ptr,
    out_token_ids_stride,
    # [batch_size, 1 + num_cols]
    out_valid_mask_ptr,
    out_valid_mask_stride,
    sampled_token_ids_ptr,  # [batch_size]
    topk_indices_ptr,  # [batch_size, NUM_TOPK] (unused when NUM_TOPK == 0)
    topk_indices_stride,
    expanded_idx_mapping_ptr,  # [batch_size] -> req_state_idx
    num_per_req_token_ids_ptr,  # [max_num_reqs]
    per_req_token_ids_ptr,  # [max_num_reqs, MAX_LOGPROB_TOKEN_IDS]
    per_req_token_ids_stride,
    NUM_TOPK: tl.constexpr,
    PADDED_COLS: tl.constexpr,
    COL_BLOCK_SIZE: tl.constexpr = 4096,
):
    batch_idx = tl.program_id(0)

    # Column 0: always the sampled token, always valid.
    sampled = tl.load(sampled_token_ids_ptr + batch_idx)
    tl.store(out_token_ids_ptr + batch_idx * out_token_ids_stride, sampled)
    tl.store(out_valid_mask_ptr + batch_idx * out_valid_mask_stride, 1)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + batch_idx)
    num_custom = tl.load(num_per_req_token_ids_ptr + req_state_idx)

    tid_base = out_token_ids_ptr + batch_idx * out_token_ids_stride + 1
    mask_base = out_valid_mask_ptr + batch_idx * out_valid_mask_stride + 1
    block_size: tl.constexpr = min(PADDED_COLS, COL_BLOCK_SIZE)

    # Bound each branch loop by its actual column count and keep tl.store
    # inside each branch so Triton-Ascend sees a direct prefix mask
    # (col < limit) and lowers to bounded subview stores instead of
    # falling back to full-block read-modify-write (e.g., on A2/A3) or
    # masked indirect stores (e.g., on A5).
    if num_custom > 0:
        # Override topk with per-request custom tokens.
        src = per_req_token_ids_ptr + req_state_idx * per_req_token_ids_stride
        custom_cols = tl.minimum(num_custom, PADDED_COLS)
        for start in range(0, custom_cols, block_size):
            col = start + tl.arange(0, block_size)
            valid = col < custom_cols
            tokens = tl.load(src + col, mask=valid, other=0).to(tl.int64)
            tl.store(tid_base + col, tokens, mask=valid)
            tl.store(mask_base + col, tl.full([block_size], 1, tl.int1), mask=valid)
    elif NUM_TOPK > 0:
        # Fill with topk indices (no-op when NUM_TOPK == 0).
        src = topk_indices_ptr + batch_idx * topk_indices_stride
        topk_cols: tl.constexpr = min(NUM_TOPK, PADDED_COLS)
        for start in range(0, topk_cols, block_size):
            col = start + tl.arange(0, block_size)
            valid = col < topk_cols
            tokens = tl.load(src + col, mask=valid, other=0).to(tl.int64)
            tl.store(tid_base + col, tokens, mask=valid)
            tl.store(mask_base + col, tl.full([block_size], 1, tl.int1), mask=valid)


def fill_logprob_token_ids(
    sampled_token_ids: torch.Tensor,
    topk_indices: torch.Tensor | None,
    expanded_idx_mapping: torch.Tensor,
    num_per_req_token_ids: torch.Tensor,
    per_req_token_ids: torch.Tensor,
    max_per_req_token_ids: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sampled and per-request candidate IDs into new ID and mask tensors."""
    batch_size = sampled_token_ids.shape[0]
    num_topk = 0 if topk_indices is None else topk_indices.shape[1]
    num_cols = max(num_topk, max_per_req_token_ids)
    out_token_ids = sampled_token_ids.new_zeros((batch_size, 1 + num_cols))
    out_valid_mask = torch.zeros_like(out_token_ids, dtype=torch.bool)

    if topk_indices is None:
        # The kernel does not read this pointer when NUM_TOPK is zero.
        topk_indices = per_req_token_ids

    _fill_logprob_token_ids_kernel[(batch_size,)](
        out_token_ids,
        out_token_ids.stride(0),
        out_valid_mask,
        out_valid_mask.stride(0),
        sampled_token_ids,
        topk_indices,
        topk_indices.stride(0),
        expanded_idx_mapping,
        num_per_req_token_ids,
        per_req_token_ids,
        per_req_token_ids.stride(0),
        NUM_TOPK=num_topk,
        PADDED_COLS=triton.next_power_of_2(num_cols),
    )
    return out_token_ids, out_valid_mask
