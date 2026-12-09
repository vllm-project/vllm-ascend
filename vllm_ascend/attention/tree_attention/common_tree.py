# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.config import VllmConfig

from vllm_ascend.ascend_config import get_tree_spec_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX


def align_up(value: int, alignment: int = 128) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def tree_spec_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether a valid ``additional_config.tree_spec_config`` was supplied."""
    return get_tree_spec_config(vllm_config) is not None


def tree_mask_query_capacity() -> int | None:
    """Storage/visibility capacity B+1, independent of scheduled target rows.

    Target capture and dispatch use TreeShape.target_verification_width. This helper
    sizes root-inclusive visibility storage, including for a truncated tree.
    """
    tree_config = get_tree_spec_config()
    return None if tree_config is None else tree_config.budget + 1


def tree_decode_threshold(vllm_config: VllmConfig | None = None) -> int:
    """Target decode capacity including the root token."""
    if vllm_config is not None:
        from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape

        shape = TreeShape.from_config(vllm_config)
        if shape is not None:
            return shape.target_verification_width
        spec = vllm_config.speculative_config
        return 1 + int(spec.num_speculative_tokens) if spec is not None else 1
    query_len = tree_mask_query_capacity()
    return query_len if query_len is not None else 1


def dummy_tree_visibility(
    num_decode: int,
    device: torch.device,
    budget: int | None = None,
) -> torch.Tensor:
    """Identity visibility for FULL capture when the dummy batch has no tree."""
    if budget is None:
        query_len = tree_mask_query_capacity()
        budget = query_len - 1 if query_len is not None else 1
    vis = torch.eye(budget, dtype=torch.bool, device=device)
    return vis.unsqueeze(0).expand(num_decode, -1, -1).contiguous()


def tree_verify_shape(num_tokens: int) -> tuple[int, int] | None:
    """``(num_decode, 1+budget)`` when the batch is tree-verify shaped."""
    tree_q = tree_mask_query_capacity()
    if tree_q is None or tree_q <= 0 or num_tokens < tree_q or num_tokens % tree_q != 0:
        return None
    n_dec = num_tokens // tree_q
    if n_dec <= 0:
        return None
    return n_dec, tree_q


def is_tree_verification_capture_shape(num_tokens: int, num_reqs: int) -> bool:
    """Dummy FULL capture only needs the tree layout for ``k × (1+budget)``."""
    shaped = tree_verify_shape(num_tokens)
    return shaped is not None and shaped[0] == num_reqs


def seq_lens_are_tree_query(seq_lens: torch.Tensor | None, num_decode: int) -> bool:
    """Dummy FULL capture sets seq_len == query_len; tree verify is 1+budget."""
    tree_q = tree_mask_query_capacity()
    if tree_q is None or seq_lens is None or num_decode <= 0:
        return False
    sl = seq_lens[:num_decode]
    if sl.numel() != num_decode or sl.device.type != "cpu":
        return False
    return all(v == tree_q for v in sl.tolist())


def is_draft_forward() -> bool:
    """True only inside a draft forward that already has a forward context.

    Graph ``prepare_attn`` runs before ``set_forward_context``; treat that as
    target so dummy tree visibility can still be injected.
    """
    from vllm.forward_context import is_forward_context_available

    return is_forward_context_available() and bool(_EXTRA_CTX.is_draft_model)


def need_dummy_tree_visibility_for_capture() -> bool:
    """Target FULL capture only; draft decode must keep its own mask/indices."""
    from vllm.forward_context import is_forward_context_available

    if not is_forward_context_available():
        return False
    if not _EXTRA_CTX.capturing or is_draft_forward():
        return False
    return tree_mask_query_capacity() is not None


# ---------------------------------------------------------------------------
# Tree attention mask state, caps and builders, moved from attention_mask.py.
# The dispatch that used to sit inside AttentionMaskBuilder.get_attention_mask
# is inverted to the callers: tree-gated sites call tree_attention_mask
# directly, and non-causal / non-tree-shaped steps fall back to the shared
# builder's plain mask. The shared builder itself carries no tree knowledge.


class _TreeMaskStore:
    """Mask storage and caps formerly held by the AttentionMaskBuilder.

    The builder is a process-wide ``@singleton``, so its per-instance state
    and this module-level state are equivalent.
    """

    def __init__(self) -> None:
        # Own the persistent storage used by both the 4D mask and its BSND
        # view. Captured FIA parameters keep weak references to that storage.
        self.attn_mask: torch.Tensor | None = None
        self.caps: tuple[int, int, int] | None = None
        self.cache_key: tuple | None = None


_TREE_MASK_STORE = _TreeMaskStore()


def _tree_spec_mask_caps() -> tuple[int, int, int] | None:
    """Max (num_decode, query_len, kv_len) when tree spec is enabled."""
    query_len = tree_mask_query_capacity()
    if query_len is None:
        return None
    max_num_seqs = 1
    max_model_len = query_len
    try:
        from vllm.config import get_current_vllm_config

        vcfg = get_current_vllm_config()
        max_num_seqs = int(vcfg.scheduler_config.max_num_seqs)
        max_model_len = int(vcfg.model_config.max_model_len)
    except (RuntimeError, AssertionError):
        pass
    return (
        max_num_seqs,
        query_len,
        align_up(max_model_len, 128),
    )


def configure_tree_mask(max_num_decode: int, query_len: int, kv_len: int) -> None:
    """Pin max mask shape from VllmConfig (capture does not always have it)."""
    _TREE_MASK_STORE.caps = (max_num_decode, query_len, kv_len)


def as_bsnd_fia_mask(batch_size: int, q_len: int) -> torch.Tensor | None:
    """View the prepared [B, 1, Q, KV] storage as an FIA [B, Q, KV] mask."""
    mask = _TREE_MASK_STORE.attn_mask
    if mask is None or mask.shape[0] < batch_size or mask.shape[2] < q_len:
        return None
    return mask[:batch_size, 0, :q_len]


def tree_attention_mask(
    builder,
    causal: bool,
    model_config,
    tree_visibility: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    num_decode: int,
    num_tokens: int,
    for_capture: bool,
    common_attn_metadata,
) -> torch.Tensor | None:
    """Tree mask dispatch, formerly inside get_attention_mask.

    Called only from tree-gated sites, in the original order: ``not causal``
    first, then the tree-shape dispatch, then the plain-mask fall-back.
    """
    # FIA applies any provided mask as defaultMask (sparse_mode=0), which
    # would wrongly mask out the upper triangle for non-causal layers.
    if not causal:
        return None
    if num_decode > 0:
        tree_shaped = num_tokens > 0 and is_tree_verification_capture_shape(num_tokens, num_decode)
        if tree_visibility is None and (
            tree_shaped
            if for_capture
            else (need_dummy_tree_visibility_for_capture() and seq_lens_are_tree_query(seq_lens, num_decode))
        ):
            tree_visibility = dummy_tree_visibility(num_decode, builder.device)
        if tree_visibility is not None:
            # Dummy FULL gears that are not k × (1+budget) must keep the
            # 2D splitfuse mask. TND + sparse 3 rejects a 4D tree mask.
            if for_capture and not tree_shaped:
                return builder.get_splitfuse_attn_mask()
            return get_tree_attention_mask(
                builder,
                tree_visibility,
                seq_lens,
                num_decode,
                for_capture=for_capture,
                common_attn_metadata=common_attn_metadata,
            )
    return builder.get_attention_mask(causal, model_config)


def get_tree_attention_mask(
    builder,
    tree_visibility: torch.Tensor,
    seq_lens: torch.Tensor,
    num_decode: int,
    *,
    for_capture: bool,
    common_attn_metadata,
) -> torch.Tensor:
    max_nodes = tree_visibility.shape[-1]
    query_len = 1 + max_nodes
    max_caps = _TREE_MASK_STORE.caps or _tree_spec_mask_caps()
    if max_caps is not None:
        query_len = max(query_len, max_caps[1])
    num_tree_mask_reqs = min(num_decode, tree_visibility.shape[0], seq_lens.shape[0])
    # seq_lens is host metadata (CPU). Caps already cover max_model_len.
    if max_caps is not None:
        alloc_b = max(num_decode, max_caps[0])
        alloc_kv = max_caps[2]
    else:
        alloc_b = num_decode
        alloc_kv = align_up(int(seq_lens[:num_tree_mask_reqs].max()), 128)
    # Allocate to the configured capture caps so updates can fill the same
    # storage before replay, including rows beyond the actual batch.
    mask = _TREE_MASK_STORE.attn_mask
    if mask is None or alloc_b > mask.shape[0] or query_len > mask.shape[2] or alloc_kv > mask.shape[3]:
        mask = torch.empty(alloc_b, 1, query_len, alloc_kv, dtype=torch.bool, device=builder.device)
        _TREE_MASK_STORE.attn_mask = mask
        _TREE_MASK_STORE.cache_key = None
    attn_mask = mask[:num_decode, :, :query_len]
    qsl = common_attn_metadata.query_start_loc
    cached_key = _TREE_MASK_STORE.cache_key
    if (
        cached_key is not None
        and cached_key[0] is tree_visibility
        and cached_key[1] is qsl
        and cached_key[2] == num_decode
        and cached_key[3] == query_len
        and cached_key[4] == for_capture
        and cached_key[5] == seq_lens.data_ptr()
    ):
        return attn_mask
    if num_tree_mask_reqs:
        from vllm_ascend.ops.triton.spec_decode.tree.attention_mask import fill_tree_attention_mask_triton

        qsl_cpu = common_attn_metadata.query_start_loc_cpu
        # The uniform graph gear uses the configured width. For a
        # truncated verification, subtract the input rows actually
        # submitted for this request to find its committed prefix.
        if (
            common_attn_metadata.max_query_len <= query_len
            and int(qsl_cpu[num_tree_mask_reqs]) == num_tree_mask_reqs * query_len
        ):
            root_kv_positions = seq_lens[:num_tree_mask_reqs] - query_len
        else:
            boundaries = qsl_cpu if seq_lens.device.type == "cpu" else qsl
            root_kv_positions = seq_lens[:num_tree_mask_reqs] - boundaries[: num_tree_mask_reqs + 1].diff()
        root_kv_positions = root_kv_positions.to(device=builder.device, dtype=torch.int32, non_blocking=True)
        fill_tree_attention_mask_triton(
            attn_mask[:num_tree_mask_reqs], tree_visibility[:num_tree_mask_reqs], root_kv_positions
        )
    if mask.shape[0] > num_tree_mask_reqs:
        mask[num_tree_mask_reqs:, :, :query_len].fill_(True)
    _TREE_MASK_STORE.cache_key = (
        tree_visibility,
        qsl,
        num_decode,
        query_len,
        for_capture,
        seq_lens.data_ptr(),
    )
    return attn_mask
