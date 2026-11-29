# SPDX-License-Identifier: Apache-2.0

from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec


def supports_gdn_checkpoint_cow(spec):
    return (
        isinstance(spec, MambaSpec)
        and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
        and spec.mamba_cache_mode == "align"
        and spec.num_prefill_checkpoint_blocks > 0
    )


def get_cow_checkpoint_column(start, end, block_size):
    """Find a checkpoint column that can reuse the private resumed page."""
    if start <= 0:
        return None
    column = cdiv(end, block_size) - 2
    resumed_col, offset = divmod(start, block_size)
    # #66938 reuses the mid-block resume page. At a block boundary,
    # Ascend must make the preceding shared page private first.
    if offset == 0:
        resumed_col -= 1
    return column if column == resumed_col else None


def can_reuse_cow_checkpoint(start, end, position, hash_size, block_size, alignment):
    """Recognize a valid internal checkpoint sharing the cached input column."""
    return (
        alignment is not None
        and start % hash_size == 0
        and get_cow_checkpoint_column(start, end, block_size) is not None
        and start + hash_size <= position < end
        and (position - start) % alignment == 0
    )
