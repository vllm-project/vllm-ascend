# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""TP/PCP/DCP topology and block interleave validation for Ascend."""

_DCP_INTERLEAVE_HINT = (
    "Set --cp-kv-cache-interleave-size to the final KV cache block size "
    "or omit it to use that size automatically. "
    "Remove the legacy --dcp-kv-cache-interleave-size if set."
)


def validate_replicated_indexer_dcp_topology(tp_size: int, pcp_size: int, dcp_size: int) -> None:
    """Require DCP to span the PCP axis or the full TP × PCP grid."""
    full_dcp_size = tp_size * pcp_size
    if dcp_size not in (pcp_size, full_dcp_size):
        raise AssertionError(
            "DCP for SFA with replicated indexer is only supported when "
            f"dcp_size({dcp_size}) is pcp_size({pcp_size}) or "
            f"tp_size({tp_size}) * pcp_size({pcp_size}) ({full_dcp_size})."
        )


def dcp_interleave_divides_block_size(interleave: int, block_size: int) -> bool:
    """Return whether a positive DCP interleave evenly divides a cache block."""
    return interleave > 0 and block_size % interleave == 0


def validate_local_dcp_kernel_interleave(interleave: int, block_size: int, kernel_block_size: int) -> None:
    """Validate alignment to the resolved Mooncake kernel block size."""
    if interleave % kernel_block_size:
        raise ValueError(
            "Mooncake DCP requires the interleave size to divide the KV cache block size "
            "and be a positive multiple of the kernel block size. "
            f"Got interleave={interleave}, block_size={block_size}, "
            f"kernel_block_size={kernel_block_size}. {_DCP_INTERLEAVE_HINT}"
        )


def validate_dcp_kv_transfer_interleave(interleave: int, block_size: int) -> None:
    """Require the cache block size as the interleave on standard DCP transfer paths."""
    if block_size != interleave:
        raise ValueError(
            "DCP with P/D disaggregation or KV pooling requires the interleave size "
            "to match the KV cache block size. "
            f"Got interleave={interleave}, block_size={block_size}. {_DCP_INTERLEAVE_HINT}"
        )
