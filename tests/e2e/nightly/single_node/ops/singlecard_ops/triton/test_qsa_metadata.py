# SPDX-License-Identifier: Apache-2.0
"""Bit-exact checks for the fused QSA indexer metadata kernel."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.ops.triton.qwen4_exp.qsa_metadata import build_qsa_metadata_npu

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")


def _make_common(
    query_lens: list[int],
    seq_lens: list[int],
    block_table: torch.Tensor,
    num_actual_tokens: int | None = None,
    query_start_loc_cpu: torch.Tensor | None = None,
) -> CommonAttentionMetadata:
    query_start_loc = [0]
    for query_len in query_lens:
        query_start_loc.append(query_start_loc[-1] + query_len)
    num_tokens = query_start_loc[-1] if num_actual_tokens is None else num_actual_tokens
    return CommonAttentionMetadata(
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32, device="npu"),
        query_start_loc_cpu=(
            torch.tensor(query_start_loc, dtype=torch.int32) if query_start_loc_cpu is None else query_start_loc_cpu
        ),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="npu"),
        num_reqs=len(query_lens),
        num_actual_tokens=num_tokens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64, device="npu"),
    )


def _reference(
    common: CommonAttentionMetadata,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch translation of the upstream builder for the same four tensors."""
    num_tokens = common.num_actual_tokens
    num_mapped_tokens = int(common.query_start_loc_cpu[-1])
    query_start_loc = common.query_start_loc.cpu().long()
    seq_lens = common.seq_lens.cpu().long()
    block_table = common.block_table_tensor.cpu().long()
    common_slots = common.slot_mapping.cpu().long()

    token_to_req = torch.zeros(num_tokens, dtype=torch.int32)
    for request in range(query_start_loc.numel() - 1):
        token_to_req[query_start_loc[request] : query_start_loc[request + 1]] = request
    token_to_req[num_mapped_tokens:] = 0

    rows = torch.arange(num_tokens).long()
    requests = token_to_req[:num_mapped_tokens].long()
    query_lens = torch.diff(query_start_loc)
    logical_positions = torch.full((num_tokens,), -1, dtype=torch.int64)
    logical_positions[:num_mapped_tokens] = (
        seq_lens[requests] - query_lens[requests] + (rows[:num_mapped_tokens] - query_start_loc[requests])
    )
    row_seq_lens = seq_lens[token_to_req.long()]
    visible_blocks = (
        torch.minimum((logical_positions + 1) // compress_ratio, row_seq_lens // compress_ratio).clamp_min(0).int()
    )

    if circular_buffer_size > 0:
        physical_blocks = block_table[token_to_req.long(), 0]
        request_ends = query_start_loc[token_to_req.long() + 1]
        valid = (logical_positions >= 0) & (rows + circular_buffer_size >= request_ends) & (physical_blocks > 0)
        slot_mapping = torch.where(
            valid,
            physical_blocks * circular_buffer_size + logical_positions % circular_buffer_size,
            torch.full_like(logical_positions, -1),
        )
    elif compress_ratio != 1:
        compressed_positions = logical_positions.clamp_min(0) // compress_ratio
        logical_blocks = compressed_positions // storage_block_size
        safe_blocks = logical_blocks.clamp_max(max(block_table.shape[1] - 1, 0))
        physical_blocks = block_table[token_to_req.long(), safe_blocks]
        valid = (
            (logical_positions >= 0)
            & ((logical_positions + 1) % compress_ratio == 0)
            & (logical_blocks < block_table.shape[1])
            & (physical_blocks >= 0)
            & (common_slots[:num_tokens] >= 0)
        )
        slot_mapping = torch.where(
            valid,
            physical_blocks * storage_block_size + compressed_positions % storage_block_size,
            torch.full_like(logical_positions, -1),
        )
    else:
        slot_mapping = common.slot_mapping.cpu()
    return token_to_req, logical_positions, visible_blocks, slot_mapping


@torch.inference_mode()
def _run(
    common: CommonAttentionMetadata,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = common.num_actual_tokens
    buffers = (
        torch.empty(num_tokens, dtype=torch.int32, device="npu"),
        torch.empty(num_tokens, dtype=torch.int64, device="npu"),
        torch.empty(num_tokens, dtype=torch.int32, device="npu"),
        torch.empty(num_tokens, dtype=torch.int64, device="npu"),
    )
    token_to_req, logical_positions, visible_blocks, slot_mapping = build_qsa_metadata_npu(
        common,
        *buffers,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        # The Ascend compression path never reads the AMD work list.
        k_work_metadata_buffer=torch.empty((num_tokens, 2), dtype=torch.int32, device="npu"),
    )
    torch.npu.synchronize()
    return token_to_req.cpu(), logical_positions.cpu(), visible_blocks.cpu(), slot_mapping.cpu()


def _assert_exact(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
) -> None:
    for got, want in zip(actual, expected):
        assert got.dtype == want.dtype, f"{got.dtype} != {want.dtype}"
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def _block_table(num_reqs: int, width: int) -> torch.Tensor:
    # Null block 0 marks requests that own no cache row.
    table = torch.randint(1, 4096, (num_reqs, width), dtype=torch.int32, device="npu")
    table[0, 0] = 0
    return table


def test_decode_raw_ring_exact() -> None:
    """MTP k=1 decode rows on the raw circular buffer."""
    query_lens = [2] * 10
    seq_lens = [4096 + 37 * index for index in range(10)]
    common = _make_common(query_lens, seq_lens, _block_table(10, 1024))
    _assert_exact(
        _run(common, storage_block_size=8, compress_ratio=1, circular_buffer_size=8),
        _reference(common, storage_block_size=8, compress_ratio=1, circular_buffer_size=8),
    )


def test_decode_compressed_exact() -> None:
    """MTP k=1 decode rows on the compressed cache."""
    query_lens = [2] * 10
    seq_lens = [4096 + 37 * index for index in range(10)]
    table = _block_table(10, 1024)
    # Request 3 keeps its first four physical blocks unallocated.
    table[3, :4] = -1
    common = _make_common(query_lens, seq_lens, table)
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_block_table_overflow_rows_exact() -> None:
    """Compressed positions past the block-table width map to PAD slots."""
    common = _make_common([2, 2], [8192, 9000], _block_table(2, 2))
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_all_padding_rows_exact() -> None:
    """An empty rank keeps device boundaries but reports zero mapped tokens."""
    common = _make_common(
        [2, 2],
        [4096, 4097],
        _block_table(2, 1024),
        num_actual_tokens=8,
        query_start_loc_cpu=torch.zeros(3, dtype=torch.int32),
    )
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_graph_padding_rows_exact() -> None:
    """Scheduled graph-padding rows carry -1 positions and PAD slots."""
    query_lens = [2] * 10 + [0, 0, 0]
    seq_lens = [4096 + 37 * index for index in range(10)] + [0, 0, 0]
    common = _make_common(query_lens, seq_lens, _block_table(13, 1024), num_actual_tokens=32)
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_prefill_chunk_exact() -> None:
    """Mixed prefill query lengths, including lengths above one token tile."""
    common = _make_common([1024, 512, 2048], [1024, 4096, 8192], _block_table(3, 1024))
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_compression_boundaries_exact() -> None:
    """Positions on and next to compression-group boundaries."""
    common = _make_common([1, 2, 4], [4, 8, 12], _block_table(3, 64))
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_single_request_exact() -> None:
    common = _make_common([1], [777], _block_table(1, 1024))
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_strided_block_table_exact() -> None:
    storage = torch.randint(1, 4096, (2, 2048), dtype=torch.int32, device="npu")
    common = _make_common([2, 2], [8192, 9000], storage[:, ::2])
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_uncompressed_cache_reuses_common_slots() -> None:
    """A cache without compression or a ring keeps the main slot mapping."""
    common = _make_common([2, 1], [16, 33], _block_table(2, 1024))
    actual = _run(common, storage_block_size=16, compress_ratio=1)
    _assert_exact(actual, _reference(common, storage_block_size=16, compress_ratio=1))
    torch.testing.assert_close(actual[3], common.slot_mapping.cpu(), rtol=0, atol=0)


def test_empty_batch_returns_empty_views() -> None:
    table = torch.empty((1, 0), dtype=torch.int32, device="npu")
    actual = _run(_make_common([0], [0], table), storage_block_size=128, compress_ratio=4)
    assert all(tensor.numel() == 0 for tensor in actual)
