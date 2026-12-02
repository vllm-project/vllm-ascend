# SPDX-License-Identifier: Apache-2.0
"""Bit-exact checks for the fused QSA indexer metadata kernel."""

import pytest
import torch
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.ops.triton.qwen4_exp.qsa_indexer_metadata import build_qsa_metadata_npu

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")


def _make_common(
    query_lens: list[int],
    seq_lens: list[int],
    block_table: torch.Tensor,
    num_actual_tokens: int | None = None,
    query_start_loc_cpu: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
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
        slot_mapping=(
            torch.arange(num_tokens, dtype=torch.int64, device="npu") if slot_mapping is None else slot_mapping
        ),
    )


def _token_to_req(common: CommonAttentionMetadata) -> torch.Tensor:
    """Build the CPU reference mapping with the same padding rule as upstream."""
    num_tokens = common.num_actual_tokens
    num_mapped_tokens = int(common.query_start_loc_cpu[-1])
    query_start_loc = common.query_start_loc.cpu().long()
    owners = torch.zeros(num_tokens, dtype=torch.int32)
    for request in range(query_start_loc.numel() - 1):
        owners[query_start_loc[request] : query_start_loc[request + 1]] = request
    if num_mapped_tokens < num_tokens:
        owners[num_mapped_tokens:] = 0
    return owners


def _reference(
    common: CommonAttentionMetadata,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the upstream Torch builder on a CPU copy of the same batch."""
    num_tokens = common.num_actual_tokens
    cpu_common = CommonAttentionMetadata(
        query_start_loc=common.query_start_loc.cpu(),
        query_start_loc_cpu=common.query_start_loc_cpu,
        seq_lens=common.seq_lens.cpu(),
        num_reqs=common.num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=common.max_query_len,
        max_seq_len=common.max_seq_len,
        block_table_tensor=common.block_table_tensor.cpu(),
        slot_mapping=common.slot_mapping.cpu(),
    )
    cpu_common._token_to_req_indices_cache = _token_to_req(common)
    buffers = (
        torch.empty(num_tokens, dtype=torch.int32),
        torch.empty(num_tokens, dtype=torch.int64),
        torch.empty(num_tokens, dtype=torch.int32),
        torch.empty(num_tokens, dtype=torch.int64),
    )
    return _build_qsa_metadata_torch(
        cpu_common,
        *buffers,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
    )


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
    # Ascend never consumes the AMD pre-compression work list. A sentinel buffer
    # proves the fused builder does not silently write it.
    work = torch.full((8, 2), 7, dtype=torch.int32, device="npu")
    token_to_req, logical_positions, visible_blocks, slot_mapping = build_qsa_metadata_npu(
        common,
        *buffers,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=work,
    )
    torch.npu.synchronize()
    assert torch.all(work == 7), "the AMD work list must stay untouched on Ascend"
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
    # Request 0's boundary token uses logical block 7; leave it unallocated.
    table[0, 7] = -1
    common = _make_common(query_lens, seq_lens, table)
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_compressed_masked_common_slot_exact() -> None:
    """A live compressed slot is still suppressed when the main slot is PAD."""
    query_lens = [2] * 10
    seq_lens = [4096 + 37 * index for index in range(10)]
    slots = torch.arange(20, dtype=torch.int64, device="npu")
    # Request 4's second token is a compression boundary; the main cache does
    # not write it, so the indexer slot must stay PAD as well.
    slots[9] = -1
    common = _make_common(query_lens, seq_lens, _block_table(10, 1024), slot_mapping=slots)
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


def test_zero_length_request_exact() -> None:
    """A zero-length request in the middle must not steal the next request's rows."""
    common = _make_common([2, 0, 2], [4096, 0, 4098], _block_table(3, 64))
    _assert_exact(
        _run(common, storage_block_size=128, compress_ratio=4),
        _reference(common, storage_block_size=128, compress_ratio=4),
    )


def test_block_table_zero_width_exact() -> None:
    """A zero-width block table yields PAD slots without an address fault."""
    common = _make_common([2, 2], [8, 8], torch.empty((2, 0), dtype=torch.int32, device="npu"))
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
