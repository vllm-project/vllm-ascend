# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton import glm5_next_cann_keypool as adapters


@pytest.mark.parametrize("capacity", [4, 8, 32])
def test_tail_mapping_uses_request_ring_with_generic_mapping_disabled(capacity):
    positions = torch.tensor([5999, 6000, 6001, 129, 130, 7, 8, 0, 1])
    common = SimpleNamespace(
        positions=positions,
        query_start_loc=torch.tensor([0, 3, 5, 7], dtype=torch.int32),
        block_table_tensor=torch.tensor([[5, 99], [2, 99], [0, 99]], dtype=torch.int32),
        slot_mapping=torch.full_like(positions, -1),
        num_actual_tokens=7,
        num_reqs=3,
    )
    output = torch.full((16,), 42, dtype=torch.int64)
    mapped = adapters.build_tail_slot_mapping(common, capacity, output)
    expected = [5 * capacity + pos % capacity for pos in positions[:3].tolist()]
    expected += [2 * capacity + pos % capacity for pos in positions[3:5].tolist()]
    expected += [-1] * 4
    assert mapped.tolist() == expected
    assert mapped.data_ptr() == output.data_ptr()
    assert torch.all(common.slot_mapping == -1)
    assert torch.all(output[positions.numel() :] == 42)


@pytest.fixture(autouse=True)
def mock_triton_launch_config(monkeypatch):
    triton = MagicMock()
    triton.cdiv = MagicMock(wraps=lambda x, y: (x + y - 1) // y)
    triton.next_power_of_2 = MagicMock(wraps=lambda x: 1 << (max(x, 1) - 1).bit_length())
    monkeypatch.setattr(adapters, "triton", triton)


@pytest.mark.parametrize("retained_width", [0, 3])
def test_metadata_launches_use_preallocated_request_and_tail_buffers(monkeypatch, retained_width):
    launch = MagicMock()
    monkeypatch.setattr(adapters, "_build_keypool_metadata_kernel", launch)
    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=3,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([65538, 65539], dtype=torch.int32),
        positions=torch.empty(3, dtype=torch.int64),
        slot_mapping=torch.empty(3, dtype=torch.int64),
        block_table_tensor=torch.empty(2, 1, dtype=torch.int32),
    )
    fields = (
        "positions",
        "slot_mapping",
        "seq_lens",
        "raw_seq_lens",
        "query_start_loc",
        "cum_query_lens",
        "start_pos",
        "pool_tail",
    )
    buffers = SimpleNamespace(
        **{name: torch.empty(5, dtype=torch.int64) for name in (*fields, "start_offsets", "pooled_slot_mapping")}
    )
    result = adapters.build_keypool_metadata(common, buffers, 4, 3, 128, 4)
    for view, name, size in zip(result, fields, (4, 4, 2, 2, 3, 2, 2, 2)):
        assert view.data_ptr() == getattr(buffers, name).data_ptr()
        assert view.shape == (size,)
    assert launch.__getitem__.return_value.call_count == 1
    args = launch.__getitem__.return_value.call_args.args
    assert args[0] is common.query_start_loc
    assert args[1] is common.seq_lens
    assert args[2] is common.positions
    assert args[3] is common.slot_mapping
    tail_buffers = {name: torch.empty(2, 7, dtype=torch.int64) for name in ("history", "writes", "state", "retained")}
    tail_buffers["history"] = torch.empty(2, 4, dtype=torch.int64)
    tail = adapters.build_tail_inputs(common, 4, 7, 80, retained_width, tail_buffers)
    assert launch.__getitem__.return_value.call_count == 2
    assert tail.page_rows == 80
    assert tail.history_indices.shape == (2, 4)
    assert tail.history_indices.data_ptr() == tail_buffers["history"].data_ptr()
    width = retained_width or 4
    for view, name in ((tail.write_indices, "writes"), (tail.state_indices, "state")):
        assert view.shape == (2, width)
        assert view.data_ptr() == tail_buffers[name].data_ptr()
        assert view.is_contiguous()
    if retained_width:
        assert tail.retained_indices.shape == (2, width)
        assert tail.retained_indices.data_ptr() == tail_buffers["retained"].data_ptr()
    else:
        assert tail.retained_indices is None
    args = launch.__getitem__.return_value.call_args.args
    assert args[0] is common.query_start_loc
    assert args[2] is common.positions
    assert args[26] == common.positions.stride(0)
    assert args[4] is common.block_table_tensor
    assert args[15] is tail.history_indices
    assert args[16] is tail.write_indices
    assert args[17] is tail.state_indices
    assert args[18] is tail.retained_indices
    assert args[30:35] == (4, 7, 80, width, True)


@pytest.mark.parametrize("use_output_buffer", [False, True])
@pytest.mark.parametrize("pooled_indices", [False, True], ids=["token-ids", "pool-ids"])
def test_index_packing_launch_and_output_storage(monkeypatch, pooled_indices, use_output_buffer):
    launch = MagicMock()
    monkeypatch.setattr(adapters, "_pack_indices_kernel", launch)
    indices = torch.empty(3, 512 if pooled_indices else 2051, dtype=torch.int32)
    storage = torch.empty(5, 2080, dtype=torch.int32) if use_output_buffer else None
    metadata = SimpleNamespace(
        positions=torch.empty(2, dtype=torch.int64), cum_query_lens=torch.empty(2, dtype=torch.int64)
    )
    options = {"pooled_indices": True} if pooled_indices else {}
    result = adapters.pack_keypool_indices(indices, metadata, 2048, 4, storage, **options)
    assert result.shape == (3, 1, 2051)
    if storage is not None:
        assert result.data_ptr() == storage.data_ptr()
    elif pooled_indices:
        assert result.data_ptr() != indices.data_ptr()
    else:
        assert result.data_ptr() == indices.data_ptr()
    width = storage.shape[1] if storage is not None else 2051
    assert result.stride(0) == width
    launch.__getitem__.assert_called_once_with((3,))
    args = launch.__getitem__.return_value.call_args.args
    assert args[0] is indices
    assert args[1] is metadata.positions
    assert args[2] is metadata.cum_query_lens
    assert args[3].data_ptr() == result.data_ptr()
    assert args[4:] == (indices.stride(0), width, 2048, 4, 2, width, pooled_indices, 4096)


@pytest.mark.parametrize("quantized", [False, True])
def test_cache_writer_passes_padded_page_and_block_layout_without_running_kernel(monkeypatch, quantized):
    launch = MagicMock()
    monkeypatch.setattr(adapters, "_write_keypool_caches_kernel", launch)
    dim = 128
    tail = torch.empty(3, 80, 2 * dim)[:, :7]
    cache = torch.empty(3, 48, 1, dim, dtype=torch.float8_e4m3fn if quantized else torch.bfloat16)[:, :32]
    scale_cache = torch.empty(3 * 64 + 7).as_strided((3, 32, 1, 1), (64, 1, 1, 1), 3) if quantized else None
    pooled = torch.empty(4, dim + 64, dtype=torch.bfloat16)[:, :dim]
    writes = torch.tensor([[1, 81, 241]], dtype=torch.int64)
    state_rows = torch.empty_like(writes)
    slots = torch.tensor([0, 33, 96, -1], dtype=torch.int64)
    metadata = SimpleNamespace(pooled_slot_mapping=slots)
    tail_metadata = SimpleNamespace(
        cann_inputs=SimpleNamespace(write_indices=writes, state_indices=state_rows, page_rows=80)
    )
    state = torch.empty(5, 4, 2 * dim)
    adapters.write_keypool_caches(
        tail, cache, None, None, pooled, metadata, tail_metadata, state, scale_cache=scale_cache
    )
    args = launch.__getitem__.return_value.call_args.args
    assert launch.__getitem__.call_args.args == ((7,),)
    assert args[0] is tail
    assert args[1] is cache
    assert args[2] is scale_cache
    assert args[19] == (scale_cache.stride(0) if quantized else 0)
    assert args[24] is quantized
    assert args[25] is False
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    assert any(arg is slots for arg in tensors)
    assert any(arg is writes for arg in tensors)
    assert any(arg is state_rows for arg in tensors)
    scalars = [arg for arg in args if isinstance(arg, int)]
    assert scalars[:7] == [3, dim, 80, 3, 7, 3, 32]
    assert 48 * dim in scalars
    assert dim + 64 in scalars
