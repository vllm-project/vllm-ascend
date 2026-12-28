# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts for recycled-tag warmup and its upstream fallbacks."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch

from vllm_ascend.hisparse import recycled_invalidate as recycled
from vllm_ascend.utils import AscendDeviceType

BUCKET = recycled.RECYCLED_BLOCK_BUCKET


def _tensor(device, *, address, shape, dtype):
    return SimpleNamespace(
        device=device,
        dtype=dtype,
        ndim=len(shape),
        shape=shape,
        numel=lambda: shape[0] * (shape[1] if len(shape) > 1 else 1),
        data_ptr=lambda: address,
        element_size=lambda: 4,
        is_contiguous=lambda: True,
        storage_offset=lambda: 0,
    )


def _legacy_group(table):
    """A legacy index group: one residency class, the group itself."""
    group = SimpleNamespace(device_global_indices=table)
    group.residency_classes = lambda: [group]
    return group


@pytest.fixture(params=[AscendDeviceType.A3, AscendDeviceType.A5])
def binding(monkeypatch, request):
    device = SimpleNamespace(type="npu")
    stream = object()
    tables = [_tensor(device, address=0x100000 + i * 0x100000, shape=(3, 10240), dtype=torch.int32) for i in range(2)]
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(kernel_config=SimpleNamespace(enable_jit_warmup=True)),
        backend=SimpleNamespace(is_current_stream_capturing=Mock(return_value=False)),
        kernel_block_size=128,
        leader_runtimes=[SimpleNamespace(index_group=_legacy_group(t)) for t in tables],
        _pending_invalid_block_ids=[9, 1, 9],
    )
    sentinel = _tensor(device, address=0x2000000, shape=(1,), dtype=torch.int64)
    upload = Mock(return_value=sentinel)
    launch = Mock()
    compiled = MagicMock()
    compiled.src.signature = {"TILE": "constexpr"}
    sentinel_launch = Mock()
    compiled.__getitem__.side_effect = lambda grid: sentinel_launch if grid[1] == 1 else launch
    warmup = Mock(return_value=compiled)
    range_warmup = MagicMock()
    flag_warmup = MagicMock()
    flags = torch.empty(recycled.RECYCLED_FLAG_COUNT, dtype=torch.uint8)
    cpu_torch = SimpleNamespace(
        int32=torch.int32,
        int64=torch.int64,
        uint8=torch.uint8,
        accelerator=SimpleNamespace(current_stream=lambda: stream),
        empty=lambda *args, **kwargs: flags,
        zeros=lambda n, *, dtype, pin_memory: torch.zeros(n, dtype=dtype),
    )
    monkeypatch.setattr(recycled, "torch", cpu_torch)
    monkeypatch.setattr(recycled, "get_ascend_device_type", lambda: request.param)
    monkeypatch.setattr(recycled, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(recycled, "async_tensor_h2d", upload)
    monkeypatch.setattr(recycled, "_invalidate_recycled_range", {(2, 1, 5): range_warmup})
    monkeypatch.setattr(recycled, "_invalidate_recycled_groups", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(recycled, "_invalidate_recycled_flags", {(2, 1, 5): flag_warmup})
    return SimpleNamespace(
        warmup=warmup,
        sentinel_launch=sentinel_launch,
        flags=flags,
        flag_warmup=flag_warmup,
        flag_launch=flag_warmup.return_value.__getitem__.return_value,
        range_warmup=range_warmup,
        range_launch=range_warmup.return_value.__getitem__.return_value,
        worker=worker,
        tables=tables,
        device=device,
        stream=stream,
        sentinel=sentinel,
        upload=upload,
        launch=launch,
    )


def test_warmup_uses_negative_state_without_invalidating_live_rows(binding):
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    assert owner is not None
    assert binding.upload.call_args_list[0].args == (
        [t.data_ptr() for t in binding.tables],
        binding.device,
        torch.int64,
    )
    assert binding.upload.call_args_list[1].args == ([-1], binding.device, torch.int64)
    binding.range_warmup.assert_called_once_with(binding.sentinel, binding.sentinel, 0, 0, 3, 10240, 128, 2048)
    binding.warmup.assert_called_once_with(
        binding.sentinel, binding.sentinel, (0,) * BUCKET, 3, 10240, 128, 2048, grid=(2, 1, 5)
    )
    binding.sentinel_launch.assert_called_once_with(
        binding.sentinel, binding.sentinel, (0,) * BUCKET, 3, 10240, 128, 2048
    )
    binding.flag_warmup.assert_called_once_with(binding.sentinel, binding.sentinel, binding.flags, 0, 3, 10240, 7, 2048)
    assert binding.worker._pending_invalid_block_ids == [9, 1, 9]


@pytest.mark.parametrize(
    "reason", ["disabled", "other-device", "capture", "zero-block", "no-groups", "wrong-dtype", "overlap"]
)
def test_ineligible_warmup_keeps_upstream_path(binding, monkeypatch, reason):
    worker = binding.worker
    if reason == "disabled":
        worker.vllm_config.kernel_config.enable_jit_warmup = False
    elif reason == "other-device":
        monkeypatch.setattr(recycled, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    elif reason == "capture":
        worker.backend.is_current_stream_capturing.return_value = True
    elif reason == "zero-block":
        worker.kernel_block_size = 0
    elif reason == "no-groups":
        worker.leader_runtimes = []
    elif reason == "wrong-dtype":
        binding.tables[0].dtype = torch.int64
    else:
        binding.tables[1].data_ptr = binding.tables[0].data_ptr
    assert recycled.RecycledGroupInvalidator.bind(worker) is None
    binding.upload.assert_not_called()
    binding.flag_warmup.assert_not_called()
    binding.launch.assert_not_called()
    binding.range_launch.assert_not_called()


@pytest.mark.parametrize(
    "ranges",
    [
        [(3, 3)],
        [(3, 4)],
        [(3, 35)],
        [(3, 1026)],
        [(3, 3), (5, 68)],
        [(3, 66), (100, 100)],
        [(1, 1022), (1024, 1026)],
    ],
)
def test_recycled_blocks_launch_exact_ranges(binding, ranges):
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    ids = [block for first, last in ranges for block in range(first, last + 1)]
    blocks = ids[::-1] + [ids[0]]
    binding.worker._pending_invalid_block_ids = blocks
    states = _tensor(binding.device, address=0x3000000, shape=(2,), dtype=torch.int64)
    assert owner.try_call(binding.worker, blocks, states)
    assert [call.args for call in binding.range_launch.call_args_list] == [
        (binding.sentinel, states, first, last, 3, 10240, 128, 2048) for first, last in ranges
    ]
    binding.launch.assert_not_called()
    assert binding.upload.call_count == 2


@pytest.mark.parametrize(
    "ids",
    [
        *(list(range(0, 2 * count, 2)) for count in (2, 31, 32, 33, 65)),
        pytest.param([*range(63), 64], id="two-runs-64-ids"),
        pytest.param([*range(63), 64, 66], id="three-runs-65-ids"),
    ],
)
def test_recycled_bucket_boundaries_deduplicate_and_pad(binding, ids):
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    blocks = ids[::-1] + [0]
    binding.worker._pending_invalid_block_ids = blocks
    states = _tensor(binding.device, address=0x3000000, shape=(2,), dtype=torch.int64)
    assert owner.try_call(binding.worker, blocks, states)
    binding.range_launch.assert_not_called()
    binding.flag_launch.assert_not_called()
    padded = ids + [ids[-1]] * (-len(ids) % BUCKET)
    assert binding.launch.call_count == len(padded) // BUCKET
    for i, invocation in enumerate(binding.launch.call_args_list):
        chunk = padded[i * BUCKET : (i + 1) * BUCKET]
        assert invocation.args == (binding.sentinel, states, tuple(chunk), 3, 10240, 128, 2048)


@pytest.mark.parametrize("active,count,use_flags", [(7, 255, False), (7, 256, True), (8, 64, False), (8, 65, True)])
def test_sparse_dispatch_uses_live_states(binding, active, count, use_flags):
    for t in binding.tables:
        t.shape = (8, 10240)
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    states = _tensor(binding.device, address=0x3000000, shape=(active,), dtype=torch.int64)
    blocks = list(range(1, 2 * count, 2)) + [1]
    binding.worker._pending_invalid_block_ids = blocks
    assert owner.try_call(binding.worker, blocks, states)
    assert binding.flag_launch.call_count == int(use_flags)
    assert binding.launch.call_count == (0 if use_flags else (count + BUCKET - 1) // BUCKET)


@pytest.mark.parametrize("page_rows,shift,width", [(128, 7, 1), (1792, 8, 7)])
def test_sparse_windows_reuse_warmup_and_clear_stale_flags(binding, page_rows, shift, width):
    binding.worker.kernel_block_size = page_rows
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    states = _tensor(binding.device, address=0x3000000, shape=(2,), dtype=torch.int64)
    capacity = recycled.RECYCLED_FLAG_COUNT // width
    for offset in (1, 2):
        ids = [0, *range(offset, offset + 508, 2), capacity - 1]
        blocks = [11 + i for i in reversed(ids)] + [11]
        binding.worker._pending_invalid_block_ids = blocks
        assert owner.try_call(binding.worker, blocks, states)
        binding.flag_launch.assert_called_with(
            binding.sentinel, states, binding.flags, 11 * width, 3, 10240, shift, 2048
        )
        expected = torch.zeros_like(binding.flags)
        for i in ids:
            expected[i * width : (i + 1) * width] = 1
        assert torch.equal(binding.flags, expected)
    binding.flag_warmup.assert_called_once()
    binding.warmup.assert_called_once()
    assert binding.flag_launch.call_count == 2
    binding.launch.assert_not_called()


@pytest.mark.parametrize(
    "reason", ["capture", "stream", "owner", "foreign-list", "empty", "negative", "overflow", "noninteger"]
)
def test_runtime_changes_fall_back_without_launch(binding, monkeypatch, reason):
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    states = _tensor(binding.device, address=0x3000000, shape=(2,), dtype=torch.int64)
    blocks = binding.worker._pending_invalid_block_ids
    if reason == "capture":
        binding.worker.backend.is_current_stream_capturing.return_value = True
    elif reason == "stream":
        monkeypatch.setattr(recycled.torch.accelerator, "current_stream", lambda: object())
    elif reason == "owner":
        binding.worker.leader_runtimes[0].index_group.device_global_indices = SimpleNamespace()
    elif reason == "foreign-list":
        blocks = list(blocks)
    elif reason == "empty":
        blocks.clear()
    elif reason == "negative":
        blocks[:] = [-1]
    elif reason == "overflow":
        blocks[:] = [2**31 // 128]
    else:
        blocks[:] = [1.5]
    assert not owner.try_call(binding.worker, blocks, states)
    binding.launch.assert_not_called()
    binding.range_launch.assert_not_called()


def test_recycled_ids_use_precompiled_kernel_without_per_bucket_upload(binding):
    compiled = binding.warmup.return_value
    compiled.src.signature = {"blocks": ("i32",) * BUCKET}
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    states = _tensor(binding.device, address=0x3000000, shape=(2,), dtype=torch.int64)
    assert owner.try_call(binding.worker, binding.worker._pending_invalid_block_ids, states)
    assert compiled.__getitem__.call_args_list == [call((2, 1, 5)), call((2, 2, 5))]
    binding.launch.assert_called_once_with(binding.sentinel, states, (1,) + (9,) * (BUCKET - 1))
    assert binding.upload.call_count == 2


def test_legacy_launcher_flattens_blocks_after_warmup(binding):
    binding.sentinel_launch.side_effect = [TypeError("launch expects 47 arguments, got 16"), None]
    owner = recycled.RecycledGroupInvalidator.bind(binding.worker)
    assert binding.sentinel_launch.call_args_list == [
        call(binding.sentinel, binding.sentinel, (0,) * BUCKET, 3, 10240, 128, 2048),
        call(binding.sentinel, binding.sentinel, *([0] * BUCKET), 3, 10240, 128, 2048),
    ]
    states = _tensor(binding.device, address=0x3000000, shape=(2,), dtype=torch.int64)
    assert owner.try_call(binding.worker, binding.worker._pending_invalid_block_ids, states)
    binding.launch.assert_called_once_with(binding.sentinel, states, 1, *([9] * (BUCKET - 1)), 3, 10240, 128, 2048)


@pytest.mark.parametrize("message", ["launch expects 17 arguments, got 16", "invalid argument type"])
def test_unrelated_warmup_errors_propagate(binding, message):
    binding.sentinel_launch.side_effect = TypeError(message)
    with pytest.raises(TypeError, match=message):
        recycled.RecycledGroupInvalidator.bind(binding.worker)
    binding.sentinel_launch.assert_called_once()
