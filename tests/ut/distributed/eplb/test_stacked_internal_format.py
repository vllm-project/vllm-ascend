# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch_npu
from vllm.distributed.eplb import rebalance_execute as _rebalance_execute

from vllm_ascend.distributed.eplb.eplb_communicator import (
    AscendGlooEplbCommunicator,
    AscendHixlEplbCommunicator,
    _allocate_receive_buffer,
)
from vllm_ascend.distributed.eplb.explicit_transfer import stage_explicit_layer_transfer
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendRoutedExperts,
    EplbStackedInternalTensor,
)
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.base import AscendMoEScheme
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    ACL_FORMAT_NCDHW,
    SWAP_BLOCKS_D2D,
    SWAP_BLOCKS_D2H,
    SWAP_BLOCKS_H2D,
    is_internal_npu_format,
)


class _FakeNpuDevice:
    type = "npu"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeNpuDevice)


def _install_fake_swap_blocks_batch(monkeypatch):
    calls: list[tuple[list[int], list[int], list[int], int]] = []

    def fake_swap(src_ptrs, dst_ptrs, sizes, direction):
        calls.append((src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist(), int(direction)))

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", fake_swap, raising=False)
    return calls


def _mock_npu_storages(monkeypatch, storage_formats: dict[int, int]):
    fake_npu = _FakeNpuDevice()
    cpu_dev = torch.device("cpu")

    def fake_device(self):
        return fake_npu if self.untyped_storage().data_ptr() in storage_formats else cpu_dev

    def fake_format(tensor):
        return storage_formats.get(tensor.untyped_storage().data_ptr(), ACL_FORMAT_FRACTAL_ND)

    monkeypatch.setattr(torch.Tensor, "device", property(fake_device))
    monkeypatch.setattr(torch_npu, "get_npu_format", fake_format, raising=False)


@pytest.mark.parametrize(
    "fmt,expected",
    [
        (0, False),
        (ACL_FORMAT_FRACTAL_ND, False),
        (ACL_FORMAT_NCDHW, False),
        (ACL_FORMAT_FRACTAL_NZ, True),
        (50, True),
    ],
)
def test_is_internal_npu_format_excludes_linear_formats(monkeypatch, fmt, expected):
    tensor = torch.empty((2, 4), dtype=torch.uint8)
    _mock_npu_storages(monkeypatch, {tensor.untyped_storage().data_ptr(): fmt})
    assert is_internal_npu_format(tensor) is expected


def test_routed_experts_wraps_stacked_internal_format_and_validates_storage(monkeypatch):
    weight_nz = torch.empty((2, 4, 8), dtype=torch.uint8)
    scale_ncdhw = torch.empty((2, 4, 2, 2), dtype=torch.uint8)
    transposed_nz = torch.empty((2, 8, 4), dtype=torch.uint8).transpose(1, 2)
    padded_parent = torch.empty((3, 4, 8), dtype=torch.uint8)
    padded_slice = padded_parent[:2]
    _mock_npu_storages(
        monkeypatch,
        {
            weight_nz.untyped_storage().data_ptr(): 50,
            scale_ncdhw.untyped_storage().data_ptr(): ACL_FORMAT_NCDHW,
            transposed_nz.untyped_storage().data_ptr(): ACL_FORMAT_FRACTAL_NZ,
            padded_parent.untyped_storage().data_ptr(): 50,
        },
    )

    class _Scheme(AscendMoEScheme):
        def get_weight(self, *args, **kwargs):
            return {}

        def get_dynamic_quant_param(self, *args, **kwargs):
            return {}

        def apply(self, *args, **kwargs):
            raise AssertionError("No forward expected")

        def get_eplb_weight_views(self, _layer):
            return [weight_nz, scale_ncdhw]

    routed = AscendRoutedExperts.__new__(AscendRoutedExperts)
    routed.local_num_experts = 2
    routed.quant_method = AscendFusedMoEMethod(_Scheme(), MagicMock())

    views = list(routed.get_expert_weights())
    assert isinstance(views[0], EplbStackedInternalTensor)
    assert isinstance(views[0], torch.Tensor)
    assert views[0].data_ptr() == weight_nz.data_ptr()
    assert tuple(views[0].shape) == (2, 4, 8)
    assert isinstance(views[0].view(torch.uint8), EplbStackedInternalTensor)
    assert not isinstance(views[1], EplbStackedInternalTensor)
    assert tuple(views[1].shape) == (2, 16)

    # Non-contiguous internal-format views fall through to the existing check.
    class _TransposedScheme(_Scheme):
        def get_eplb_weight_views(self, _layer):
            return [transposed_nz]

    routed.quant_method = AscendFusedMoEMethod(_TransposedScheme(), MagicMock())
    with pytest.raises(ValueError, match="flattenable without a copy"):
        routed.get_expert_weights()

    # Stacked internal-format views with excess/padded storage are rejected.
    class _PaddedScheme(_Scheme):
        def get_eplb_weight_views(self, _layer):
            return [padded_slice]

    routed.quant_method = AscendFusedMoEMethod(_PaddedScheme(), MagicMock())
    with pytest.raises(ValueError, match="tightly packed storage"):
        routed.get_expert_weights()


def test_empty_like_preserves_npu_format_and_unwraps_cpu_staging(monkeypatch):
    raw_nz = torch.empty((2, 4, 8), dtype=torch.uint8)
    scale_nd = torch.empty((2, 16), dtype=torch.uint8)
    storage_formats = {
        raw_nz.untyped_storage().data_ptr(): 50,
        scale_nd.untyped_storage().data_ptr(): ACL_FORMAT_FRACTAL_ND,
    }
    allocated: list[tuple[torch.Size, int]] = []

    def fake_empty_with_format(*, size, dtype, layout, device, acl_format):
        t = torch.empty(size, dtype=dtype, layout=layout)
        storage_formats[t.untyped_storage().data_ptr()] = acl_format
        allocated.append((size, acl_format))
        return t

    _mock_npu_storages(monkeypatch, storage_formats)
    monkeypatch.setattr(torch_npu, "empty_with_format", fake_empty_with_format, raising=False)

    wrapped = EplbStackedInternalTensor.wrap(raw_nz)
    buf = torch.empty_like(wrapped)
    assert isinstance(buf, EplbStackedInternalTensor)
    assert allocated == [(torch.Size([2, 4, 8]), 50)]

    # Staging allocation with explicit device="cpu" returns a plain CPU tensor.
    cpu_staging = torch.empty_like(wrapped[0], device="cpu")
    assert type(cpu_staging) is torch.Tensor
    assert cpu_staging.device.type == "cpu"

    # Multi-layout receive buffer allocation preserves EplbStackedInternalTensor.
    layer_buf = _allocate_receive_buffer([wrapped, scale_nd])
    assert isinstance(layer_buf[0], EplbStackedInternalTensor)
    assert type(layer_buf[1]) is torch.Tensor


def test_upstream_copy_rows_move_to_buffer_and_explicit_transfer(monkeypatch):
    src_nz = EplbStackedInternalTensor.wrap(torch.empty((2, 4, 8), dtype=torch.uint8))
    dst_nz = EplbStackedInternalTensor.wrap(torch.empty((2, 4, 8), dtype=torch.uint8))
    src_nd = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    dst_nd = torch.zeros_like(src_nd)
    calls = _install_fake_swap_blocks_batch(monkeypatch)
    _mock_npu_storages(
        monkeypatch,
        {
            src_nz.untyped_storage().data_ptr(): 50,
            dst_nz.untyped_storage().data_ptr(): 50,
        },
    )

    # 1. Self-copy warmup (as in upstream EplbState.add_model) skips D2D DMA.
    _rebalance_execute.copy_rows([src_nz, dst_nd], [0], [src_nz, src_nd], [0])
    assert calls == []
    torch.testing.assert_close(dst_nd[0], torch.tensor([1.0, 2.0]))

    # 2. Upstream rebalance_execute.copy_rows (no patch_eplb hook needed).
    dst_nd.zero_()
    _rebalance_execute.copy_rows([dst_nz, dst_nd], [0, 1], [src_nz, src_nd], [1, 0])
    torch.testing.assert_close(dst_nd, torch.tensor([[3.0, 4.0], [1.0, 2.0]]))

    # 3. Upstream rebalance_execute.move_to_buffer local moves (default/sync policy).
    dst_nd.zero_()
    comm = MagicMock()
    comm.needs_recv_rows = False
    _rebalance_execute.move_to_buffer(
        num_local_experts=2,
        old_indices=np.array([0, 1], dtype=np.int64),
        new_indices=np.array([1, 0], dtype=np.int64),
        expert_weights=[src_nz, src_nd],
        expert_weights_buffers=[dst_nz, dst_nd],
        stream=None,
        ep_rank=0,
        communicator=comm,
    )
    torch.testing.assert_close(dst_nd, torch.tensor([[3.0, 4.0], [1.0, 2.0]]))

    # 4. Explicit transfer local moves.
    dst_nd.zero_()
    comm_explicit = MagicMock()
    comm_explicit.receiver_initiated = False
    stage_explicit_layer_transfer(
        torch.tensor([0, 1]),
        torch.tensor([1, 0]),
        np.array([[0, 0]]),
        np.array([[1, 0]]),
        [src_nz, src_nd],
        [dst_nz, dst_nd],
        SimpleNamespace(size=lambda: 1, rank=lambda: 0),
        comm_explicit,
        stream=nullcontext(),
    )
    torch.testing.assert_close(dst_nd, torch.tensor([[3.0, 4.0], [1.0, 2.0]]))

    row_bytes = 32
    s0, s1 = src_nz.data_ptr(), src_nz.data_ptr() + row_bytes
    d0, d1 = dst_nz.data_ptr(), dst_nz.data_ptr() + row_bytes
    expected_pair = [
        ([s1], [d0], [row_bytes], SWAP_BLOCKS_D2D),
        ([s0], [d1], [row_bytes], SWAP_BLOCKS_D2D),
    ]
    assert calls == expected_pair * 3

    # 5. Direct D2H / H2D copy_ and invalid mismatch rejection.
    calls.clear()
    cpu_row = torch.empty((4, 8), dtype=torch.uint8)
    cpu_row.copy_(src_nz[1], non_blocking=True)
    dst_nz[0].copy_(cpu_row, non_blocking=True)
    assert calls == [
        ([s1], [cpu_row.data_ptr()], [row_bytes], SWAP_BLOCKS_D2H),
        ([cpu_row.data_ptr()], [d0], [row_bytes], SWAP_BLOCKS_H2D),
    ]
    with pytest.raises(RuntimeError, match="contiguous tensors with matching shape and dtype"):
        dst_nz[0].copy_(torch.empty((8, 4), dtype=torch.uint8))


@pytest.mark.parametrize("num_local_experts", [1, 3])
def test_gloo_batches_swap_blocks_batch_for_stacked_internal_format(monkeypatch, num_local_experts):
    src_nz = EplbStackedInternalTensor.wrap(torch.empty((num_local_experts, 4, 8), dtype=torch.uint8))
    buf_nz = EplbStackedInternalTensor.wrap(torch.empty((num_local_experts, 4, 8), dtype=torch.uint8))
    calls = _install_fake_swap_blocks_batch(monkeypatch)
    _mock_npu_storages(
        monkeypatch,
        {
            src_nz.untyped_storage().data_ptr(): 50,
            buf_nz.untyped_storage().data_ptr(): 50,
        },
    )
    format_cast = MagicMock()
    monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast)

    communicator = AscendGlooEplbCommunicator(
        cpu_group=MagicMock(),
        expert_buffer=[buf_nz],
        all_expert_weights=[[src_nz]],
    )
    staging = [torch.empty((4, 8), dtype=torch.uint8) for _ in range(4)]
    monkeypatch.setattr(communicator, "_acquire_staging_buffer", MagicMock(side_effect=staging))
    monkeypatch.setattr("vllm_ascend.distributed.eplb.eplb_communicator.P2POp", lambda *a, **kw: object())
    monkeypatch.setattr("vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv", lambda _ops: [])

    class _GenericStream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def record_event(self):
            return SimpleNamespace(synchronize=lambda: None)

    communicator.set_stream(_GenericStream())

    first = 0
    last = num_local_experts - 1
    communicator.add_send([src_nz[first]], dst_rank=1, expert_id=0)
    communicator.add_send([src_nz[last]], dst_rank=2, expert_id=1)
    communicator.add_recv([buf_nz[first]], src_rank=1, expert_id=2)
    communicator.add_recv([buf_nz[last]], src_rank=2, expert_id=3)
    communicator.execute()

    format_cast.assert_not_called()
    assert calls == [
        (
            [src_nz[first].data_ptr(), src_nz[last].data_ptr()],
            [staging[0].data_ptr(), staging[1].data_ptr()],
            [32, 32],
            SWAP_BLOCKS_D2H,
        ),
        (
            [staging[2].data_ptr(), staging[3].data_ptr()],
            [buf_nz[first].data_ptr(), buf_nz[last].data_ptr()],
            [32, 32],
            SWAP_BLOCKS_H2D,
        ),
    ]


def test_hixl_supports_stacked_internal_format_wrapper(monkeypatch):
    src_nz = EplbStackedInternalTensor.wrap(torch.empty((2, 4, 8), dtype=torch.uint8))
    storage_formats = {src_nz.untyped_storage().data_ptr(): 50}

    def fake_empty_with_format(*, size, dtype, layout, device, acl_format):
        t = torch.empty(size, dtype=dtype, layout=layout)
        storage_formats[t.untyped_storage().data_ptr()] = acl_format
        return t

    _mock_npu_storages(monkeypatch, storage_formats)
    monkeypatch.setattr(torch_npu, "empty_with_format", fake_empty_with_format, raising=False)

    buf_nz = torch.empty_like(src_nz)
    cpu_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    comm = AscendHixlEplbCommunicator(cpu_group, [[src_nz]], [buf_nz])
    comm._prepare()
    meta = comm._local_send_meta()
    assert meta[(0, 0)] == ((src_nz.data_ptr(), src_nz.data_ptr() + 32), 32)
