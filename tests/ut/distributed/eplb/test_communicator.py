# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import torch
import torch_npu
from vllm.distributed.eplb.eplb_communicator import (
    EplbCommunicator,
    TorchDistGlooStagedEplbCommunicator,
)

from vllm_ascend.distributed.eplb import eplb_communicator
from vllm_ascend.distributed.eplb.eplb_communicator import AscendGlooEplbCommunicator, AscendHcclEplbCommunicator
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, EplbExpertTensorList
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.base import AscendMoEScheme
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


@pytest.fixture
def communicator(monkeypatch):
    monkeypatch.setattr(EplbCommunicator, "_log_initialized", lambda self: None)
    return AscendGlooEplbCommunicator(cpu_group=MagicMock())


def test_communicator_reuses_upstream_gloo_staging(communicator):
    assert isinstance(communicator, TorchDistGlooStagedEplbCommunicator)
    assert communicator.needs_profile_buffer_reservation is False


def test_execute_uses_group_local_peer_ranks(communicator, monkeypatch):
    send_tensor = torch.arange(2)
    recv_tensor = torch.zeros(2)
    communicator.add_send([send_tensor], dst_rank=1, expert_id=3)
    communicator.add_recv([recv_tensor], src_rank=0, expert_id=3)
    staging_tensors = [torch.empty_like(send_tensor), torch.empty_like(recv_tensor)]
    monkeypatch.setattr(
        communicator,
        "_acquire_staging_buffer",
        MagicMock(side_effect=staging_tensors),
    )
    p2p_op = MagicMock(side_effect=lambda *args, **kwargs: (args, kwargs))
    monkeypatch.setattr("vllm_ascend.distributed.eplb.eplb_communicator.P2POp", p2p_op)
    stream = MagicMock()
    communicator.set_stream(stream)

    def start_p2p(_ops):
        stream.record_event.return_value.synchronize.assert_called_once_with()
        return []

    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv",
        start_p2p,
    )

    communicator.execute()

    stream.record_event.assert_called_once_with()
    stream.synchronize.assert_not_called()
    assert p2p_op.call_args_list == [
        call(torch.distributed.isend, staging_tensors[0], group=communicator._cpu_group, group_peer=1),
        call(torch.distributed.irecv, staging_tensors[1], group=communicator._cpu_group, group_peer=0),
    ]


def test_pinned_staging_buffers_are_reused_between_transfers(communicator, monkeypatch):
    allocated = [object(), object()]
    empty_like = MagicMock(side_effect=allocated)
    monkeypatch.setattr(torch, "empty_like", empty_like)
    tensor = torch.zeros((2, 3), dtype=torch.float32)

    first_transfer: dict[tuple[torch.dtype, tuple[int, ...]], int] = {}
    assert communicator._acquire_staging_buffer(tensor, first_transfer) is allocated[0]
    assert communicator._acquire_staging_buffer(tensor, first_transfer) is allocated[1]

    second_transfer: dict[tuple[torch.dtype, tuple[int, ...]], int] = {}
    assert communicator._acquire_staging_buffer(tensor, second_transfer) is allocated[0]
    assert empty_like.call_count == 2
    empty_like.assert_called_with(tensor, device="cpu", pin_memory=True)


def test_execute_uses_current_device_stream_when_stream_is_unset(communicator, monkeypatch):
    tensor = torch.zeros(1)
    communicator.add_send([tensor], dst_rank=0, expert_id=3)
    monkeypatch.setattr(communicator, "_acquire_staging_buffer", lambda *_args: tensor)
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.P2POp",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv",
        lambda _ops: [],
    )
    current_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: current_stream)

    communicator.execute()

    current_stream.record_event.assert_called_once_with()
    current_stream.record_event.return_value.synchronize.assert_called_once_with()
    current_stream.synchronize.assert_not_called()


@pytest.mark.parametrize(
    "device_type,npu_format",
    [("cpu", ACL_FORMAT_FRACTAL_ND), ("npu", ACL_FORMAT_FRACTAL_ND), ("npu", ACL_FORMAT_FRACTAL_NZ)],
)
def test_execute_converts_nz_receives_on_device(communicator, monkeypatch, device_type, npu_format):
    recv_tensor = MagicMock()
    recv_tensor.device.type = device_type
    staging_tensor = MagicMock()
    nz_tensor = MagicMock()
    communicator.add_recv([recv_tensor], src_rank=0, expert_id=3)
    monkeypatch.setattr(communicator, "_acquire_staging_buffer", lambda *_args: staging_tensor)
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.P2POp",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv",
        lambda _ops: [],
    )
    monkeypatch.setattr(torch.accelerator, "current_stream", MagicMock())
    get_format = MagicMock(return_value=npu_format)
    format_cast = MagicMock(return_value=nz_tensor)
    monkeypatch.setattr(torch_npu, "get_npu_format", get_format, raising=False)
    monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast)

    communicator.execute()

    if device_type == "npu" and npu_format == ACL_FORMAT_FRACTAL_NZ:
        staging_tensor.to.assert_called_once_with(recv_tensor.device, non_blocking=True)
        format_cast.assert_called_once_with(staging_tensor.to.return_value, ACL_FORMAT_FRACTAL_NZ)
        recv_tensor.copy_.assert_called_once_with(nz_tensor, non_blocking=True)
    else:
        staging_tensor.to.assert_not_called()
        format_cast.assert_not_called()
        recv_tensor.copy_.assert_called_once_with(staging_tensor, non_blocking=True)
    if device_type == "cpu":
        get_format.assert_not_called()


def test_execute_applies_the_cast_of_each_layout_buffer(monkeypatch):
    """Two layouts in one rearrange receive with their own cast parameters."""
    spec_a = NzCastSpec(customize_dtype=torch.float8_e4m3fn, input_dtype=torch.bfloat16)
    spec_b = NzCastSpec(customize_dtype=torch.float8_e4m3fn, input_dtype=torch.float16)

    def destination(shape, stride):
        tensor = MagicMock()
        tensor.device.type = "npu"
        tensor.shape = shape
        tensor.stride.return_value = stride
        tensor.dtype = torch.int8
        return tensor

    layer_a_tensors = [destination((2, 2), (2, 1)), destination((2, 2), (2, 1))]
    layer_b_tensors = [destination((4, 1), (1, 1)), destination((4, 1), (1, 1))]
    layer_a = [EplbExpertTensorList(layer_a_tensors, spec_a)]
    layer_b = [EplbExpertTensorList(layer_b_tensors, spec_b)]
    monkeypatch.setattr(eplb_communicator, "_allocate_receive_buffer", lambda _views: layer_b)
    communicator = AscendGlooEplbCommunicator(
        cpu_group=MagicMock(),
        expert_buffer=layer_a,
        all_expert_weights=[layer_a, layer_b],
    )

    staging_tensor = MagicMock()
    communicator.add_recv([layer_a_tensors[0]], src_rank=0, expert_id=0)
    communicator.add_recv([layer_b_tensors[0]], src_rank=0, expert_id=1)
    monkeypatch.setattr(communicator, "_acquire_staging_buffer", lambda *_args: staging_tensor)
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.P2POp",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv",
        lambda _ops: [],
    )
    monkeypatch.setattr(torch.accelerator, "current_stream", MagicMock())
    monkeypatch.setattr(torch_npu, "get_npu_format", MagicMock(return_value=ACL_FORMAT_FRACTAL_NZ), raising=False)
    format_cast = MagicMock()
    monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast)

    communicator.execute()

    casts = [call.kwargs for call in format_cast.call_args_list]
    assert spec_a.cast_kwargs() in casts
    assert spec_b.cast_kwargs() in casts


def _staged_recv(monkeypatch, npu_format, cast_spec=None, expert_buffer=None):
    """Drive one receive into a buffer tensor that reports ``npu_format``.

    The communicator learns each buffer's cast at construction, the way the
    HIXL one learns the weights, and upstream hands add_recv() those exact
    buffer tensors.
    """
    if expert_buffer is None:
        destination = MagicMock()
        destination.device.type = "npu"
        expert_buffer = [EplbExpertTensorList([destination], cast_spec)]
    else:
        destination = expert_buffer[0][0]
    communicator = AscendGlooEplbCommunicator(cpu_group=MagicMock(), expert_buffer=expert_buffer)
    staging_tensor = MagicMock()
    communicator.add_recv([destination], src_rank=0, expert_id=3)
    monkeypatch.setattr(communicator, "_acquire_staging_buffer", lambda *_args: staging_tensor)
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.P2POp",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv",
        lambda _ops: [],
    )
    monkeypatch.setattr(torch.accelerator, "current_stream", MagicMock())
    monkeypatch.setattr(torch_npu, "get_npu_format", MagicMock(return_value=npu_format), raising=False)
    format_cast = MagicMock()
    monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast)
    return communicator, destination, staging_tensor, format_cast


def test_execute_rebuilds_a_c0_variant_with_the_destination_cast(monkeypatch):
    """FRACTAL_NZ_C0_16 destinations need the cast that produced them.

    Converting to plain FRACTAL_NZ yields a different storage description, and
    copy_ refuses internal-format tensors whose descriptions disagree, so the
    hardcoded conversion made every parameterized expert weight unreachable.
    """
    spec = NzCastSpec(customize_dtype=torch.float8_e4m3fn, input_dtype=torch.bfloat16)
    communicator, destination, staging_tensor, format_cast = _staged_recv(monkeypatch, 50, spec)

    communicator.execute()

    format_cast.assert_called_once_with(
        staging_tensor.to.return_value,
        ACL_FORMAT_FRACTAL_NZ,
        **spec.cast_kwargs(),
    )
    destination.copy_.assert_called_once_with(format_cast.return_value, non_blocking=True)


def test_execute_rejects_an_internal_format_whose_cast_is_unknown(monkeypatch):
    """Name the missing contract instead of failing inside copy_.

    Without the parameters the conversion lands on plain FRACTAL_NZ and copy_
    reports a storage-description mismatch, which says nothing about the quant
    method that has to report its cast.
    """
    communicator, destination, _, format_cast = _staged_recv(monkeypatch, 50, None)

    with pytest.raises(RuntimeError, match="get_eplb_weight_views"):
        communicator.execute()

    format_cast.assert_not_called()
    destination.copy_.assert_not_called()


def test_the_cast_travels_from_the_quant_method_to_the_receive_buffers():
    """The buffers are what the receive path writes into, so they carry the cast.

    A quant method hands the cast over on the view it exports; the layer keeps
    it through get_expert_weights(), the upstream buffer allocation inherits it
    through empty_like, and the communicator finds it by buffer identity. The
    adapter sits in the middle of that chain in production.
    """
    spec = NzCastSpec(customize_dtype=torch.float8_e4m3fn, input_dtype=torch.bfloat16)

    class _Scheme(AscendMoEScheme):
        def get_weight(self, *args, **kwargs):
            return {}

        def get_dynamic_quant_param(self, *args, **kwargs):
            return {}

        def apply(self, *args, **kwargs):
            raise AssertionError("Exporting EPLB weight views runs no forward pass.")

        def get_eplb_weight_views(self, layer):
            experts = [torch.ones(3, 4, dtype=torch.int8) for _ in range(2)]
            return [EplbExpertTensorList(experts, spec)]

    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    routed_experts.local_num_experts = 2
    routed_experts.quant_method = AscendFusedMoEMethod(_Scheme(), MagicMock())
    views = list(routed_experts.get_expert_weights())

    # Upstream allocates one buffer set from the first layer's views.
    expert_buffer = [torch.empty_like(view) for view in views]
    communicator = AscendGlooEplbCommunicator(cpu_group=MagicMock(), expert_buffer=expert_buffer)

    for destination in expert_buffer[0]:
        assert communicator._destination_cast_kwargs(destination) == spec.cast_kwargs()


@pytest.mark.parametrize("communicator_cls", [AscendGlooEplbCommunicator, AscendHcclEplbCommunicator])
def test_a_layer_of_another_expert_layout_gets_its_own_receive_buffers(communicator_cls):
    """Only the layers sharing the first layer's expert layout can reuse its buffer.

    A model mixing quantization formats exports views of other shapes, and a layer cast with other parameters also
    needs its buffer to carry that cast.
    """
    spec = NzCastSpec(customize_dtype=torch.float8_e4m3fn)
    packed_spec = NzCastSpec(customize_dtype=torch.bfloat16)
    shared = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)], spec)]
    same_layout_layer = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)], spec)]
    # An int4-packed layer keeps per-channel scales and adds scale_bias views.
    packed_layer = [
        EplbExpertTensorList([torch.ones(2, 2, dtype=torch.int8) for _ in range(2)], packed_spec),
        EplbExpertTensorList([torch.ones(4, 1) for _ in range(2)]),
    ]

    communicator = communicator_cls(
        MagicMock(),
        expert_buffer=shared,
        all_expert_weights=[same_layout_layer, packed_layer],
    )

    assert communicator.expert_buffer_for_layer(0) is shared
    packed = communicator.expert_buffer_for_layer(1)
    assert packed is not shared
    assert [tuple(tensor.shape) for tensor in packed[0]] == [(2, 2), (2, 2)]
    assert packed[0].nz_cast_spec is packed_spec
    if isinstance(communicator, AscendGlooEplbCommunicator):
        assert communicator._destination_cast_kwargs(packed[0][1]) == packed_spec.cast_kwargs()


@pytest.mark.parametrize("fmt", [0, 30, ACL_FORMAT_FRACTAL_NZ])
@pytest.mark.parametrize(
    "make_weight, matches_nd",
    [
        pytest.param(lambda w: w, True, id="flat"),
        pytest.param(lambda w: w[:2], True, id="prefix"),
        pytest.param(lambda w: w[1:], False, id="nonzero-offset"),
        pytest.param(lambda w: w.view(3, 2, 4), False, id="3d"),
        pytest.param(lambda w: w.t(), False, id="noncontiguous"),
    ],
)
def test_flat_expert_receive_buffer_format(monkeypatch, fmt, make_weight, matches_nd):
    weight = make_weight(torch.empty(3, 8, dtype=torch.uint8))
    buffer = [torch.empty_like(weight)]
    assert buffer[0].stride() == weight.stride()
    monkeypatch.setattr(torch.Tensor, "device", MagicMock(type="npu"))
    monkeypatch.setattr(
        torch_npu, "get_npu_format", lambda t: ACL_FORMAT_FRACTAL_ND if t is buffer[0] else fmt, raising=False
    )
    if not matches_nd or fmt == ACL_FORMAT_FRACTAL_NZ:
        with pytest.raises(ValueError, match="does not match the expert layout"):
            eplb_communicator._group_receive_buffers(buffer, [[weight]])
    else:
        layers, _ = eplb_communicator._group_receive_buffers(buffer, [[weight]])
        assert layers[0] is buffer


def test_flat_expert_lists_reuse_nd_buffer(monkeypatch):
    weights = EplbExpertTensorList([torch.empty(2, 8) for _ in range(2)])
    dense_weights = EplbExpertTensorList([torch.empty_like(t) for t in weights])
    buffer = [EplbExpertTensorList([torch.empty_like(t) for t in weights])]
    formats = {id(t): 30 for t in weights}
    monkeypatch.setattr(torch.Tensor, "device", MagicMock(type="npu"))
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda t: formats.get(id(t), ACL_FORMAT_FRACTAL_ND), raising=False)

    layers, groups = eplb_communicator._group_receive_buffers(buffer, [[weights], [dense_weights]])
    assert len(groups) == 1
    assert layers[0] is layers[1] is buffer


def test_a_receive_buffer_whose_layout_differs_from_layer_zero_is_rejected():
    """A buffer that does not describe layer 0 must be refused at registration."""
    packed_layer = [
        EplbExpertTensorList([torch.ones(2, 2, dtype=torch.int8) for _ in range(2)]),
        EplbExpertTensorList([torch.ones(4, 1) for _ in range(2)]),
    ]
    mismatched_buffer = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])]

    with pytest.raises(ValueError, match="does not match the expert layout of the first MoE layer"):
        AscendGlooEplbCommunicator(
            cpu_group=MagicMock(),
            expert_buffer=mismatched_buffer,
            all_expert_weights=[packed_layer],
        )


def test_an_empty_receive_buffer_with_registered_layers_is_rejected():
    """An empty buffer must be refused at registration, not after flattening hides it."""
    layer = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])]

    with pytest.raises(ValueError, match="needs an expert receive buffer"):
        AscendGlooEplbCommunicator(
            cpu_group=MagicMock(),
            expert_buffer=[],
            all_expert_weights=[layer],
        )


def test_layers_whose_views_only_differ_in_stride_get_their_own_buffer():
    """Strides and NPU storage format are layout identity: transposed views must not share."""
    shared = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])]
    same_layout_layer = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])]
    transposed_layer = [EplbExpertTensorList([torch.ones(4, 2, dtype=torch.int8).t() for _ in range(2)])]

    communicator = AscendGlooEplbCommunicator(
        cpu_group=MagicMock(),
        expert_buffer=shared,
        all_expert_weights=[same_layout_layer, transposed_layer],
    )

    assert communicator.expert_buffer_for_layer(0) is shared
    transposed = communicator.expert_buffer_for_layer(1)
    assert transposed is not shared
    # The replacement keeps the stride: a contiguous buffer would silently reinterpret the view.
    assert [tuple(tensor.stride()) for tensor in transposed[0]] == [
        tuple(tensor.stride()) for tensor in transposed_layer[0]
    ]


def test_layers_whose_views_only_differ_in_npu_storage_format_get_their_own_buffer(monkeypatch):
    """The ACL storage format is layout identity as much as the stride."""
    formats: dict[int, int] = {}
    monkeypatch.setattr(eplb_communicator, "_npu_storage_format", lambda tensor: formats.get(id(tensor)))
    nz = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])]
    nd_list = [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])]
    for tensor, fmt in [(tensor, ACL_FORMAT_FRACTAL_NZ) for tensor in nz[0]] + [
        (tensor, ACL_FORMAT_FRACTAL_ND) for tensor in nd_list[0]
    ]:
        formats[id(tensor)] = fmt
    own = [torch.empty(2, 4, dtype=torch.int8) for _ in range(2)]
    monkeypatch.setattr(eplb_communicator, "_allocate_receive_buffer", lambda _layer_views: own)

    communicator = AscendGlooEplbCommunicator(cpu_group=MagicMock(), expert_buffer=nz, all_expert_weights=[nz, nd_list])

    assert communicator.expert_buffer_for_layer(0) is nz
    assert communicator.expert_buffer_for_layer(1) is own


def _hccl_group(rank=0, size=1):
    return SimpleNamespace(rank=lambda: rank, size=lambda: size)


@pytest.mark.parametrize(("batch_bytes", "rounds"), [(64, 1), (5, 8)])
def test_hccl_exchanges_sorted_experts_in_byte_rounds(monkeypatch, batch_bytes, rounds):
    groups = [_hccl_group(rank, 4) for rank in range(4)]
    comms = [AscendHcclEplbCommunicator(group, max_batch_bytes=batch_bytes) for group in groups]
    strided = torch.arange(6, dtype=torch.int32).view(2, 3).t()
    offset = torch.arange(5, dtype=torch.int16)[1:]
    small = torch.tensor([17, 31], dtype=torch.uint8)
    extra = torch.tensor([55, 63], dtype=torch.uint8)
    dest = torch.full((3, 4), -1, dtype=torch.int32)
    offset_dest = torch.full((5,), -1, dtype=torch.int16)
    other = torch.empty_like(small)
    tail = torch.empty_like(extra)
    first_peer = torch.empty(1, dtype=torch.int32)
    second_peer = torch.empty_like(small)
    comms[0].add_send([offset], 2, 7)
    comms[0].add_send([torch.tensor([42], dtype=torch.int32)], 1, 5)
    comms[0].add_send([strided, small], 2, 3)
    comms[0].add_send([extra], 2, 3)
    comms[1].add_send([small], 2, 9)
    comms[1].add_recv([first_peer], 0, 5)
    comms[2].add_recv([second_peer], 1, 9)
    comms[2].add_recv([dest[:, ::2], other], 0, 3)
    comms[2].add_recv([offset_dest[1:]], 0, 7)
    comms[2].add_recv([tail], 0, 3)
    messages = {}
    calls = [0] * len(groups)

    def reduce_max(value, *, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        assert value.item() == [40, 4, 38, 0][group.rank()]
        value.fill_(40)

    def exchange(output, input, *, output_split_sizes, input_split_sizes, group):
        rank = group.rank()
        index = calls[rank]
        calls[rank] += 1
        assert input.dtype == output.dtype == torch.uint8
        assert input.numel() and output.numel()
        assert input.numel() <= batch_bytes + len(groups) + 1
        assert output.numel() <= batch_bytes + len(groups) + 1
        if rank in (0, 2, 3):
            assert input_split_sizes[rank] == output_split_sizes[rank] == 1
        for peer, part in enumerate(input.split(input_split_sizes)):
            if part.numel():
                messages[rank, peer, index] = part.clone()
        for peer, part in enumerate(output.split(output_split_sizes)):
            if part.numel():
                payload = messages.pop((peer, rank, index))
                assert part.shape == payload.shape
                part.copy_(payload)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_max)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    for comm in comms:
        comm.execute()

    assert calls == [rounds] * len(groups)
    assert not messages
    assert torch.equal(dest[:, ::2], strided) and (dest[:, 1::2] == -1).all()
    assert torch.equal(offset_dest[1:], offset) and offset_dest[0] == -1
    assert torch.equal(other, small) and torch.equal(tail, extra)
    assert first_peer.item() == 42 and torch.equal(second_peer, small)


@pytest.mark.parametrize(("global_bytes", "rounds"), [(0, 0), (128 * 1024 * 1024, 1), (128 * 1024 * 1024 + 1, 2)])
def test_hccl_idle_rank_follows_global_size_with_default_batch_limit(monkeypatch, global_bytes, rounds):
    cpu_group = _hccl_group(size=2)
    device_group = _hccl_group(size=2)
    comm = AscendHcclEplbCommunicator(device_group, cpu_group=cpu_group)

    def reduce_max(value, *, op, group, async_op=False):
        assert group is cpu_group
        assert value.item() == 0
        assert async_op
        if value.dtype == torch.int32:
            return None
        value.fill_(global_bytes)
        return None

    exchange = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_max)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    comm.add_send([torch.empty(0)], 0, 0)
    comm.execute()
    assert comm.needs_profile_buffer_reservation is False
    assert exchange.call_count == rounds
    assert all(c.kwargs["group"] is device_group for c in exchange.call_args_list)
    comm.set_transfer_context(np.arange(1), 1)


@pytest.mark.parametrize(
    ("failure_phase", "expected_exchange_calls"),
    [
        ("send pack", 0),
        ("receive unpack", 2),
    ],
)
def test_hccl_peer_copy_failure_is_confirmed_before_or_after_exchange(
    monkeypatch, failure_phase, expected_exchange_calls
):
    acl, _, _ = _patch_npu_acl(monkeypatch, npu_format=ACL_FORMAT_FRACTAL_ND)
    device_groups = [_hccl_group(rank, 2) for rank in range(2)]
    cpu_groups = [_hccl_group(rank, 2) for rank in range(2)]
    comms = [AscendHcclEplbCommunicator(device_groups[rank], cpu_groups[rank]) for rank in range(2)]
    for rank, comm in enumerate(comms):
        comm._resolve_npu_stream = lambda rank=rank: (MagicMock(), rank)
    for comm in comms:
        comm.add_send([torch.ones(1, dtype=torch.uint8)], 0, 0)
        comm.add_recv([torch.empty(1, dtype=torch.uint8)], 0, 0)
        comm._global_max_bytes = MagicMock(return_value=1)

    acl_calls = [0, 0]
    failure_call = 1 if failure_phase == "send pack" else 2

    def memcpy_async(dst, capacity, src, length, kind, stream_ptr):
        del dst, capacity, src, length, kind
        acl_calls[stream_ptr] += 1
        if stream_ptr == 0 and acl_calls[stream_ptr] == failure_call:
            return 1
        return 0

    acl.rt.memcpy_async.side_effect = memcpy_async
    exchange = MagicMock()
    reduce_calls = [0, 0]
    confirmation_call = 2 if failure_phase == "send pack" else 3

    def reduce_failure_flag(value, *, op, group, async_op):
        assert op == torch.distributed.ReduceOp.MAX
        assert async_op
        rank = group.rank()
        reduce_calls[rank] += 1
        if rank == 0:
            assert value.item() == int(reduce_calls[rank] == confirmation_call)
        if rank == 1 and reduce_calls[rank] == confirmation_call:
            value.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_failure_flag)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)

    with pytest.raises(RuntimeError, match="memcpy_async failed with status 1"):
        comms[0].execute()
    with pytest.raises(RuntimeError, match="failed on another rank"):
        comms[1].execute()

    assert exchange.call_count == expected_exchange_calls
    assert not comms[0]._pending_sends and not comms[0]._pending_recvs
    assert not comms[1]._pending_sends and not comms[1]._pending_recvs


@pytest.mark.parametrize("failure_stage", ["all_reduce", "work.wait"])
def test_hccl_cpu_confirmation_failure_latches_fatal_error(monkeypatch, failure_stage):
    comm = AscendHcclEplbCommunicator(_hccl_group(size=2), _hccl_group(size=2))
    local_error = RuntimeError("local copy failed")
    group_error = RuntimeError("CPU group failed")
    work = MagicMock()
    if failure_stage == "all_reduce":
        all_reduce = MagicMock(side_effect=group_error)
    else:
        work.wait.side_effect = group_error
        all_reduce = MagicMock(return_value=work)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    with pytest.raises(RuntimeError, match="local copy failed") as error:
        comm._confirm_all_ranks(local_error, "send pack")

    assert error.value is local_error
    assert comm._fatal_error is group_error
    with pytest.raises(RuntimeError, match="failed fatally"):
        comm.execute()


def test_hccl_peer_transfer_preparation_failure_skips_size_and_exchange_collectives(monkeypatch):
    device_groups = [_hccl_group(rank, 2) for rank in range(2)]
    cpu_groups = [_hccl_group(rank, 2) for rank in range(2)]
    comms = [AscendHcclEplbCommunicator(device_groups[rank], cpu_groups[rank]) for rank in range(2)]
    for comm in comms:
        comm.add_send([torch.ones(1)], 0, 0)
        comm._global_max_bytes = MagicMock(return_value=1)
    comms[0]._describe_transfers = MagicMock(side_effect=RuntimeError("describe failed"))
    exchange = MagicMock()
    reduce_calls = [0, 0]

    def reduce_failure_flag(value, *, op, group, async_op):
        assert op == torch.distributed.ReduceOp.MAX
        assert async_op
        rank = group.rank()
        reduce_calls[rank] += 1
        if rank == 1:
            value.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_failure_flag)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)

    with pytest.raises(RuntimeError, match="describe failed"):
        comms[0].execute()
    with pytest.raises(RuntimeError, match="transfer preparation failed on another rank"):
        comms[1].execute()

    comms[0]._global_max_bytes.assert_not_called()
    comms[1]._global_max_bytes.assert_not_called()
    exchange.assert_not_called()
    assert not comms[0]._pending_sends and not comms[0]._pending_recvs
    assert not comms[1]._pending_sends and not comms[1]._pending_recvs


def test_hccl_remote_fatal_copy_failure_latches_peer(monkeypatch):
    acl, _, _ = _patch_npu_acl(monkeypatch, npu_format=ACL_FORMAT_FRACTAL_ND)
    device_groups = [_hccl_group(rank, 2) for rank in range(2)]
    cpu_groups = [_hccl_group(rank, 2) for rank in range(2)]
    comms = [AscendHcclEplbCommunicator(device_groups[rank], cpu_groups[rank]) for rank in range(2)]
    for rank, comm in enumerate(comms):
        comm._resolve_npu_stream = lambda rank=rank: (MagicMock(), rank)
        comm.add_send([torch.ones(1, dtype=torch.uint8)], 0, 0)
        comm.add_recv([torch.empty(1, dtype=torch.uint8)], 0, 0)
        comm._global_max_bytes = MagicMock(return_value=1)

    acl.rt.synchronize_stream.side_effect = lambda stream_ptr: int(stream_ptr == 0)
    reduce_calls = [0, 0]

    def reduce_status(value, *, op, group, async_op):
        assert op == torch.distributed.ReduceOp.MAX
        assert async_op
        rank = group.rank()
        reduce_calls[rank] += 1
        if rank == 1 and reduce_calls[rank] == 2:
            value.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_status)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", MagicMock())

    with pytest.raises(RuntimeError, match="synchronize_stream failed"):
        comms[0].execute()
    with pytest.raises(RuntimeError, match="failed fatally"):
        comms[1].execute()

    assert comms[1]._fatal_error is not None
    with pytest.raises(RuntimeError, match="failed fatally"):
        comms[1].execute()
    with pytest.raises(RuntimeError, match="failed fatally"):
        comms[1].set_transfer_context(np.arange(1), 0)


@pytest.mark.parametrize("fatal", [False, True])
def test_hccl_abort_unconfirmed_layer_confirms_once_and_clears_pending(monkeypatch, fatal):
    comm = AscendHcclEplbCommunicator(_hccl_group(size=2), _hccl_group(size=2))
    if fatal:
        comm._fatal_error = RuntimeError("fatal")
    statuses = []

    def reduce_status(value, *, op, group, async_op):
        assert op == torch.distributed.ReduceOp.MAX
        assert async_op
        statuses.append(int(value.item()))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_status)
    comm._pending_sends[1] = []
    comm._pending_recvs[1] = []
    comm.begin_sync_layer()
    with pytest.raises(RuntimeError, match="stage failed"):
        comm.abort_unconfirmed_layer(RuntimeError("stage failed"))
    assert not comm._pending_sends and not comm._pending_recvs
    assert statuses == [2 if fatal else 1]

    comm._pending_sends[1] = []
    comm._pending_recvs[1] = []
    with pytest.raises(RuntimeError, match="already failed"):
        comm.abort_unconfirmed_layer(RuntimeError("already failed"))
    assert not comm._pending_sends and not comm._pending_recvs
    assert statuses == [2 if fatal else 1]


@pytest.mark.parametrize(("operation", "bad_rank"), [("add_send", -1), ("add_recv", 1)])
def test_hccl_rejects_invalid_peers_and_clears_pending_transfers_after_failure(monkeypatch, operation, bad_rank):
    comm = AscendHcclEplbCommunicator(_hccl_group())
    enqueue = getattr(comm, operation)
    with pytest.raises(ValueError, match="rank"):
        enqueue([torch.ones(1)], bad_rank, 0)
    comm.set_transfer_context(np.arange(1), 0)
    enqueue([torch.ones(1)], 0, 0)
    with pytest.raises(RuntimeError, match="pending transfers"):
        comm.set_transfer_context(np.arange(1), 1)
    monkeypatch.setattr(comm, "_describe_transfers", MagicMock(side_effect=RuntimeError("describe failed")))
    with pytest.raises(RuntimeError, match="describe failed"):
        comm.execute()
    comm.set_transfer_context(np.arange(1), 1)


def test_hccl_all_to_all_failure_latches_fatal_and_notifies_peers(monkeypatch):
    device_groups = [_hccl_group(rank, 2) for rank in range(2)]
    cpu_groups = [_hccl_group(rank, 2) for rank in range(2)]
    comms = [AscendHcclEplbCommunicator(device_groups[rank], cpu_groups[rank]) for rank in range(2)]
    for comm in comms:
        comm.add_send([torch.ones(1, dtype=torch.uint8)], 0, 0)
        comm.add_recv([torch.empty(1, dtype=torch.uint8)], 0, 0)
        comm._global_max_bytes = MagicMock(return_value=1)
        comm._copy_chunks = MagicMock()

    def exchange(_output, _input, *, group, **_kwargs):
        if group.rank() == 0:
            raise RuntimeError("all_to_all failed")

    status_calls = [0, 0]

    def reduce_status(value, *, op, group, async_op):
        assert op == torch.distributed.ReduceOp.MAX
        assert async_op
        rank = group.rank()
        status_calls[rank] += 1
        if rank == 0 and status_calls[rank] == 3:
            assert value.item() == 2
        if rank == 1 and status_calls[rank] == 3:
            value.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_status)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)

    with pytest.raises(RuntimeError, match="all_to_all failed"):
        comms[0].execute()
    assert comms[0]._fatal_error is not None
    assert len(comms[0]._retained_buffers) == 2

    with pytest.raises(RuntimeError, match="failed fatally"):
        comms[1].execute()
    assert comms[1]._fatal_error is not None


@pytest.mark.parametrize("failure_stage", ["all_reduce", "work.wait"])
def test_hccl_global_max_bytes_failure_latches_fatal_error(monkeypatch, failure_stage):
    comm = AscendHcclEplbCommunicator(_hccl_group(size=2), _hccl_group(size=2))
    group_error = RuntimeError("CPU group failed")
    work = MagicMock()
    if failure_stage == "all_reduce":
        all_reduce = MagicMock(side_effect=group_error)
    else:
        work.wait.side_effect = group_error
        all_reduce = MagicMock(return_value=work)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    with pytest.raises(RuntimeError, match="CPU group failed"):
        comm._global_max_bytes(1, torch.device("cpu"))

    assert comm._fatal_error is group_error
    with pytest.raises(RuntimeError, match="failed fatally"):
        comm.execute()


def _patch_npu_acl(monkeypatch, *, npu_format=ACL_FORMAT_FRACTAL_NZ, memcpy_side_effect=None, sync_return=0):
    acl = MagicMock()
    if memcpy_side_effect is None:
        acl.rt.memcpy_async.return_value = 0
    else:
        acl.rt.memcpy_async.side_effect = memcpy_side_effect
    acl.rt.synchronize_stream.return_value = sync_return
    monkeypatch.setitem(sys.modules, "acl", acl)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: npu_format, raising=False)
    monkeypatch.setattr(torch.Tensor, "device", SimpleNamespace(type="npu"))
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda size, device=None, dtype=None: empty(size, device="cpu", dtype=dtype))
    monkeypatch.setattr(torch.distributed, "all_reduce", MagicMock())
    exchange = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    current_stream = MagicMock(return_value=MagicMock(npu_stream=123))
    monkeypatch.setattr(torch.npu, "current_stream", current_stream)
    return acl, exchange, current_stream


@pytest.mark.parametrize(("stacked", "max_batch_bytes"), [(False, 64), (True, 12)])
def test_hccl_copies_padded_nz_storage_with_physical_slot_offsets(monkeypatch, stacked, max_batch_bytes):
    slots = 3 if stacked else 1
    source = torch.arange(16 * slots, dtype=torch.uint8)
    destination = torch.empty_like(source)

    def weight_view(storage):
        logical = storage[: 6 * slots].view(slots, 2, 3)
        return logical if stacked else EplbExpertTensorList([logical[0]])

    weights, buffer = weight_view(source), weight_view(destination)
    src_slots, dst_slots = ([1, 0], [2, 0]) if stacked else ([0], [0])
    acl, exchange, current_stream = _patch_npu_acl(monkeypatch)
    comm = AscendHcclEplbCommunicator(
        _hccl_group(), _hccl_group(), [buffer], [[weights]], max_batch_bytes=max_batch_bytes
    )
    comm.add_send([weights[slot] for slot in src_slots], 0, 7)
    comm.add_recv([buffer[slot] for slot in dst_slots], 0, 7)
    allocate = MagicMock(wraps=torch.empty)
    monkeypatch.setattr(torch, "empty", allocate)
    comm.execute()

    current_stream.assert_called_once_with()
    if not stacked:
        assert exchange.call_count == 1
        recv_buf, send_buf = exchange.call_args.args
        assert recv_buf.numel() == send_buf.numel() == 16
        assert acl.rt.memcpy_async.call_args_list == [
            call(send_buf.data_ptr(), 16, source.data_ptr(), 16, 3, 123),
            call(destination.data_ptr(), 16, recv_buf.data_ptr(), 16, 3, 123),
        ]
        pool_bytes = 16
    else:
        assert exchange.call_count == 3
        (recv0, send0), (recv1, send1), (recv2, send2) = [transfer.args for transfer in exchange.call_args_list]
        assert [buf.numel() for buf in (send0, send1, send2)] == [10, 11, 11]
        assert [buf.numel() for buf in (recv0, recv1, recv2)] == [10, 11, 11]
        assert send0.data_ptr() == send1.data_ptr() == send2.data_ptr()
        assert recv0.data_ptr() == recv1.data_ptr() == recv2.data_ptr()
        src, dst = source.data_ptr(), destination.data_ptr()
        # The 10/11/11-byte rounds cross the slot boundary six bytes into the middle buffer.
        assert acl.rt.memcpy_async.call_args_list == [
            call(send0.data_ptr(), 10, src + 16, 10, 3, 123),
            call(dst + 32, 10, recv0.data_ptr(), 10, 3, 123),
            call(send1.data_ptr(), 6, src + 26, 6, 3, 123),
            call(send1.data_ptr() + 6, 5, src, 5, 3, 123),
            call(dst + 42, 6, recv1.data_ptr(), 6, 3, 123),
            call(dst, 5, recv1.data_ptr() + 6, 5, 3, 123),
            call(send2.data_ptr(), 11, src + 5, 11, 3, 123),
            call(dst + 5, 11, recv2.data_ptr(), 11, 3, 123),
        ]
        pool_bytes = 11

    assert allocate.call_args_list == [call(pool_bytes, dtype=torch.uint8, device=source.device)] * 2
    assert current_stream.return_value.synchronize.call_count == exchange.call_count + 1
    assert acl.rt.synchronize_stream.call_args_list == [call(123)] * (2 * exchange.call_count)


def test_hccl_drains_send_only_round_before_reusing_send_pool(monkeypatch):
    acl, exchange, current_stream = _patch_npu_acl(monkeypatch, npu_format=ACL_FORMAT_FRACTAL_ND)
    events = MagicMock()
    events.attach_mock(current_stream.return_value.synchronize, "drain")
    events.attach_mock(acl.rt.memcpy_async, "copy")
    events.attach_mock(acl.rt.synchronize_stream, "sync")
    events.attach_mock(exchange, "exchange")
    comm = AscendHcclEplbCommunicator(_hccl_group(size=2), _hccl_group(size=2), max_batch_bytes=4)
    comm.add_send([torch.arange(8, dtype=torch.uint8)], 1, 0)
    comm.add_recv([torch.empty(1, dtype=torch.uint8)], 1, 1)
    comm.execute()

    first, second = exchange.call_args_list
    assert first.kwargs["output_split_sizes"] == [1, 0]
    assert second.kwargs["output_split_sizes"] == [0, 1]
    assert first.args[1].data_ptr() == second.args[1].data_ptr()
    assert [first.args[1].numel(), second.args[1].numel()] == [5, 4]
    assert [event[0] for event in events.mock_calls] == ["drain", "copy", "sync", "exchange"] * 2 + [
        "drain",
        "copy",
        "sync",
    ]


@pytest.mark.parametrize(
    ("copy_result", "message"),
    [
        (RuntimeError("copy failed"), "copy failed"),
        (1, "memcpy_async failed with status 1"),
        (0, "synchronize_stream failed with status 2"),
    ],
)
def test_hccl_reports_first_error_when_stream_sync_fails(monkeypatch, copy_result, message):
    acl, _, _ = _patch_npu_acl(
        monkeypatch,
        npu_format=ACL_FORMAT_FRACTAL_ND,
        memcpy_side_effect=[copy_result],
        sync_return=2,
    )
    comm = AscendHcclEplbCommunicator(_hccl_group(), _hccl_group())
    with pytest.raises(RuntimeError, match=message):
        comm.add_send([torch.ones(1, dtype=torch.uint8)], 0, 0)
        comm.execute()

    acl.rt.synchronize_stream.assert_called_once_with(123)
    assert comm._fatal_error is not None
    assert len(comm._retained_buffers) == 2
    with pytest.raises(RuntimeError, match="failed fatally"):
        comm.set_transfer_context(np.arange(1), 0)
    with pytest.raises(RuntimeError, match="failed fatally"):
        comm.execute()


def test_hccl_copies_npu_nd_contiguous_and_strided_tensors(monkeypatch):
    def memcpy(dst, _capacity, src, length, _kind, _stream):
        ctypes.memmove(dst, src, length)
        return 0

    _, exchange, _ = _patch_npu_acl(monkeypatch, npu_format=ACL_FORMAT_FRACTAL_ND, memcpy_side_effect=memcpy)
    exchange.side_effect = lambda output, input, **kwargs: output.copy_(input)
    contig_src = torch.tensor([17, 31], dtype=torch.int32)
    contig_dst = torch.zeros_like(contig_src)
    strided_src = torch.arange(6, dtype=torch.int32).view(2, 3).t()
    strided_dst = torch.full((3, 4), -1, dtype=torch.int32)[:, ::2]
    comm = AscendHcclEplbCommunicator(_hccl_group(), _hccl_group())
    comm.add_send([contig_src, strided_src], 0, 0)
    comm.add_recv([contig_dst, strided_dst], 0, 0)
    comm.execute()

    assert torch.equal(contig_dst, contig_src)
    assert torch.equal(strided_dst, strided_src)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("bad_batch", "max_batch_bytes"),
        ("stacked_nonzero_offset", "offset zero"),
        ("stacked_indivisible_storage", "divide evenly"),
        ("standalone_nonzero_offset", "offset zero"),
        ("misaligned_slot", "not aligned"),
        ("slot_out_of_range", "out of range"),
        ("mixed_device", "same device"),
    ],
)
def test_hccl_rejects_invalid_batch_or_internal_layout(monkeypatch, case, match):
    if case == "bad_batch":
        with pytest.raises(ValueError, match=match):
            AscendHcclEplbCommunicator(_hccl_group(), max_batch_bytes=0)
        return

    _patch_npu_acl(monkeypatch)
    if case == "mixed_device":
        cpu, npu = torch.device("cpu"), SimpleNamespace(type="npu")
        recv = torch.ones(1)
        monkeypatch.setattr(torch.Tensor, "device", property(lambda tensor: npu if tensor is recv else cpu))
        comm = AscendHcclEplbCommunicator(_hccl_group())
        comm.add_send([torch.ones(1)], 0, 0)
        comm.add_recv([recv], 0, 0)
        with pytest.raises(ValueError, match=match):
            comm.execute()
        return

    # Two logical six-byte slots share padded storage, leaving room for an invalid third slice.
    storage = torch.arange(33 if case == "stacked_indivisible_storage" else 32, dtype=torch.uint8)
    start = 1 if case == "stacked_nonzero_offset" else 0
    weights = storage[start : start + 12].view(2, 2, 3)
    buffer = torch.empty(32, dtype=torch.uint8)[:12].view(2, 2, 3)
    if case.startswith("stacked_"):
        with pytest.raises(ValueError, match=match):
            AscendHcclEplbCommunicator(_hccl_group(), _hccl_group(), [buffer], [[weights]])
        return

    if case == "standalone_nonzero_offset":
        comm = AscendHcclEplbCommunicator(_hccl_group())
    else:
        comm = AscendHcclEplbCommunicator(_hccl_group(), _hccl_group(), [buffer], [[weights]])
    offset = 12 if case == "slot_out_of_range" else 1
    comm.add_send([storage[offset : offset + 6].view(2, 3)], 0, 0)
    with pytest.raises(ValueError, match=match):
        comm.execute()
