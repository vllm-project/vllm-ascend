# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import MagicMock, call

import pytest
import torch
import torch_npu
from vllm.distributed.eplb.eplb_communicator import (
    EplbCommunicator,
    TorchDistGlooStagedEplbCommunicator,
)

from vllm_ascend.distributed.eplb import eplb_communicator
from vllm_ascend.distributed.eplb.eplb_communicator import AscendGlooEplbCommunicator
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendRoutedExperts,
    AscendUnquantizedFusedMoEMethod,
    EplbExpertTensorList,
)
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
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_communicator.batch_isend_irecv",
        lambda _ops: [],
    )
    current_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: current_stream)

    communicator.execute()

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

    current_stream.synchronize.assert_called_once_with()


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


@pytest.mark.parametrize(
    "fmt, width, dtype, via_adapter, preserve_matrix",
    [
        (ACL_FORMAT_FRACTAL_NZ, 16, torch.bfloat16, False, True),
        (ACL_FORMAT_FRACTAL_NZ, 16, torch.float16, False, True),
        (ACL_FORMAT_FRACTAL_NZ, 16, torch.bfloat16, True, True),
        (ACL_FORMAT_FRACTAL_NZ, 64, torch.int8, True, False),
        (ACL_FORMAT_FRACTAL_ND, 16, torch.bfloat16, False, False),
        (ACL_FORMAT_FRACTAL_NZ, 15, torch.bfloat16, False, False),
        (ACL_FORMAT_FRACTAL_NZ, 15, torch.float16, False, False),
    ],
)
def test_stacked_expert_receive_layout(monkeypatch, fmt, width, dtype, via_adapter, preserve_matrix):
    """Equal element counts do not imply equal NZ matrix layouts."""
    monkeypatch.setattr(torch.Tensor, "device", MagicMock(type="npu"))
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: fmt, raising=False)
    monkeypatch.setattr(eplb_communicator, "empty_like_preserving_npu_format", torch.empty_like)

    layers = []
    for k, n in [(width, 32), (32, width), (width, 32)]:
        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.local_num_experts = 9
        layer.w13_weight = torch.empty(9, k, n, dtype=dtype)
        if via_adapter:
            scheme = MagicMock(spec=AscendMoEScheme)
            scheme.get_eplb_weight_views.return_value = [layer.w13_weight]
            layer.quant_method = AscendFusedMoEMethod(scheme, MagicMock())
        else:
            layer.quant_method = AscendUnquantizedFusedMoEMethod.__new__(AscendUnquantizedFusedMoEMethod)
        views = list(layer.get_expert_weights())
        assert views[0].data_ptr() == layer.w13_weight.data_ptr()
        layers.append(views)

    first = [torch.empty_like(layers[0][0])]
    buffers, groups = eplb_communicator._group_receive_buffers(first, layers)
    assert buffers[0] is buffers[2]
    if preserve_matrix:
        assert len(groups) == 2
        assert buffers[0][0][8].shape == (width, 32)
        assert buffers[1][0][8].shape == (32, width)
    else:
        assert len(groups) == 1
        assert buffers[0][0][8].shape == (width * 32,)


def test_a_layer_of_another_expert_layout_gets_its_own_receive_buffers():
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

    communicator = AscendGlooEplbCommunicator(
        cpu_group=MagicMock(),
        expert_buffer=shared,
        all_expert_weights=[same_layout_layer, packed_layer],
    )

    assert communicator.expert_buffer_for_layer(0) is shared
    packed = communicator.expert_buffer_for_layer(1)
    assert packed is not shared
    assert [tuple(tensor.shape) for tensor in packed[0]] == [(2, 2), (2, 2)]
    assert packed[0].nz_cast_spec is packed_spec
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
