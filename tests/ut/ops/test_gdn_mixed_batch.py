# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _get_fla_gdn_prefill_op,
    _pack_conv_weights,
    initialize_packed_conv_weight,
)
from vllm_ascend.attention.gdn_attn_builder import (
    GDNCausalConv1dMetadata,
    GDNDecodeMetadata,
    GDNPrefillMetadata,
    GDNSpecCausalConv1dMetadata,
    GDNSpecDecodeMetadata,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.triton.mamba import causal_conv1d


def test_varlen_conv_disables_cuda_pdl_on_both_vllm_lanes(monkeypatch):
    launch = Mock()
    monkeypatch.setattr(causal_conv1d, "_causal_conv1d_update_kernel", {(1, 1): launch})

    causal_conv1d.causal_conv1d_update_varlen(
        torch.empty((1, 4)),
        torch.empty((1, 1, 4)),
        torch.empty((2, 4)),
        conv_state_indices=torch.tensor([0]),
        num_accepted_tokens=torch.tensor([1]),
        query_start_loc=torch.tensor([0, 1]),
        max_query_len=1,
    )

    options = launch.call_args.kwargs
    assert options["PDL_SUPPORTED"] is False


def _mock_conv_kernel(monkeypatch, batch, dim):
    launch = Mock()
    grid = (batch, (dim + 255) // 256)
    monkeypatch.setattr(causal_conv1d, "_causal_conv1d_update_kernel", {grid: launch})
    return launch


def test_varlen_conv_mamba2_dim_first_non_spec(monkeypatch):
    dim, width, blocks = 8, 4, 3
    launch = _mock_conv_kernel(monkeypatch, batch=2, dim=dim)
    x = torch.empty((5, dim))
    conv_state = torch.empty((blocks, dim, 5))
    weight = torch.empty((dim, width))

    out = causal_conv1d.causal_conv1d_update_npu(
        x,
        conv_state,
        weight,
        activation="silu",
        conv_state_indices=torch.tensor([1, 0], dtype=torch.int32),
        num_accepted_tokens=None,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        max_query_len=3,
    )

    assert out.shape == x.shape
    args = launch.call_args.args
    kwargs = launch.call_args.kwargs
    assert args[5] is None
    assert args[8:13] == (2, dim, 3, width - 1, blocks)
    assert args[14:21] == (
        x.stride(1),
        x.stride(0),
        weight.stride(0),
        weight.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
    )
    assert kwargs["IS_VARLEN"] is True
    assert kwargs["IS_SPEC_DECODING"] is False
    assert kwargs["KERNEL_WIDTH"] == width
    assert kwargs["NP2_STATELEN"] == 4
    assert kwargs["PDL_SUPPORTED"] is False


def test_varlen_conv_mamba2_dim_first_spec(monkeypatch):
    dim, width, blocks, max_query_len = 8, 4, 3, 3
    launch = _mock_conv_kernel(monkeypatch, batch=2, dim=dim)
    x = torch.empty((5, dim))
    conv_state = torch.empty((blocks, dim, 5))
    weight = torch.empty((dim, width))
    accepted = torch.tensor([2, 1], dtype=torch.int32)

    causal_conv1d.causal_conv1d_update_npu(
        x,
        conv_state,
        weight,
        activation="silu",
        conv_state_indices=torch.tensor([1, 0], dtype=torch.int32),
        num_accepted_tokens=accepted,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        max_query_len=max_query_len,
    )

    args = launch.call_args.args
    kwargs = launch.call_args.kwargs
    assert args[5] is accepted
    assert args[11] == (width - 1) + (max_query_len - 1)
    assert kwargs["IS_VARLEN"] is True
    assert kwargs["IS_SPEC_DECODING"] is True


def test_varlen_conv_gdn_dim_last_layout(monkeypatch):
    dim, width, blocks, max_query_len = 8, 4, 3, 3
    launch = _mock_conv_kernel(monkeypatch, batch=2, dim=dim)
    x = torch.empty((5, dim))
    conv_state = torch.empty((blocks, 5, dim))
    weight = torch.empty((width, dim))
    accepted = torch.tensor([1, 2], dtype=torch.int32)

    causal_conv1d.causal_conv1d_update_npu(
        x,
        conv_state,
        weight,
        activation="silu",
        conv_state_indices=torch.tensor([1, 0], dtype=torch.int32),
        num_accepted_tokens=accepted,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        max_query_len=max_query_len,
    )

    args = launch.call_args.args
    kwargs = launch.call_args.kwargs
    assert args[11] == (width - 1) + (max_query_len - 1)
    assert args[16:21] == (
        weight.stride(1),
        weight.stride(0),
        conv_state.stride(0),
        conv_state.stride(2),
        conv_state.stride(1),
    )
    assert kwargs["IS_VARLEN"] is True
    assert kwargs["IS_SPEC_DECODING"] is True


def test_non_varlen_conv_mamba2_dim_first(monkeypatch):
    dim, width, blocks = 8, 4, 3
    launch = _mock_conv_kernel(monkeypatch, batch=2, dim=dim)
    x = torch.empty((2, dim))
    conv_state = torch.empty((blocks, dim, 5))
    weight = torch.empty((dim, width))

    out = causal_conv1d.causal_conv1d_update_npu(
        x,
        conv_state,
        weight,
        activation="silu",
        conv_state_indices=torch.tensor([1, 0], dtype=torch.int32),
    )

    assert out.shape == x.shape
    args = launch.call_args.args
    kwargs = launch.call_args.kwargs
    assert args[11] == width - 1
    assert args[18:21] == (
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
    )
    assert kwargs["IS_VARLEN"] is False
    assert kwargs["IS_SPEC_DECODING"] is False


@pytest.mark.parametrize("batch_kind", ["prefill", "mixed", "spec", "spec_recover"])
@pytest.mark.parametrize("backend", ["a5", "a2", "a3", "missing_fla", "other_device", "fp16"])
def test_chunk32_raw_beta_routing(batch_kind, backend):
    """A5 FLA uses raw beta; other paths keep processed beta, including mixed/spec tokens."""
    layer = _make_layer(num_blocks=6)
    layer.dt_bias.fill_(1.75)
    layer.A_log.fill_(0.5)
    metadata = _make_mixed_metadata()
    use_recovery = batch_kind == "spec_recover"
    if use_recovery:
        layer.use_gdn_recoverssm = True
        layer.num_spec = 1
        layer.kv_cache = (*layer.kv_cache, torch.empty(1))
    total = 5 if batch_kind in ("spec", "spec_recover") else 3
    if batch_kind == "mixed":
        slots = torch.tensor([2, 1], dtype=torch.int32)
        metadata.non_spec_state_indices_tensor = slots
        metadata.non_spec_prefill_metadata.causal_conv1d.cache_indices = slots
        metadata.non_spec_decode_metadata.causal_conv1d.cache_indices = slots
    if batch_kind == "mixed" and backend == "fp16":
        total = 4097
        metadata.prefill_query_start_loc[-1] = total - 1
        metadata.non_spec_query_start_loc[-1] = total
        metadata.non_spec_prefill_metadata.causal_conv1d.query_start_loc[-1] = total
        metadata.non_spec_decode_metadata.causal_conv1d.query_start_loc[-1] = total
    prefill_tokens = torch.arange(1 if batch_kind == "mixed" else 0, total)
    decode_tokens = torch.tensor([0]) if batch_kind == "mixed" else None
    if batch_kind != "mixed":
        metadata.num_decodes = metadata.num_decode_tokens = 0
        if batch_kind in ("spec", "spec_recover"):
            decode_tokens = torch.tensor([0, 2])
            prefill_tokens = torch.tensor([1, 3, 4])
            metadata.spec_sequence_masks = torch.tensor([True, False])
            metadata.spec_token_indx = decode_tokens
            metadata.non_spec_token_indx = prefill_tokens
            # Slot 0 is null and slot 1 belongs to the interleaved prefill.
            slots = torch.tensor([[2]] if use_recovery else [[2, 3, 4, 5]], dtype=torch.int32)
            metadata.spec_state_indices_tensor = slots
            metadata.num_spec_decodes = 1
            metadata.num_spec_decode_tokens = 2
            metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
                spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                    query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
                    cache_indices=slots[:, 0],
                    num_accepted_tokens=torch.tensor([1 if use_recovery else 2], dtype=torch.int32),
                ),
                actual_seq_lengths=torch.tensor([0, 2], dtype=torch.int32),
                use_native_2d_state_indices=not use_recovery,
            )
        metadata.prefill_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
        conv_meta = metadata.non_spec_prefill_metadata.causal_conv1d
        conv_meta.query_start_loc = metadata.prefill_query_start_loc
        conv_meta.cache_indices = torch.tensor([1], dtype=torch.int32)
        conv_meta.initial_state_mode = torch.tensor([1], dtype=torch.int32)
    metadata.num_actual_tokens = total
    metadata.num_prefill_tokens = len(prefill_tokens)
    dtype = torch.float16 if backend == "fp16" else torch.bfloat16
    # Include a padding row and distinct logits to expose wrong slices,
    # double sigmoid and the review's proposed (incorrect) b + dt_bias.
    packed = torch.arange((total + 1) * 6, dtype=dtype).reshape(total + 1, 6)
    b = torch.linspace(-2, 2, total + 1, dtype=dtype).unsqueeze(1)
    a = torch.linspace(0.25, 1.5, total + 1, dtype=dtype).unsqueeze(1)
    output = torch.full((total + 1, 1, 2), -99, dtype=dtype)
    expected_g = -layer.A_log.exp() * torch.nn.functional.softplus(a[:total].float() + layer.dt_bias)
    expected_beta = b[:total].float().sigmoid().to(dtype)

    def gating(
        A_log,
        gate_a,
        gate_b,
        dt_bias,
        output_raw_beta=False,
    ):
        assert dt_bias is layer.dt_bias
        gate_g = -A_log.exp() * torch.nn.functional.softplus(gate_a.float() + dt_bias)
        gate_beta = gate_b if output_raw_beta else gate_b.float().sigmoid().to(gate_b.dtype)
        return gate_g.unsqueeze(0), gate_beta.unsqueeze(0)

    def prefill(**kwargs):
        return kwargs["v"].clone(), kwargs["initial_state"].clone()

    context = ForwardContext(
        no_compile_layers={layer.prefix: layer},
        attn_metadata={layer.prefix: metadata},
        slot_mapping={},
    )
    device_type = {
        "a2": AscendDeviceType.A2,
        "a3": AscendDeviceType.A3,
        "other_device": AscendDeviceType._310P,
    }.get(backend, AscendDeviceType.A5)
    check_gathers = use_recovery and backend == "a5"
    with ExitStack() as stack:
        if check_gathers:
            # The core slices off padding, so compare storage addresses, not object identity.
            gathers = []
            index_select = torch.Tensor.index_select

            def count_projection_gather(tensor, dim, index):
                if dim == 0 and tensor.data_ptr() in (a.data_ptr(), b.data_ptr()) and index is prefill_tokens:
                    gathers.append(tensor.data_ptr())
                return index_select(tensor, dim, index)

            stack.enter_context(patch.object(torch.Tensor, "index_select", count_projection_gather))
        _get_fla_gdn_prefill_op.cache_clear()
        stack.callback(_get_fla_gdn_prefill_op.cache_clear)
        fla_module = ModuleType("fla_npu.ops.ascendc")
        if backend != "missing_fla":
            fla_module.__dict__["chunk_gated_delta_rule_fwd"] = Mock()
        stack.enter_context(patch.dict(sys.modules, {fla_module.__name__: fla_module}))
        stack.enter_context(patch("importlib.metadata.version", side_effect=AssertionError("FLA version queried")))
        stack.enter_context(override_forward_context(context))
        mocks = {}
        replacements = {
            "get_pcp_group": {"return_value": SimpleNamespace(world_size=1)},
            "get_current_hardware_profile": {"return_value": get_hardware_profile(device_type)},
            "DeviceOperator.fused_gdn_gating": {"side_effect": gating},
            "DeviceOperator.fla_gdn_prefill": {"side_effect": prefill},
            "chunk_gated_delta_rule": {"side_effect": prefill},
            "gdn_recoverssm_verify": {"side_effect": lambda *args, **kwargs: args[6].clone()},
            "recurrent_gated_delta_rule": {"side_effect": lambda q, k, v, state, **kw: v.clone()},
            "fused_recurrent_gated_delta_rule": {"side_effect": prefill},
            "causal_conv1d_fn": {"side_effect": lambda x, *args, **kw: x.clone()},
            "causal_conv1d_update": {"side_effect": lambda x, *args, **kw: x.clone()},
            "l2norm_fwd": {"side_effect": lambda x: x},
            "gather_ssm_states": {"side_effect": lambda state, indices, *args: state[indices].clone()},
            "scatter_ssm_states_": {},
            "clear_ssm_states": {},
            "wait_for_kv_layer_from_connector": {},
            "maybe_save_kv_layer_to_connector": {},
        }
        for name, kwargs in replacements.items():
            mocks[name] = stack.enter_context(patch(f"vllm_ascend.attention.gdn.{name}", **kwargs))
        AscendGatedDeltaNetAttention._forward_core(layer, packed, b, a, output)

    use_fla = backend in ("a5", "a2", "a3")
    selected = "DeviceOperator.fla_gdn_prefill" if use_fla else "chunk_gated_delta_rule"
    unused = "chunk_gated_delta_rule" if use_fla else "DeviceOperator.fla_gdn_prefill"
    mocks[selected].assert_called_once()
    mocks[unused].assert_not_called()
    if batch_kind == "mixed":
        gating_calls = mocks["DeviceOperator.fused_gdn_gating"].call_args_list
        assert [call.args[1].size(0) for call in gating_calls] == (
            [total, len(prefill_tokens)] if backend == "a5" else [total]
        )
    if check_gathers:
        assert sorted(gathers) == sorted([a.data_ptr(), b.data_ptr()])
    if use_recovery:
        gating_calls = mocks["DeviceOperator.fused_gdn_gating"].call_args_list
        assert [call.kwargs.get("output_raw_beta", False) for call in gating_calls] == [backend == "a5"]
        for gate_call in gating_calls:
            torch.testing.assert_close(gate_call.args[1], a[prefill_tokens])
            torch.testing.assert_close(gate_call.args[2], b[prefill_tokens])
    call = mocks[selected].call_args.kwargs
    if backend == "a5":
        torch.testing.assert_close(call["beta"], b[prefill_tokens].unsqueeze(0))
        torch.testing.assert_close(call["g"], expected_g[prefill_tokens].unsqueeze(0))
    else:
        torch.testing.assert_close(call["beta"], expected_beta[prefill_tokens].unsqueeze(0))
        torch.testing.assert_close(call["g"], expected_g[prefill_tokens].unsqueeze(0))
    if use_recovery:
        mocks["recurrent_gated_delta_rule"].assert_not_called()
        mocks["gdn_recoverssm_verify"].assert_called_once()
        verify = mocks["gdn_recoverssm_verify"].call_args.args
        torch.testing.assert_close(verify[1], a[decode_tokens])
        torch.testing.assert_close(verify[2], b[decode_tokens])
    elif decode_tokens is None:
        mocks["recurrent_gated_delta_rule"].assert_not_called()
    elif dtype == torch.float16:
        mocks["recurrent_gated_delta_rule"].assert_not_called()
        mocks["fused_recurrent_gated_delta_rule"].assert_called_once()
        decode = mocks["fused_recurrent_gated_delta_rule"].call_args.kwargs
        assert decode["initial_state"] is layer.kv_cache[1]
        torch.testing.assert_close(decode["beta"][0], expected_beta[decode_tokens])
        torch.testing.assert_close(decode["g"][0], expected_g[decode_tokens])
        if batch_kind == "mixed":
            assert "num_accepted_tokens" not in decode
            assert decode["ssm_state_indices"] is metadata.non_spec_state_indices_tensor
            torch.testing.assert_close(decode["cu_seqlens"], torch.tensor([0, 1], dtype=torch.int32))
            for name, part in zip(("q", "k", "v"), packed[:1].chunk(3, dim=-1)):
                torch.testing.assert_close(decode[name], part.reshape(1, 1, 1, 2))
        else:
            conv = metadata.spec_decode_metadata.spec_causal_conv1d
            assert decode["cu_seqlens"] is conv.query_start_loc
            assert decode["num_accepted_tokens"] is conv.num_accepted_tokens
            assert decode["ssm_state_indices"] is metadata.spec_state_indices_tensor
            assert decode["ssm_state_indices"].tolist() == [[2, 3, 4, 5]]
            assert decode["num_accepted_tokens"].tolist() == [2]
            assert decode["cu_seqlens"].tolist() == [0, 2]
            assert decode["ssm_state_indices"][0, decode["num_accepted_tokens"][0] - 1] == 3
    else:
        mocks["recurrent_gated_delta_rule"].assert_called_once()
        decode = mocks["recurrent_gated_delta_rule"].call_args.kwargs
        if batch_kind == "mixed":
            assert decode["actual_seq_lengths"].tolist() == [0, 1]
            assert decode["ssm_state_indices"].tolist() == [2]
        torch.testing.assert_close(decode["beta"], expected_beta[decode_tokens])
        torch.testing.assert_close(decode["g"], expected_g[decode_tokens])
    torch.testing.assert_close(output[:total], packed[:total, 4:].reshape(total, 1, 2))
    torch.testing.assert_close(output[total], torch.full((1, 2), -99, dtype=dtype))


def _make_mixed_metadata() -> GDNAttentionMetadata:
    """One decode token followed by a two-token prefill."""
    metadata = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=1,
        num_decode_tokens=1,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=3,
        non_spec_query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([0, 1], dtype=torch.int32),
        spec_sequence_masks=None,
    )

    # Metadata consumed by the mixed non-spec execution path.
    metadata.prefill_query_start_loc = torch.tensor(
        [0, 2],
        dtype=torch.int32,
    )
    metadata.prefill_state_indices = torch.tensor(
        [1],
        dtype=torch.int64,
    )
    metadata.prefill_has_initial_state = torch.tensor([True])

    metadata.non_spec_prefill_metadata = GDNPrefillMetadata(
        causal_conv1d=GDNCausalConv1dMetadata(
            # The convolution processes the complete mixed sequence:
            # one decode token followed by two prefill tokens.
            query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
            cache_indices=torch.tensor([0, 1], dtype=torch.int32),
            initial_state_mode=torch.tensor([1, 1], dtype=torch.int32),
        ),
        chunk=Mock(name="chunk_metadata"),
    )
    metadata.non_spec_decode_metadata = GDNDecodeMetadata(
        causal_conv1d=GDNCausalConv1dMetadata(
            query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            initial_state_mode=None,
        ),
        actual_seq_lengths=torch.tensor([0, 1], dtype=torch.int32),
    )
    return metadata


def _make_layer(*, num_blocks: int = 2) -> SimpleNamespace:
    # Packed QKV layout: Q=2, K=2, V=2. Each tensor is reshaped to
    # [1, num_tokens, 1, 2].
    def rearrange_mixed_qkv(
        mixed_qkv: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if mixed_qkv is None:
            return None, None, None

        query, key, value = mixed_qkv.split([2, 2, 2], dim=-1)
        num_tokens = mixed_qkv.shape[0]
        return (
            query.reshape(1, num_tokens, 1, 2),
            key.reshape(1, num_tokens, 1, 2),
            value.reshape(1, num_tokens, 1, 2),
        )

    layer = SimpleNamespace(
        prefix="layers.0.linear_attn",
        activation=None,
        head_k_dim=2,
        head_v_dim=2,
        num_k_heads=1,
        num_v_heads=1,
        tp_size=1,
        key_dim=2,
        value_dim=2,
        num_spec=3,
        conv1d=nn.Conv1d(
            in_channels=1,
            out_channels=6,
            kernel_size=2,
            bias=False,
        ),
        A_log=torch.zeros(1),
        dt_bias=torch.zeros(1),
        kv_cache=(
            torch.zeros(num_blocks, 1, 2),
            torch.zeros(num_blocks, 1, 2, 2),
        ),
    )
    layer.model_config = SimpleNamespace(dtype=layer.conv1d.weight.dtype)
    initialize_packed_conv_weight(layer)
    _pack_conv_weights(layer.conv1d)
    layer.rearrange_mixed_qkv = Mock(
        name="rearrange_mixed_qkv",
        side_effect=rearrange_mixed_qkv,
    )
    return layer


@pytest.mark.parametrize("initial_state", [True, False])
def test_mixed_non_spec_splits_conv_per_slice(initial_state) -> None:
    layer = _make_layer()
    metadata = _make_mixed_metadata()
    if not initial_state:
        metadata.non_spec_prefill_metadata.causal_conv1d.initial_state_mode = None

    # Token rows contain visibly different Q/K/V values so the assertions
    # can detect an incorrect decode/prefill boundary.
    mixed_qkv = torch.tensor(
        [
            [1.0, 2.0, 11.0, 12.0, 21.0, 22.0],  # decode
            [3.0, 4.0, 13.0, 14.0, 23.0, 24.0],  # prefill
            [5.0, 6.0, 15.0, 16.0, 25.0, 26.0],  # prefill
        ]
    )
    a = torch.zeros(3, 1)
    b = torch.zeros(3, 1)
    core_attn_out = torch.empty(3, 1, 2)

    forward_context = ForwardContext(
        no_compile_layers={layer.prefix: layer},
        attn_metadata={layer.prefix: metadata},
        slot_mapping={},
    )

    recurrent_calls: list[dict[str, torch.Tensor]] = []

    def causal_conv1d(
        input_tensor: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del args, kwargs
        return input_tensor.clone()

    def recurrent_gated_delta_rule(query, key, value, state, **kwargs) -> torch.Tensor:
        recurrent_calls.append({"query": query, "key": key, "value": value, "state": state, **kwargs})
        # Returning V makes the merged output easy to validate.
        return value.clone()

    def chunk_gated_delta_rule(**kwargs):
        return kwargs["v"].clone(), kwargs["initial_state"].clone()

    # Shape [1, num_tokens, num_heads].
    gating = (
        torch.zeros(1, 3, 1),
        torch.ones(1, 3, 1),
    )

    with (
        override_forward_context(forward_context),
        patch(
            "vllm_ascend.attention.gdn.get_pcp_group",
            return_value=SimpleNamespace(world_size=1),
        ),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: False),
        ),
        patch(
            "vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating",
            return_value=gating,
        ),
        patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=lambda x: x),
        patch.object(AscendGatedDeltaNetAttention, "_probe_fused_chunk", return_value=True),
        patch.object(AscendGatedDeltaNetAttention, "_chunk_gated_delta_rule_fused") as fused_chunk_mock,
        patch("vllm_ascend.attention.gdn.clear_ssm_states"),
        patch(
            "vllm_ascend.attention.gdn.gather_ssm_states",
            side_effect=lambda state, indices, has_initial_state, **kwargs: state.index_select(
                0, indices.to(torch.long)
            ),
        ),
        patch(
            "vllm_ascend.attention.gdn.chunk_gated_delta_rule",
            side_effect=chunk_gated_delta_rule,
        ) as chunk_mock,
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
        patch(
            "vllm_ascend.attention.gdn.causal_conv1d_fn",
            side_effect=lambda x, *a, **k: causal_conv1d(x, *a, **k),
        ) as prefill_conv,
        patch(
            "vllm_ascend.attention.gdn.causal_conv1d_update",
            side_effect=lambda x, *a, **k: causal_conv1d(x, *a, **k),
        ) as decode_conv,
        patch("vllm_ascend.attention.gdn.recurrent_gated_delta_rule", side_effect=recurrent_gated_delta_rule),
    ):
        AscendGatedDeltaNetAttention._forward_core(
            layer,
            mixed_qkv,
            b,
            a,
            core_attn_out,
        )

    # The recurrent decode kernel must receive the first token from the
    # already-rearranged full tensors.
    assert len(recurrent_calls) == 1
    decode_call = recurrent_calls[0]
    torch.testing.assert_close(
        decode_call["query"],
        torch.tensor([[[1.0, 2.0]]]),
    )
    torch.testing.assert_close(
        decode_call["key"],
        torch.tensor([[[11.0, 12.0]]]),
    )
    torch.testing.assert_close(
        decode_call["value"],
        torch.tensor([[[21.0, 22.0]]]),
    )

    # Each convolution sees only its own token slice and state rows.
    decode_conv.assert_called_once()
    prefill_conv.assert_called_once()
    torch.testing.assert_close(decode_conv.call_args.args[0], mixed_qkv[:1])
    torch.testing.assert_close(prefill_conv.call_args.args[0], mixed_qkv[1:])
    torch.testing.assert_close(decode_conv.call_args.kwargs["conv_state_indices"], torch.tensor([0], dtype=torch.int32))
    torch.testing.assert_close(prefill_conv.call_args.kwargs["cache_indices"], torch.tensor([1], dtype=torch.int32))
    torch.testing.assert_close(
        prefill_conv.call_args.kwargs["query_start_loc"], torch.tensor([0, 2], dtype=torch.int32)
    )
    if initial_state:
        torch.testing.assert_close(
            prefill_conv.call_args.kwargs["has_initial_state"], torch.tensor([1], dtype=torch.int32)
        )
    else:
        assert prefill_conv.call_args.kwargs["has_initial_state"] is None
    torch.testing.assert_close(decode_conv.call_args.kwargs["query_start_loc"], torch.tensor([0, 1], dtype=torch.int32))
    prefill_call = chunk_mock.call_args.kwargs
    fused_chunk_mock.assert_not_called()
    torch.testing.assert_close(
        prefill_call["q"],
        torch.tensor([[[[3.0, 4.0]], [[5.0, 6.0]]]]),
    )
    torch.testing.assert_close(
        prefill_call["k"],
        torch.tensor([[[[13.0, 14.0]], [[15.0, 16.0]]]]),
    )
    torch.testing.assert_close(
        prefill_call["v"],
        torch.tensor([[[[23.0, 24.0]], [[25.0, 26.0]]]]),
    )

    # Decode and prefill outputs are stitched back in original token order.
    torch.testing.assert_close(
        core_attn_out,
        torch.tensor(
            [
                [[21.0, 22.0]],
                [[23.0, 24.0]],
                [[25.0, 26.0]],
            ]
        ),
    )


@pytest.mark.parametrize(
    "speculative,adaptive,recover,dtype,norm_path",
    [
        (False, False, False, torch.float16, None),
        (False, False, False, torch.bfloat16, None),
        (True, False, False, torch.float32, None),
        (True, False, True, torch.float32, None),
        (True, True, False, torch.float32, None),
        (True, True, True, torch.float32, None),
        (True, False, False, torch.float32, "separate"),
        (True, False, True, torch.float32, "separate"),
        (True, False, True, torch.float32, "fused"),
    ],
)
def test_decode_forward_does_not_reconcat_qkv(monkeypatch, speculative, adaptive, recover, dtype, norm_path):
    layer = _make_layer(num_blocks=9)
    layer.use_gdn_recoverssm = recover
    if recover:
        layer.kv_cache += (torch.empty(2, 1, 4, 5),)
    packed = torch.arange(24, dtype=dtype).reshape(4, 6)
    metadata = _make_mixed_metadata()
    metadata.num_prefills = 0
    metadata.num_prefill_tokens = 0
    metadata.num_actual_tokens = 4
    metadata.num_decodes = 0 if speculative else 4
    metadata.num_decode_tokens = 0 if speculative else 4
    metadata.num_spec_decodes = 2 if speculative else 0
    metadata.num_spec_decode_tokens = 4 if speculative else 0
    metadata.spec_sequence_masks = torch.tensor([True, True]) if speculative and not recover else None
    metadata.spec_state_indices_tensor = torch.tensor([0, 1], dtype=torch.int32)
    if recover:
        metadata.spec_state_indices_tensor = metadata.spec_state_indices_tensor[:, None]
    metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
        spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
            cache_indices=torch.tensor([0, 1], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
        ),
        actual_seq_lengths=torch.tensor([0, 2, 2], dtype=torch.int32),
        use_upstream_recurrent=adaptive,
        use_upstream_conv=adaptive,
    )
    if adaptive:
        metadata.spec_state_indices_tensor = torch.arange(1, 9, dtype=torch.int32).reshape(2, 4)
        conv_metadata = metadata.spec_decode_metadata.spec_causal_conv1d
        conv_metadata.query_start_loc = torch.tensor([0, 1, 4], dtype=torch.int32)
        conv_metadata.num_accepted_tokens = torch.tensor([3, 2], dtype=torch.int32)
        metadata.spec_decode_metadata.actual_seq_lengths = torch.tensor([0, 1, 3], dtype=torch.int32)
    if not speculative:
        # The last graph row has no token. Only the native state indices are flattened.
        metadata.non_spec_state_indices_tensor = torch.tensor([1, 2, 3, 4, 0], dtype=torch.int32)
        metadata.non_spec_query_start_loc = torch.tensor([0, 1, 2, 3, 4, 4], dtype=torch.int32)
        conv_metadata = metadata.non_spec_decode_metadata.causal_conv1d
        conv_metadata.query_start_loc = metadata.non_spec_query_start_loc
        conv_metadata.cache_indices = metadata.non_spec_state_indices_tensor
        metadata.non_spec_decode_metadata.actual_seq_lengths = torch.tensor([0, 1, 1, 1, 1, 0], dtype=torch.int32)
    output = torch.empty(4, 1, 2, dtype=dtype)
    z = torch.ones_like(output) if norm_path else None
    layer.norm = Mock(activation="sigmoid", norm_before_gate=True, group_size=None, bias=None)
    layer.norm.forward_oot.side_effect = lambda x, gate, out: out.copy_(x)
    context = ForwardContext(
        no_compile_layers={layer.prefix: layer},
        attn_metadata={layer.prefix: metadata},
        slot_mapping={},
    )
    gating_g = torch.zeros(1, 4, 1)
    gating_beta = torch.ones(1, 4, 1)
    normalized: list[torch.Tensor] = []

    def l2norm(x):
        normalized.append(x)
        return x

    def recurrent(q, k, v, state, **kwargs):
        torch.testing.assert_close(q, packed[:, :2].reshape(4, 1, 2))
        torch.testing.assert_close(k, packed[:, 2:4].reshape(4, 1, 2))
        torch.testing.assert_close(v, packed[:, 4:].reshape(4, 1, 2))
        if speculative:
            torch.testing.assert_close(kwargs["num_accepted_tokens"], torch.tensor([1, 2], dtype=torch.int32))
        else:
            assert kwargs["ssm_state_indices"].tolist() == [1, 2, 3, 4]
            assert kwargs["actual_seq_lengths"].tolist() == [0, 1, 1, 1, 1, 0]
        return v.clone()

    def upstream_recurrent(q, k, v, **kwargs):
        torch.testing.assert_close(q[0], packed[:, :2].reshape(4, 1, 2))
        torch.testing.assert_close(k[0], packed[:, 2:4].reshape(4, 1, 2))
        torch.testing.assert_close(v[0], packed[:, 4:].reshape(4, 1, 2))
        assert q is normalized[-2]
        assert k is normalized[-1]
        assert kwargs["g"] is gating_g
        assert kwargs["beta"] is gating_beta
        if speculative:
            assert kwargs["ssm_state_indices"] is metadata.spec_state_indices_tensor
            assert kwargs["cu_seqlens"] is conv_metadata.query_start_loc
            assert kwargs["num_accepted_tokens"].tolist() == [3, 2]
        else:
            assert kwargs["ssm_state_indices"] is metadata.non_spec_state_indices_tensor
            assert kwargs["cu_seqlens"] is metadata.non_spec_decode_metadata.causal_conv1d.query_start_loc
            assert kwargs["cu_seqlens"].tolist() == [0, 1, 2, 3, 4, 4]
            assert "num_accepted_tokens" not in kwargs
        return v.clone(), kwargs["initial_state"]

    def verify(
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        *,
        checkpoint_state,
        replay_cache,
        query_start_loc,
        state_indices,
        spec_query_len,
        **kwargs,
    ):
        assert A_log is layer.A_log
        assert dt_bias is layer.dt_bias
        torch.testing.assert_close(a, torch.zeros(4, 1))
        torch.testing.assert_close(b, torch.zeros(4, 1))
        assert checkpoint_state is layer.kv_cache[1]
        assert replay_cache is layer.kv_cache[2]
        assert state_indices.shape == (2,) and spec_query_len == layer.num_spec + 1
        torch.testing.assert_close(q, packed[:, :2].reshape(1, 4, 1, 2))
        torch.testing.assert_close(k, packed[:, 2:4].reshape(1, 4, 1, 2))
        if norm_path == "fused":
            gate, weight, eps = kwargs["sigmoid_norm"]
            torch.testing.assert_close(gate, z)
            assert weight is layer.norm.weight and eps is layer.norm.eps
            return kwargs["out"].copy_(v)
        assert kwargs.get("sigmoid_norm") is None
        return v.clone()

    if norm_path == "fused":
        monkeypatch.setattr(
            "vllm_ascend.attention.gdn.prepare_verify_norm", lambda qkv, state, replay, out, norm, *_: norm
        )

    # Reject the inherited concat helper for all real decode inputs.
    original = layer.rearrange_mixed_qkv.side_effect
    layer.rearrange_mixed_qkv.side_effect = lambda x: (
        original(x) if x is None else pytest.fail("decode used inherited QKV concat")
    )
    with (
        override_forward_context(context),
        patch("torch.cat", side_effect=AssertionError("unexpected decode cat")),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating",
            return_value=(gating_g, gating_beta),
        ),
        patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=l2norm),
        patch("vllm_ascend.attention.gdn.causal_conv1d_update", side_effect=lambda x, *a, **k: x.clone()) as conv,
        patch(
            "vllm_ascend.attention.gdn.causal_conv1d_update_varlen", side_effect=lambda x, *a, **k: x.clone()
        ) as varlen_conv,
        patch("vllm_ascend.attention.gdn.recurrent_gated_delta_rule", side_effect=recurrent) as native,
        patch("vllm_ascend.attention.gdn.fused_recurrent_gated_delta_rule", side_effect=upstream_recurrent) as upstream,
        patch(
            "vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(AscendDeviceType.A3)
        ),
        patch("vllm_ascend.ops.tilelang.gdn_recoverssm_adapter._triton_verify", side_effect=verify) as triton,
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        AscendGatedDeltaNetAttention._forward_core(layer, packed, torch.zeros(4, 1), torch.zeros(4, 1), output, z=z)
    torch.testing.assert_close(output, packed[:, 4:].reshape(4, 1, 2))
    assert triton.call_count == int(speculative and recover)
    assert layer.norm.forward_oot.call_count == int(norm_path == "separate")
    expect_upstream = not (speculative and recover) and (dtype == torch.float16 or (speculative and adaptive))
    assert native.call_count == int(not expect_upstream and not (speculative and recover))
    assert upstream.call_count == int(expect_upstream)
    if speculative:
        selected_conv = varlen_conv if adaptive else conv
        torch.testing.assert_close(
            selected_conv.call_args.kwargs["num_accepted_tokens"],
            torch.tensor([3, 2] if adaptive else [1, 2], dtype=torch.int32),
        )
    if adaptive:
        conv.assert_not_called()
        varlen_conv.assert_called_once()
    else:
        varlen_conv.assert_not_called()


@pytest.mark.parametrize("mixed,head_dim", [(False, 16), (True, 16), (False, 2)])
def test_prefill_conv_layout_for_pure_and_mixed_batches(mixed, head_dim):
    layer = _make_layer()
    layer.head_k_dim = layer.head_v_dim = head_dim
    layer.key_dim = layer.value_dim = head_dim
    layer.kv_cache = (torch.zeros(2, 1, 3 * head_dim), torch.zeros(2, 1, head_dim, head_dim))
    metadata = _make_mixed_metadata()
    if not mixed:
        metadata.num_decodes = metadata.num_decode_tokens = 0
        metadata.num_prefill_tokens = 3
        metadata.prefill_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
        conv_meta = metadata.non_spec_prefill_metadata.causal_conv1d
        conv_meta.query_start_loc = metadata.prefill_query_start_loc
        conv_meta.cache_indices = torch.tensor([1], dtype=torch.int32)
        conv_meta.initial_state_mode = torch.tensor([1], dtype=torch.int32)
    packed = torch.arange(9 * head_dim, dtype=torch.float32).reshape(3, 3 * head_dim)
    expected_head_num = 3 if head_dim == 16 else 0

    def conv(x, *args, **kwargs):
        assert kwargs["head_num"] == expected_head_num
        torch.testing.assert_close(x, packed[1:] if mixed else packed)
        if expected_head_num:
            return x.reshape(-1, 3, head_dim).transpose(0, 1).contiguous()
        return x.clone()

    def rearrange(x):
        if x is None:
            return None, None, None
        assert not expected_head_num, "head-first prefill used the old QKV rearrangement"
        return tuple(part.reshape(1, -1, 1, head_dim) for part in x.split(head_dim, dim=-1))

    layer.rearrange_mixed_qkv.side_effect = rearrange
    context = ForwardContext(
        no_compile_layers={layer.prefix: layer},
        attn_metadata={layer.prefix: metadata},
        slot_mapping={},
    )
    output = torch.empty(3, 1, head_dim)
    with (
        override_forward_context(context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch("vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=None),
        patch(
            "vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating",
            return_value=(torch.zeros(1, 3, 1), torch.ones(1, 3, 1)),
        ),
        patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=conv) as conv_mock,
        patch(
            "vllm_ascend.attention.gdn.causal_conv1d_update",
            side_effect=lambda x, *args, **kwargs: x.clone(),
        ) as update_mock,
        patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=lambda x: x),
        patch("vllm_ascend.attention.gdn.clear_ssm_states"),
        patch(
            "vllm_ascend.attention.gdn.chunk_gated_delta_rule",
            side_effect=lambda **kw: (kw["v"].clone(), kw["initial_state"]),
        ),
        patch(
            "vllm_ascend.attention.gdn.recurrent_gated_delta_rule",
            side_effect=lambda q, k, v, *args, **kw: v.clone(),
        ),
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        AscendGatedDeltaNetAttention._forward_core(layer, packed, torch.zeros(3, 1), torch.zeros(3, 1), output)
    conv_mock.assert_called_once()
    if mixed:
        update_mock.assert_called_once()
        torch.testing.assert_close(update_mock.call_args.args[0], packed[:1])
    else:
        update_mock.assert_not_called()
    torch.testing.assert_close(output, packed[:, 2 * head_dim :].reshape(3, 1, head_dim))


@pytest.mark.parametrize("padded_state", [True, False])
def test_prefill_gathers_only_selected_rows_from_padded_state(padded_state) -> None:
    """A page-padded state cache must not be materialized by plain indexing."""
    head_dim = 2
    layer = _make_layer()
    if padded_state:
        # Logical state rows sitting inside pages that carry padding lanes,
        # mirroring the non-contiguous hybrid KV-cache view on MRv2.
        backing = torch.zeros(2, 1, head_dim, 2 * head_dim)
        ssm_state = backing[..., :head_dim]
    else:
        ssm_state = torch.zeros(2, 1, head_dim, head_dim)
    layer.kv_cache = (torch.zeros(2, 1, 3 * head_dim), ssm_state)

    metadata = _make_mixed_metadata()
    metadata.num_decodes = metadata.num_decode_tokens = 0
    metadata.num_prefill_tokens = 3
    metadata.prefill_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    conv_meta = metadata.non_spec_prefill_metadata.causal_conv1d
    conv_meta.query_start_loc = metadata.prefill_query_start_loc
    conv_meta.cache_indices = torch.tensor([1], dtype=torch.int32)
    conv_meta.initial_state_mode = torch.tensor([1], dtype=torch.int32)

    packed = torch.arange(9 * head_dim, dtype=torch.float32).reshape(3, 3 * head_dim)
    context = ForwardContext(
        no_compile_layers={layer.prefix: layer},
        attn_metadata={layer.prefix: metadata},
        slot_mapping={},
    )
    output = torch.empty(3, 1, head_dim)

    def gather_state(state, indices, has_initial_state):
        gathered = state.index_select(0, indices.to(torch.long))
        zero_rows = ~has_initial_state.to(torch.bool)
        gathered[zero_rows] = 0
        return gathered

    def scatter_state(state, indices, source):
        state.index_copy_(0, indices.to(torch.long), source)

    def conv(x, *args, **kwargs):
        assert kwargs["head_num"] == 0
        return x.clone()

    with (
        override_forward_context(context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch("vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=None),
        patch(
            "vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating",
            return_value=(torch.zeros(1, 3, 1), torch.ones(1, 3, 1)),
        ),
        patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=conv),
        patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=lambda x: x),
        patch("vllm_ascend.attention.gdn.clear_ssm_states") as clear_mock,
        patch("vllm_ascend.attention.gdn.gather_ssm_states", side_effect=gather_state) as gather_mock,
        patch("vllm_ascend.attention.gdn.scatter_ssm_states_", side_effect=scatter_state) as scatter_mock,
        patch(
            "vllm_ascend.attention.gdn.chunk_gated_delta_rule",
            side_effect=lambda **kw: (
                kw["v"].clone(),
                torch.full_like(kw["initial_state"], 7.0),
            ),
        ),
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        AscendGatedDeltaNetAttention._forward_core(layer, packed, torch.zeros(3, 1), torch.zeros(3, 1), output)

    torch.testing.assert_close(output, packed[:, 2 * head_dim :].reshape(3, 1, head_dim))
    if padded_state:
        # Only the selected prefill row is read and written; the padding lanes
        # and every other page stay untouched.
        gather_mock.assert_called_once()
        assert gather_mock.call_args.args[0] is ssm_state
        scatter_mock.assert_called_once()
        assert scatter_mock.call_args.args[0] is ssm_state
        clear_mock.assert_not_called()
        torch.testing.assert_close(backing[1, 0, :, :head_dim], torch.full((head_dim, head_dim), 7.0))
        assert torch.count_nonzero(backing[1, 0, :, head_dim:]) == 0
        assert torch.count_nonzero(backing[0]) == 0
    else:
        gather_mock.assert_not_called()
        scatter_mock.assert_not_called()
        clear_mock.assert_called_once()
        torch.testing.assert_close(ssm_state[1], torch.full((1, head_dim, head_dim), 7.0))


@pytest.mark.parametrize(
    "mode",
    [
        "decode",
        "spec",
        "spec_short_native",
        "mixed",
        "spec_fallback",
        "spec_eight",
        "spec_wide",
        "spec_recover",
        "decode_no_bias",
    ],
)
def test_fused_recurrent_raw_inputs_and_prefill_boundary(mode):
    """Only the native fused kernel may consume raw gates and unnormalized Q/K."""
    from contextlib import ExitStack

    is_spec = mode.startswith("spec")
    use_recovery = mode == "spec_recover"
    missing_bias = mode == "decode_no_bias"
    use_fallback = mode == "spec_fallback"
    query_len = 9 if mode == "spec_wide" else 8 if mode == "spec_eight" else 2
    layer = _make_layer()
    layer.use_gdn_recoverssm = use_recovery
    if missing_bias:
        layer._recurrent_dt_bias_fp32 = None
    layer.head_k_dim = layer.head_v_dim = 128
    layer.key_dim = layer.value_dim = 128
    layer.conv1d = nn.Conv1d(1, 384, 2, bias=False).to(torch.bfloat16)
    layer.model_config.dtype = torch.bfloat16
    initialize_packed_conv_weight(layer)
    _pack_conv_weights(layer.conv1d)
    layer.kv_cache = (torch.zeros(4, 1, 384), torch.zeros(4, 1, 128, 128))
    meta = _make_mixed_metadata()
    tokens = 3 if mode in ("mixed", "spec_short_native") else 2 * query_len if is_spec else 4
    if is_spec:
        layer.kv_cache = (torch.zeros(2, 1, 384), torch.zeros(2 * query_len, 1, 128, 128))
    if mode != "mixed":
        meta.num_prefills = meta.num_prefill_tokens = 0
        meta.num_decodes = 4 if mode in ("decode", "decode_no_bias") else 0
        meta.num_decode_tokens = 4 if mode in ("decode", "decode_no_bias") else 0
        meta.num_actual_tokens = tokens
        meta.num_spec_decodes = 2 if is_spec else 0
        meta.num_spec_decode_tokens = tokens if is_spec else 0
        meta.spec_sequence_masks = torch.tensor([True, True]) if is_spec else None
        meta.non_spec_state_indices_tensor = torch.arange(4, dtype=torch.int32)
        meta.spec_state_indices_tensor = torch.arange(2 * query_len, dtype=torch.int32).reshape(2, query_len)
        meta.spec_decode_metadata = GDNSpecDecodeMetadata(
            spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                query_start_loc=torch.tensor([0, query_len, tokens], dtype=torch.int32),
                cache_indices=torch.tensor([0, 1], dtype=torch.int32),
                num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
            ),
            actual_seq_lengths=torch.tensor([0, query_len, tokens - query_len], dtype=torch.int32),
            use_upstream_recurrent=mode == "spec_fallback",
            use_native_2d_state_indices=mode == "spec_short_native",
        )
    if use_recovery:
        layer.kv_cache = (*layer.kv_cache, torch.empty(1))
        meta.spec_sequence_masks = None
    packed = (torch.arange(tokens * 384).reshape(tokens, 384) % 23).to(torch.bfloat16)
    a = torch.arange(tokens, dtype=torch.bfloat16).reshape(tokens, 1)
    b = a + 5
    output = torch.empty(tokens, 1, 128, dtype=torch.bfloat16)
    calls = []

    def recurrent(q, k, v, state, **kwargs):
        if not missing_bias:
            for tensor in (q, k, v):
                assert tensor.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
                assert tensor.stride(-1) == 1
            assert k.storage_offset() - q.storage_offset() == 128
            assert v.storage_offset() - q.storage_offset() == 256
        calls.append((q, k, kwargs))
        return v.clone()

    def prefill_conv(x, *args, **kwargs):
        return x.reshape(-1, 3, 128).permute(1, 0, 2).contiguous()

    context = ForwardContext(
        no_compile_layers={layer.prefix: layer}, attn_metadata={layer.prefix: meta}, slot_mapping={}
    )
    with ExitStack() as stack:
        stack.enter_context(override_forward_context(context))
        stack.enter_context(patch("vllm_ascend.attention.gdn._supports_fused_recurrent_gdn", return_value=True))
        stack.enter_context(
            patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1))
        )
        stack.enter_context(
            patch(
                "vllm_ascend.attention.gdn.get_current_hardware_profile",
                return_value=SimpleNamespace(supports=lambda _: False),
            )
        )
        stack.enter_context(patch.object(AscendGatedDeltaNetAttention, "_probe_fused_chunk", return_value=False))
        gate = stack.enter_context(
            patch(
                "vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating",
                side_effect=lambda A, a, b, d, **kwargs: (a.unsqueeze(0).float() + 10, b.unsqueeze(0) + 20),
            )
        )
        norm = stack.enter_context(
            patch(
                "vllm_ascend.attention.gdn.l2norm_fwd",
                side_effect=(lambda x: x + 1)
                if use_fallback or missing_bias
                else AssertionError("external recurrent L2 norm"),
            )
        )
        stack.enter_context(
            patch("vllm_ascend.attention.gdn.causal_conv1d_update", side_effect=lambda x, *args, **kwargs: x)
        )
        stack.enter_context(patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=prefill_conv))
        stack.enter_context(patch("vllm_ascend.attention.gdn.recurrent_gated_delta_rule", side_effect=recurrent))
        stack.enter_context(patch("vllm_ascend.attention.gdn.uses_tilelang_gdn_recovery", return_value=use_recovery))
        recovery = stack.enter_context(
            patch("vllm_ascend.attention.gdn.gdn_recoverssm_verify", side_effect=lambda *args, **kw: args[6].clone())
        )
        fallback = stack.enter_context(
            patch(
                "vllm_ascend.attention.gdn.fused_recurrent_gated_delta_rule",
                side_effect=lambda **kw: (kw["v"].clone(), None),
            )
        )
        chunk = stack.enter_context(
            patch(
                "vllm_ascend.attention.gdn.chunk_gated_delta_rule",
                side_effect=lambda **kw: (kw["v"].clone(), kw["initial_state"].clone()),
            )
        )
        stack.enter_context(patch("vllm_ascend.attention.gdn.clear_ssm_states"))
        stack.enter_context(patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"))
        AscendGatedDeltaNetAttention._forward_core(layer, packed, b, a, output)

    if use_recovery:
        recovery.assert_called_once()
        assert recovery.call_args.kwargs["use_tilelang"]
        fallback.assert_not_called()
        gate.assert_not_called()
        norm.assert_not_called()
        assert calls == []
        args = recovery.call_args.args
        torch.testing.assert_close(args[1], a)
        torch.testing.assert_close(args[2], b)
        for tensor in args[4:7]:
            assert tensor.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
            assert tensor.stride(-1) == 1 and tensor.stride(1) == packed.stride(0)
        assert recovery.call_args.kwargs["out"].data_ptr() == output.data_ptr()
        for tensor, expected in zip(args[4:7], packed.split(128, dim=-1)):
            torch.testing.assert_close(tensor, expected.reshape(1, tokens, 1, 128))
        torch.testing.assert_close(output, packed[:, 256:].reshape(tokens, 1, 128))
        return

    recovery.assert_not_called()
    if missing_bias:
        fallback.assert_not_called()
        chunk.assert_not_called()
        gate.assert_called_once()
        assert gate.call_args.args[3] is layer.dt_bias
        assert norm.call_count == 2
        assert len(calls) == 1
        q, k, kwargs = calls[0]
        torch.testing.assert_close(q, packed[:, :128].reshape(tokens, 1, 128) + 1)
        torch.testing.assert_close(k, packed[:, 128:256].reshape(tokens, 1, 128) + 1)
        torch.testing.assert_close(kwargs["g"], a.float() + 10)
        torch.testing.assert_close(kwargs["beta"], b + 20)
        for flag in ("use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "A_log", "dt_bias"):
            assert flag not in kwargs
        torch.testing.assert_close(output, packed[:, 256:].reshape(tokens, 1, 128))
        return

    if use_fallback:
        assert calls == []
        fallback.assert_called_once()
        gate.assert_called_once()
        assert norm.call_count == 2
        kwargs = fallback.call_args.kwargs
        torch.testing.assert_close(kwargs["q"], packed[:, :128].reshape(1, tokens, 1, 128) + 1)
        torch.testing.assert_close(kwargs["k"], packed[:, 128:256].reshape(1, tokens, 1, 128) + 1)
        torch.testing.assert_close(kwargs["g"], a.unsqueeze(0).float() + 10)
        torch.testing.assert_close(kwargs["beta"], b.unsqueeze(0) + 20)
        assert kwargs["initial_state"] is layer.kv_cache[1]
        assert kwargs["ssm_state_indices"] is meta.spec_state_indices_tensor
        assert kwargs["num_accepted_tokens"] is meta.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens
        for flag in ("use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "A_log", "dt_bias"):
            assert flag not in kwargs
        torch.testing.assert_close(output, packed[:, 256:].reshape(tokens, 1, 128))
        return

    fallback.assert_not_called()
    assert len(calls) == 1
    q, k, kwargs = calls[0]
    n = 1 if mode == "mixed" else tokens
    torch.testing.assert_close(q, packed[:n, :128].reshape(n, 1, 128))
    torch.testing.assert_close(k, packed[:n, 128:256].reshape(n, 1, 128))
    torch.testing.assert_close(kwargs["g"], a[:n])
    torch.testing.assert_close(kwargs["beta"], b[:n])
    assert kwargs["A_log"] is layer.A_log and kwargs["dt_bias"] is layer.dt_bias
    for flag in ("use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel"):
        assert kwargs[flag] is True
    if is_spec:
        if mode == "spec_short_native":
            assert kwargs["ssm_state_indices"] is meta.spec_state_indices_tensor
        else:
            torch.testing.assert_close(kwargs["ssm_state_indices"], torch.arange(tokens, dtype=torch.int32))
        torch.testing.assert_close(kwargs["num_accepted_tokens"], torch.tensor([1, 2], dtype=torch.int32))
    if mode == "mixed":
        gate.assert_called_once()
        torch.testing.assert_close(gate.call_args.args[1], a[1:])
        torch.testing.assert_close(chunk.call_args.kwargs["g"], a[1:].unsqueeze(0).float() + 10)
        torch.testing.assert_close(chunk.call_args.kwargs["beta"], b[1:].unsqueeze(0) + 20)
    else:
        gate.assert_not_called()
        chunk.assert_not_called()
    torch.testing.assert_close(output, packed[:, 256:].reshape(tokens, 1, 128))


def test_recurrent_gate_bias_refresh_preserves_loaded_values_and_storage():
    from vllm_ascend.attention.gdn import _refresh_recurrent_gate_bias

    layer = nn.Module()
    layer.dt_bias = nn.Parameter(torch.tensor([0.3, -1.7], dtype=torch.bfloat16))
    layer.register_buffer("_recurrent_dt_bias_fp32", torch.empty(2), persistent=False)
    ptr = layer._recurrent_dt_bias_fp32.data_ptr()
    _refresh_recurrent_gate_bias(layer)
    torch.testing.assert_close(layer._recurrent_dt_bias_fp32, layer.dt_bias.float(), rtol=0, atol=0)
    with torch.no_grad():
        layer.dt_bias.add_(1)
    _refresh_recurrent_gate_bias(layer)
    assert layer._recurrent_dt_bias_fp32.data_ptr() == ptr
    torch.testing.assert_close(layer._recurrent_dt_bias_fp32, layer.dt_bias.float(), rtol=0, atol=0)
    assert "_recurrent_dt_bias_fp32" not in layer.state_dict()


def test_prepare_verify_norm_guards_mix_requirements(monkeypatch):
    from vllm_ascend.ops.triton.gdn import gdn_recoverssm_verify as verify_mod

    monkeypatch.setattr(verify_mod, "scope", object())
    tokens, hk, hv, dim, window = 8, 8, 24, 128, 4
    qkv = torch.empty(tokens, (2 * hk + hv) * dim, dtype=torch.bfloat16)
    state = torch.empty(3, hv, dim, dim, dtype=torch.bfloat16)
    replay = torch.empty(3, hv, window, 2 * dim + 1, dtype=torch.float32)
    out = torch.empty(tokens + 4, hv, dim, dtype=torch.bfloat16)
    z = torch.empty(tokens, hv, dim, dtype=torch.bfloat16)
    weight = torch.ones(dim)
    starts = torch.tensor([0, 4, 8], dtype=torch.int32)
    a_log = torch.zeros(hv)
    bias = torch.zeros(hv, dtype=torch.bfloat16)

    def check(**overrides):
        args = dict(
            qkv=qkv,
            state=state,
            replay=replay,
            out=out,
            norm=(z, weight, 1e-6),
            starts=starts,
            a_log=a_log,
            bias=bias,
            tokens=tokens,
            hk=hk,
            window=window,
        )
        args.update(overrides)
        return verify_mod.prepare_verify_norm(**args)

    assert check()
    padded_state = torch.empty(3, hv, dim * dim + 16, dtype=torch.bfloat16)[..., :-16].unflatten(-1, (dim, dim))
    padded_replay = torch.empty(3, hv, window * (2 * dim + 1) + 16)[..., :-16].unflatten(-1, (window, 2 * dim + 1))
    strided_1d = torch.zeros(2 * hv)[::2]
    assert not check(state=padded_state)
    assert not check(replay=padded_replay)
    assert not check(starts=torch.tensor([0, -1, 4, -1, 8], dtype=torch.int32)[::2])
    assert not check(a_log=strided_1d)
    assert not check(bias=strided_1d)
    assert not check(qkv=torch.empty(tokens, (2 * hk + hv) * dim + 16, dtype=torch.bfloat16)[:, :-16])
    assert not check(hk=4)
    assert not check(window=3)
    assert not check(qkv=qkv.float())
    monkeypatch.setattr(verify_mod, "scope", None)
    assert not check()
