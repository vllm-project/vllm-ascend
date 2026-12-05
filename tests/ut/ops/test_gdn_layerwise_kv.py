# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    qwen_gdn_attention_core,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _pack_conv_weights,
    initialize_packed_conv_weight,
)
from vllm_ascend.attention.gdn_attn_builder import (
    GDNCausalConv1dMetadata,
    GDNPrefillMetadata,
    _build_non_spec_chunked_prefill_metadata,
)


class _Linear(nn.Module):
    def __init__(self, output_size: int):
        super().__init__()
        self.output_size = output_size

    def forward(self, hidden_states: torch.Tensor):
        return hidden_states[:, : self.output_size], None


class _Norm(nn.Module):
    def forward(self, hidden_states: torch.Tensor, z: torch.Tensor):
        del z
        return hidden_states


class _OutputProjection(nn.Module):
    def forward(self, hidden_states: torch.Tensor):
        return hidden_states, None


class _GDNForwardWrapper(nn.Module):
    forward = AscendGatedDeltaNetAttention.forward
    _forward_core = AscendGatedDeltaNetAttention._forward_core
    _split_ba_for_tp = AscendGatedDeltaNetAttention._split_ba_for_tp

    def __init__(self):
        super().__init__()
        self.in_proj_qkv = _Linear(2)
        self.in_proj_ba = _Linear(2)
        self.in_proj_z = _Linear(2)
        self.norm = _Norm()
        self.out_proj = _OutputProjection()
        self.conv1d = nn.Conv1d(1, 2, kernel_size=2)
        self.model_config = SimpleNamespace(dtype=self.conv1d.weight.dtype)
        self.vllm_config = SimpleNamespace()
        initialize_packed_conv_weight(self)
        _pack_conv_weights(self.conv1d)
        self.num_k_heads = 1
        self.num_v_heads = 1
        self.tp_size = 1
        self.head_k_dim = 2
        self.head_v_dim = 2
        self.activation = None
        self.register_buffer("A_log", torch.zeros(1))
        self.register_buffer("dt_bias", torch.zeros(1))
        self.register_buffer("conv_state", torch.zeros(1, 1, 2))
        self.register_buffer("ssm_state", torch.zeros(1, 1, 2, 2))
        self.prefix = "layers.0.linear_attn"

    @property
    def kv_cache(self):
        return self.conv_state, self.ssm_state

    def split_ba(self, ba: torch.Tensor):
        # Avoid torch.chunk: torch-npu's aten.split fallback conflicts with
        # PyTorch's decomposition check when CI is set.
        midpoint = ba.shape[-1] // 2
        return ba[..., :midpoint], ba[..., midpoint:]

    def rearrange_mixed_qkv(self, mixed_qkv: torch.Tensor | None):
        if mixed_qkv is None:
            return None, None, None
        projected = mixed_qkv.reshape(1, mixed_qkv.shape[0], 1, 2)
        return projected, projected, projected


def _run_gdn_forward(
    model: nn.Module,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    return model(hidden_states)


def test_head_sharded_gdn_projects_global_tokens_and_returns_local_rows():
    model = _GDNForwardWrapper()
    model.out_proj.pcp_group = SimpleNamespace(world_size=2)
    global_hidden = torch.arange(8, dtype=torch.float32).view(4, 2)
    local_hidden = global_hidden[[0, 3]]
    gather = Mock(return_value=global_hidden)
    output = torch.empty_like(local_hidden)

    def core(qkv, b, a, out, prefix, use_aiter):
        torch.testing.assert_close(qkv, global_hidden)
        out.copy_(qkv.view_as(out) + 1)

    with (
        patch.object(torch.ops.vllm, "pcp_gather_tokens", gather),
        patch.object(torch.ops.vllm, "qwen_gdn_attention_core", side_effect=core),
        patch.object(torch.ops.vllm, "pcp_scatter_tokens", side_effect=lambda rows, *_: rows[[0, 3]]),
    ):
        result = model(local_hidden, output)

    gather.assert_called_once_with(local_hidden, 2, model.prefix)
    torch.testing.assert_close(result, local_hidden + 1)
    torch.testing.assert_close(output, result)


def _make_prefill_metadata(device: torch.device | str = "cpu") -> GDNAttentionMetadata:
    metadata = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=2,
        non_spec_state_indices_tensor=torch.tensor([0], dtype=torch.int32, device=device),
    )
    # These fields are constructor arguments only in newer vLLM releases.
    # Assigning them after construction also supports the older metadata class
    # while exercising the same production GDN prefill path.
    metadata.prefill_query_start_loc = torch.tensor([0, 2], dtype=torch.int32, device=device)
    metadata.prefill_state_indices = torch.tensor([0], dtype=torch.int64, device=device)
    metadata.prefill_has_initial_state = torch.tensor([True], device=device)
    metadata.non_spec_prefill_metadata = GDNPrefillMetadata(
        causal_conv1d=GDNCausalConv1dMetadata(
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device=device),
            cache_indices=torch.tensor([0], dtype=torch.int32, device=device),
            initial_state_mode=torch.tensor([1], dtype=torch.int32, device=device),
        ),
        chunk=Mock(),
    )
    return metadata


@pytest.mark.parametrize(
    ("request_tilelang", "accept_tilelang", "has_fla_op", "expected_backend"),
    [
        (False, False, True, "fla"),
        (True, True, False, "tilelang"),
        (True, False, True, "fla"),
        (True, False, False, "triton"),
    ],
)
@pytest.mark.parametrize(
    ("state_dtype", "has_initial"),
    [(torch.float32, True), (torch.bfloat16, True), (torch.bfloat16, False)],
)
def test_prefill_dispatch_with_strided_ssm_cache(
    request_tilelang, accept_tilelang, has_fla_op, expected_backend, state_dtype, has_initial
):
    model = _GDNForwardWrapper()
    ssm_storage = torch.zeros(16, dtype=state_dtype)
    model.ssm_state = torch.as_strided(
        ssm_storage,
        size=(2, 1, 2, 2),
        stride=(8, 4, 2, 1),
    )
    cache_value = 2.015625
    model.ssm_state[1].fill_(cache_value)
    assert not model.ssm_state.is_contiguous()

    metadata = _make_prefill_metadata()
    metadata.prefill_state_indices = torch.tensor([1], dtype=torch.int64)
    metadata.prefill_has_initial_state = torch.tensor([has_initial])
    metadata.non_spec_prefill_metadata.causal_conv1d.initial_state_mode.fill_(int(has_initial))
    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_value_heads=1)),
        )
    )
    chunk_metadata = _build_non_spec_chunked_prefill_metadata(
        builder,
        metadata.prefill_query_start_loc,
        torch.device("cpu"),
        build_device_metadata=not has_fla_op,
    )
    metadata.non_spec_prefill_metadata.chunk = chunk_metadata
    for field in (
        "chunk_indices_chunk64",
        "chunk_offsets_chunk64",
        "update_chunk_offsets_chunk64",
        "final_chunk_indices_chunk64",
        "chunk_indices_large_block",
        "block_indices_cumsum",
    ):
        assert (getattr(chunk_metadata, field) is None) == has_fla_op

    forward_context = ForwardContext(
        no_compile_layers={model.prefix: model},
        attn_metadata={model.prefix: metadata},
        slot_mapping={},
    )
    mixed_qkv = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    core_attn_out = torch.empty(2, 1, 2)
    gating = (
        torch.zeros(1, 2, 1),
        torch.ones(1, 2, 1),
    )
    fused_op = object()
    gathered_dtypes = []
    start_value = cache_value if has_initial else 0
    update = 0.0234375

    def gather_state(state, indices, has_initial_state, *, output_dtype=None):
        assert state is model.ssm_state
        assert has_initial_state.tolist() == [has_initial]
        selected = state.index_select(0, indices).to(output_dtype or state.dtype)
        gathered_dtypes.append(selected.dtype)
        return selected if has_initial else torch.zeros_like(selected)

    def scatter_state(state, indices, values):
        assert state is model.ssm_state and values.dtype == state_dtype
        state.index_copy_(0, indices, values)

    def fla_prefill(**kwargs):
        assert kwargs["prebuilt_meta"] is chunk_metadata
        assert kwargs["fused_fwd"] is fused_op
        assert torch.count_nonzero(kwargs["beta"]) == 0  # A5 FLA chunk32 consumes raw b.
        assert kwargs["initial_state"].dtype == state_dtype
        return kwargs["v"].clone(), kwargs["initial_state"].float() + update

    def tilelang(layer, q, k, v, g, beta, initial, meta, output, z):
        assert layer is model and meta is chunk_metadata and beta is gating[1]
        assert initial.dtype == torch.float32
        torch.testing.assert_close(initial, torch.full_like(initial, start_value))
        if accept_tilelang:
            output.copy_(v.squeeze(0))
            return output.unsqueeze(0), initial + update, True
        return None

    def triton(**kwargs):
        assert kwargs["prebuilt_meta"] is chunk_metadata and kwargs["beta"] is gating[1]
        assert kwargs["initial_state"].dtype == state_dtype
        return kwargs["v"].clone(), kwargs["initial_state"].float() + update

    with (
        override_forward_context(forward_context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: True),
        ),
        patch(
            "vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=fused_op if has_fla_op else None
        ) as fla_probe,
        patch("vllm_ascend.attention.gdn._can_run_fused_prefill", return_value=request_tilelang),
        patch("vllm_ascend.ops.tilelang.gdn.integration.try_fused_prefill", side_effect=tilelang) as tilelang_mock,
        patch("vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating", return_value=gating),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fla_gdn_prefill", side_effect=fla_prefill) as fla_mock,
        patch("vllm_ascend.attention.gdn.gather_ssm_states", side_effect=gather_state),
        patch("vllm_ascend.attention.gdn.scatter_ssm_states_", side_effect=scatter_state) as scatter_mock,
        patch("vllm_ascend.attention.gdn.chunk_gated_delta_rule", side_effect=triton) as triton_fallback,
        patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=lambda x, *a, **k: x.clone()),
        patch("vllm_ascend.attention.gdn.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        norm_fused = AscendGatedDeltaNetAttention._forward_core(
            model,
            mixed_qkv,
            torch.zeros(2, 1),
            torch.zeros(2, 1),
            core_attn_out,
            fused_z=torch.empty_like(core_attn_out) if request_tilelang else None,
        )

    expected_gathers = [torch.float32] if request_tilelang else [state_dtype]
    if request_tilelang and not accept_tilelang and state_dtype != torch.float32:
        expected_gathers.append(state_dtype)
    assert gathered_dtypes == expected_gathers
    scatter_mock.assert_called_once()
    assert tilelang_mock.call_count == int(request_tilelang)
    assert fla_probe.call_count == int(expected_backend != "tilelang")
    assert fla_mock.call_count == int(expected_backend == "fla")
    assert triton_fallback.call_count == int(expected_backend == "triton")
    assert norm_fused == (expected_backend == "tilelang")
    torch.testing.assert_close(core_attn_out.view_as(mixed_qkv), mixed_qkv.float())
    torch.testing.assert_close(model.ssm_state[0], torch.zeros_like(model.ssm_state[0]))
    torch.testing.assert_close(
        model.ssm_state[1], torch.full_like(model.ssm_state[1], start_value + update), rtol=0, atol=0
    )


def test_non_bf16_prefill_falls_back_to_triton_pipeline_with_strided_ssm_cache():
    # Non-bf16 models (e.g. fp16 ColQwen3.5) must skip the fused prefill
    # paths (bf16-only) and dispatch to the Triton pipeline instead.
    model = _GDNForwardWrapper()
    ssm_storage = torch.zeros(16)
    model.ssm_state = torch.as_strided(
        ssm_storage,
        size=(2, 1, 2, 2),
        stride=(8, 4, 2, 1),
    )
    model.ssm_state[1].fill_(2)
    assert not model.ssm_state.is_contiguous()

    metadata = _make_prefill_metadata()
    metadata.prefill_state_indices = torch.tensor([1], dtype=torch.int64)
    chunk_metadata = _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(),
        metadata.prefill_query_start_loc,
        torch.device("cpu"),
        build_device_metadata=False,
    )
    metadata.non_spec_prefill_metadata.chunk = chunk_metadata

    forward_context = ForwardContext(
        no_compile_layers={model.prefix: model},
        attn_metadata={model.prefix: metadata},
        slot_mapping={},
    )
    mixed_qkv = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    core_attn_out = torch.empty(2, 1, 2)
    gating = (
        torch.zeros(1, 2, 1),
        torch.ones(1, 2, 1),
    )

    def fla_prefill(**kwargs):
        raise AssertionError("fused FLA prefill must not run for non-bf16 inputs")

    def triton_prefill(**kwargs):
        assert kwargs["prebuilt_meta"] is chunk_metadata
        assert kwargs["initial_state"].shape == (1, 1, 2, 2)
        return kwargs["v"].clone(), kwargs["initial_state"] + 1

    # The padded-cache branch gathers and scatters through Triton kernels.
    # CPU CI disables Triton, so swap in the equivalent torch reference.
    def gather_state(state, indices, has_initial_state, **kwargs):
        assert state is model.ssm_state
        assert kwargs == {}
        out = state.index_select(0, indices).contiguous()
        out[~has_initial_state] = 0
        return out

    def scatter_state(state, indices, values):
        assert state is model.ssm_state
        state.index_copy_(0, indices, values)

    with (
        override_forward_context(forward_context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: True),
        ),
        patch("vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=object()),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating", return_value=gating),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fla_gdn_prefill", side_effect=fla_prefill),
        patch("vllm_ascend.attention.gdn.chunk_gated_delta_rule", side_effect=triton_prefill) as triton_fallback,
        patch("vllm_ascend.attention.gdn.gather_ssm_states", side_effect=gather_state) as gather_mock,
        patch("vllm_ascend.attention.gdn.scatter_ssm_states_", side_effect=scatter_state) as scatter_mock,
        patch("vllm_ascend.attention.gdn.clear_ssm_states") as clear_mock,
        patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=lambda x, *a, **k: x.clone()),
        patch("vllm_ascend.attention.gdn.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        AscendGatedDeltaNetAttention._forward_core(
            model,
            mixed_qkv,
            torch.zeros(2, 1),
            torch.zeros(2, 1),
            core_attn_out,
        )

    gather_mock.assert_called_once()
    scatter_mock.assert_called_once()
    clear_mock.assert_not_called()
    triton_fallback.assert_called_once()
    torch.testing.assert_close(model.ssm_state[0], torch.zeros_like(model.ssm_state[0]))
    torch.testing.assert_close(model.ssm_state[1], torch.full_like(model.ssm_state[1], 3))


def test_connector_observes_updated_gdn_state_for_each_compiled_call():
    # vLLM registers this production dispatcher for NPU only. Keep a CPU
    # registration alive for this test so Inductor sees the same custom op.
    cpu_impl = torch.library.Library("vllm", "IMPL", "CPU")
    cpu_impl.impl("qwen_gdn_attention_core", qwen_gdn_attention_core)
    model = _GDNForwardWrapper()
    hidden_states = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    output = torch.empty_like(hidden_states)
    metadata = _make_prefill_metadata()
    chunk = metadata.non_spec_prefill_metadata.chunk
    chunk.cu_seqlens_host = (0, 2)
    forward_context = ForwardContext(
        no_compile_layers={model.prefix: model},
        attn_metadata={model.prefix: metadata},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
    )
    connector = Mock()
    observed_states = []

    def record_ready_state(layer_name, kv_cache_layer, attn_metadata):
        # PD push must identify the GDN state before a shared slot is reused.
        assert layer_name == model.prefix
        assert kv_cache_layer == []
        assert attn_metadata is forward_context.attn_metadata
        observed_states.append(tuple(state.clone() for state in model.kv_cache))

    connector.save_kv_layer.side_effect = record_ready_state

    def causal_conv1d(mixed_qkv, *args, **kwargs):
        del args, kwargs
        model.kv_cache[0].add_(1)
        return mixed_qkv.clone()

    def chunk_attention(**kwargs):
        initial_state = kwargs["initial_state"]
        value = kwargs["v"]
        return value + 1, initial_state + 1

    seen_boundaries = []

    def scatter_state(state, indices, source):
        assert state is model.ssm_state and source.dtype == state.dtype
        state.index_copy_(0, indices.long(), source)

    def fused_prefill(layer, q, k, v, g, beta, initial, meta, out, z):
        # The compiled op has no Z argument. Normalization stays in the
        # following graph segment and the core sees the current batch.
        assert z is None
        seen_boundaries.append(meta.cu_seqlens_host)
        if meta.cu_seqlens_host == (0, 1):
            return None
        out.copy_(v.squeeze(0) + 1)
        return out.unsqueeze(0), initial + 1, False

    gating = (
        torch.zeros(1, 2, 1),
        torch.zeros(1, 2, 1),
    )

    with (
        override_forward_context(forward_context),
        patch.object(torch.accelerator, "is_available", return_value=False),
        patch.multiple(
            "vllm_ascend.ops.tilelang.gdn.integration",
            can_use_fused_prefill_mode=lambda config: True,
            find_layer_bundle=lambda layer: "bundle",
            try_fused_prefill=fused_prefill,
        ),
        patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: False),
        ),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating", return_value=gating),
        patch("vllm_ascend.attention.gdn.clear_ssm_states"),
        patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=lambda x: x),
        patch.object(AscendGatedDeltaNetAttention, "_probe_fused_chunk", return_value=False),
        patch(
            "vllm_ascend.attention.gdn.gather_ssm_states",
            side_effect=lambda state, indices, has_initial_state, **kwargs: state.index_select(
                0, indices.to(torch.long)
            ),
        ),
        patch("vllm_ascend.attention.gdn.scatter_ssm_states_", side_effect=scatter_state),
        patch("vllm_ascend.attention.gdn.chunk_gated_delta_rule", side_effect=chunk_attention) as fallback,
        patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=lambda x, *a, **k: causal_conv1d(x, *a, **k)),
        patch(
            "vllm_ascend.attention.gdn.causal_conv1d_update",
            side_effect=lambda x, *a, **k: causal_conv1d(x, *a, **k),
        ),
        patch("vllm_ascend.attention.utils.has_kv_transfer_group", return_value=True),
        patch("vllm_ascend.attention.utils.is_v1_kv_transfer_group", return_value=True),
        patch("vllm_ascend.attention.utils.get_kv_transfer_group", return_value=connector),
        # NPU-only side effects live in the compiled forward on device; stub them
        # so the CPU inductor graph stays fullgraph (no graph break).
        patch("vllm_ascend.attention.gdn.wait_for_kv_layer_from_connector", lambda *a, **k: None),
    ):
        eager_output = _run_gdn_forward(model, hidden_states, output)
        torch.testing.assert_close(eager_output, hidden_states + 1)
        compiled_model = torch.compile(model, backend="inductor", fullgraph=True)
        for actual in (2, 1):
            metadata.num_actual_tokens = metadata.num_prefill_tokens = actual
            metadata.prefill_query_start_loc[-1] = actual
            metadata.non_spec_prefill_metadata.causal_conv1d.query_start_loc[-1] = actual
            chunk.cu_seqlens_host = (0, actual)
            compiled_output = _run_gdn_forward(compiled_model, hidden_states, output)
            torch.testing.assert_close(compiled_output[:actual], hidden_states[:actual] + 1)

    assert seen_boundaries == [(0, 2), (0, 2), (0, 1)]
    fallback.assert_called_once()
    assert connector.save_kv_layer.call_count == 3
    for execution, (conv_state, ssm_state) in enumerate(observed_states, start=1):
        torch.testing.assert_close(conv_state, torch.full_like(conv_state, execution))
        torch.testing.assert_close(ssm_state, torch.full_like(ssm_state, execution))
