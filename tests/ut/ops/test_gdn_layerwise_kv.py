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
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    qwen_gdn_attention_core,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _pack_conv_weights,
    initialize_packed_conv_weight,
    qwen_gdn_attention_core_norm_with_output,
    qwen_gdn_packed_attention_core_norm_with_output,
)
from vllm_ascend.attention.gdn_attn_builder import (
    GDNCausalConv1dMetadata,
    GDNPrefillMetadata,
    _build_non_spec_chunked_prefill_metadata,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops.head_parallel import HeadParallelRowLinear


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

    def forward_oot(
        self,
        hidden_states: torch.Tensor,
        z: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        del z
        out.copy_(hidden_states)
        return out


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


@pytest.mark.parametrize(("use_packed_gdn", "num_tokens"), [(False, 1), (False, 2), (True, 2)])
def test_non_interleaved_gdn_requires_model_opt_in_for_packed_path(use_packed_gdn, num_tokens):
    model = _GDNForwardWrapper()
    del model.in_proj_qkv
    model.in_proj_qkvz = _Linear(8)
    model.gqa_interleaved_layout = False
    model.key_dim = model.value_dim = 2
    if use_packed_gdn:
        model.use_packed_gdn = True

    hidden_states = torch.arange(num_tokens * 8, dtype=torch.float32).reshape(num_tokens, 8)
    qkv, z = hidden_states.split([6, 2], dim=-1)
    z = z.view(num_tokens, 1, 2)
    ba = hidden_states[:, :2]
    b, a = model.split_ba(ba)
    core_out = torch.zeros(num_tokens, 1, 2)

    with (
        patch("vllm_ascend.attention.gdn.get_forward_context", return_value=SimpleNamespace(attn_metadata={})),
        patch.object(torch.compiler, "is_compiling", return_value=True),
        patch("vllm_ascend.attention.gdn.supports_gdn_prepare", return_value=True) as supports_prepare,
        patch("vllm_ascend.attention.gdn.fla_fused_gdn_prepare", return_value=(qkv, z, b, a, core_out)) as fla_prepare,
        patch.object(torch.ops.vllm, "qwen_gdn_attention_core_norm_with_output") as generic_core,
        patch.object(
            torch.ops.vllm,
            "qwen_gdn_packed_attention_core_norm_with_output",
            side_effect=lambda _qkvz, _ba, out, *_: out.zero_(),
        ) as packed_core,
    ):
        result = model(hidden_states)

    if use_packed_gdn:
        packed_core.assert_called_once()
        generic_core.assert_not_called()
        fla_prepare.assert_not_called()
    else:
        packed_core.assert_not_called()
        generic_core.assert_called_once()
        if num_tokens == 1:
            supports_prepare.assert_not_called()
            fla_prepare.assert_not_called()
            torch.testing.assert_close(generic_core.call_args.args[0], qkv)
        else:
            fla_prepare.assert_called_once()
            assert generic_core.call_args.args[4] is core_out
    torch.testing.assert_close(result, torch.zeros(num_tokens, 2))


@pytest.mark.parametrize("metadata", [None, [{}, {}], SimpleNamespace()], ids=["none", "microbatches", "single-object"])
def test_a2_qwen4_decoder_scatters_without_layer_metadata(monkeypatch, metadata):
    from vllm_ascend.models.qwen4_exp import model as qwen4

    hidden = torch.ones(4, 2)
    scatter = Mock(return_value=hidden[:2])
    monkeypatch.setattr(qwen4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(qwen4, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(qwen4, "sp_reduce_scatter", scatter)

    context = ForwardContext(no_compile_layers={}, attn_metadata=metadata, slot_mapping={})
    with override_forward_context(context):
        result = qwen4._qwen4_exp_sp_reduce_scatter(hidden)

    scatter.assert_called_once_with(hidden)
    assert result is scatter.return_value


def test_head_sharded_gdn_projects_global_tokens_and_returns_local_rows():
    model = _GDNForwardWrapper()
    model.out_proj.pcp_group = SimpleNamespace(world_size=2)
    model.out_proj.tp_group = SimpleNamespace(world_size=2)
    model.out_proj.reduce_results = True
    model.out_proj.can_reduce_scatter_rows = Mock(return_value=False)  # No scatter group configured (e.g. 310P).
    metadata = SimpleNamespace(
        pcp_local_idx=torch.tensor([0, 3]),
        pcp_scatter_idx=torch.arange(4),
        pcp_scatter_mask=torch.ones(4, dtype=torch.bool),
    )
    global_hidden = torch.arange(8, dtype=torch.float32).view(4, 2)
    local_hidden = global_hidden[[0, 3]]
    gather = Mock(return_value=global_hidden)
    output = torch.empty_like(local_hidden)

    def core(qkv, b, a, out, prefix, use_aiter):
        torch.testing.assert_close(qkv, global_hidden)
        out.copy_(qkv.view_as(out) + 1)

    with (
        patch(
            "vllm_ascend.attention.gdn.get_forward_context",
            return_value=SimpleNamespace(attn_metadata={model.prefix: metadata}),
        ),
        patch.object(torch.ops.vllm, "pcp_gather_tokens", gather),
        patch.object(
            torch.ops.vllm,
            "qwen_gdn_attention_core_norm_with_output",
            side_effect=lambda qkv, _b, _a, _z, out, _prefix, _packed: core(qkv, None, None, out, None, None),
        ),
        patch.object(torch.ops.vllm, "pcp_scatter_tokens", side_effect=lambda rows, *_: rows[[0, 3]]),
    ):
        result = model(local_hidden, output)

    gather.assert_called_once_with(local_hidden, 2, model.prefix)
    model.out_proj.can_reduce_scatter_rows.assert_called_once_with(4)
    torch.testing.assert_close(result, local_hidden + 1)
    torch.testing.assert_close(output, result)


@pytest.mark.parametrize(
    ("local_tokens", "pcp_padding"),
    [
        pytest.param(3, 0, id="three-real-tokens-per-pcp-rank"),
        pytest.param(3, 1, id="three-slots-with-pcp-padding"),
        pytest.param(4, 1, id="four-aligned-slots"),
    ],
)
@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
def test_qwen4_decoder_scatter_matches_pcp_and_tp_token_ownership(local_tokens, pcp_padding, device, monkeypatch):
    from vllm_ascend.models.common.ops import sequence_parallel
    from vllm_ascend.models.qwen4_exp import model as qwen4

    # Alternate logical token ownership between the PCP ranks. The combined
    # extent is divisible by four even for three local tokens.
    tokens = 2 * local_tokens - pcp_padding
    owners = (torch.arange(0, tokens, 2), torch.arange(1, tokens, 2))
    restore = torch.empty(tokens, dtype=torch.long)
    gathered = torch.full((2 * local_tokens, 8), -99.0)
    for pcp_rank, indices in enumerate(owners):
        physical = pcp_rank * local_tokens + torch.arange(indices.numel())
        restore[indices] = physical
        gathered[physical] = (indices.float() + 1)[:, None]

    def masked_select(values, indices, valid):
        return torch.where(valid.reshape(-1, *([1] * (values.ndim - 1))), values.index_select(0, indices), 0)

    def packed_core(qkvz, _ba, out, *_):
        out.copy_(qkvz[:, :2].reshape_as(out))

    def packed_norm_scatter(qkvz, _ba, _out, scatter_out, indices, mask, *_):
        scatter_out.copy_(masked_select(qkvz[:, :2], indices, mask).reshape_as(scatter_out))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", masked_select)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", recurrent_pcp.pcp_gather_tokens)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_core)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)
    monkeypatch.setattr(qwen4, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(qwen4.upstream_model, "sp_reduce_scatter", qwen4._qwen4_exp_sp_reduce_scatter)
    monkeypatch.setattr(sequence_parallel, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.ops.vllm, "ascend_sp_reduce_scatter_impl", sequence_parallel._ascend_sp_reduce_scatter_impl
    )
    shard_size = (local_tokens + 1) // 2
    for pcp_rank, indices in enumerate(owners):
        builder = _make_pcp_builder(pcp_rank=pcp_rank, head_parallel_size=4)
        metadata = builder._attach_pcp(
            SimpleNamespace(),
            SimpleNamespace(
                local_num_tokens=local_tokens,
                global_batch=SimpleNamespace(num_tokens=tokens),
                hidden_restore_idx=restore,
                local_token_indices=indices,
                padded_gather_idx=None,
                segments_by_rank=None,
            ),
        )
        expected_local = torch.zeros(2 * shard_size, 2)
        expected_local[: indices.numel()] = (4 * (indices.float() + 1))[:, None]
        for tp_rank in range(2):
            group_rank = pcp_rank * 2 + tp_rank
            pcp = SimpleNamespace(
                world_size=2,
                all_gather=Mock(return_value=gathered),
                all_reduce=Mock(side_effect=lambda value: value * 2),
            )
            tp = SimpleNamespace(world_size=2, device_communicator=None)
            local_hidden = gathered[pcp_rank * local_tokens : (pcp_rank + 1) * local_tokens]
            monkeypatch.setattr(qwen4.upstream_model, "sp_all_gather", Mock(return_value=local_hidden))
            monkeypatch.setattr(qwen4, "get_pcp_group", Mock(return_value=pcp))
            monkeypatch.setattr(qwen4, "get_tp_group", Mock(return_value=tp))
            monkeypatch.setattr(recurrent_pcp, "get_pcp_group", Mock(return_value=pcp))
            monkeypatch.setattr(sequence_parallel, "get_tp_group", Mock(return_value=tp))

            def decoder_scatter(value, dim, rank=tp_rank):
                assert dim == 0
                assert value.shape[0] == 2 * shard_size
                assert torch.count_nonzero(value[local_tokens:]) == 0
                return value[rank * shard_size : (rank + 1) * shard_size] * 2

            tp_scatter = Mock(side_effect=decoder_scatter)
            monkeypatch.setattr(sequence_parallel, "tensor_model_parallel_reduce_scatter", tp_scatter)
            combined_scatter = Mock(
                side_effect=lambda value, dim, rank=group_rank: value[rank * shard_size : (rank + 1) * shard_size] * 4
            )
            pcp_select = Mock(wraps=recurrent_pcp.pcp_scatter_tokens)
            monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", pcp_select)
            communication = Mock()
            communication.attach_mock(pcp.all_gather, "pcp_all_gather")
            communication.attach_mock(pcp.all_reduce, "pcp_all_reduce")
            communication.attach_mock(pcp_select, "pcp_select")
            communication.attach_mock(tp_scatter, "decoder_tp_scatter")
            communication.attach_mock(combined_scatter, "combined_reduce_scatter")
            projection = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
            nn.Module.__init__(projection)
            projection.input_is_parallel = projection.return_bias = True
            projection.reduce_results = projection.skip_bias_add = False
            projection.bias = None
            projection.tp_rank = tp_rank * 2 + pcp_rank
            projection.pcp_group = pcp
            projection.tp_group = tp
            projection.head_parallel_group = SimpleNamespace(world_size=4, reduce_scatter=combined_scatter)
            projection.quant_method = SimpleNamespace(apply=lambda _layer, value, _bias: value)

            attention = _GDNForwardWrapper()
            del attention.in_proj_qkv
            attention.in_proj_qkvz = _Linear(8)
            attention.gqa_interleaved_layout = False
            attention.use_packed_gdn = True
            attention.out_proj = projection
            decoder = SimpleNamespace(
                ple=None,
                use_hc_sequence_parallel=True,
                use_sequence_parallel=True,
                layer_type="linear_attention",
                linear_attn=attention,
                attn_hyper_connection=SimpleNamespace(mix=lambda value: (value, value, None)),
                mlp_hyper_connection=SimpleNamespace(combine_and_mix=lambda value, out, _: (value, out, None)),
                mlp=lambda value, **_: value,
            )
            context = ForwardContext(no_compile_layers={}, attn_metadata={attention.prefix: metadata}, slot_mapping={})
            with override_forward_context(context):
                _, output, _ = qwen4.upstream_model.Qwen4ExpDecoderLayer.forward(
                    decoder,
                    torch.zeros(shard_size, 8),
                    None,
                    None,
                    torch.arange(local_tokens),
                    input_ids=None,
                    query_start_loc=None,
                    ngram_context=None,
                )

            torch.testing.assert_close(output, expected_local[tp_rank * shard_size : (tp_rank + 1) * shard_size])
            if local_tokens == 3:
                expected_calls = ["pcp_all_gather", "pcp_all_reduce", "pcp_select", "decoder_tp_scatter"]
            else:
                expected_calls = ["pcp_all_gather", "combined_reduce_scatter"]
            assert [entry[0] for entry in communication.mock_calls] == expected_calls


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


def test_packed_custom_op_keeps_prepare_outputs_inside_boundary():
    layer = SimpleNamespace(
        key_dim=4,
        value_dim=4,
        tp_size=1,
        num_v_heads=2,
        head_v_dim=2,
        _forward_core=Mock(),
    )
    mixed_qkvz = torch.empty(3, 16)
    mixed_ba = torch.empty(3, 4)
    core_attn_out = torch.empty(3, 2, 2)
    prepared_qkv = torch.empty(3, 12)
    prepared_z = torch.empty(3, 2, 2)
    prepared_b = torch.empty(3, 2)
    prepared_a = torch.empty(3, 2)
    context = SimpleNamespace(no_compile_layers={"layers.0.linear_attn": layer})

    with (
        patch("vllm_ascend.attention.gdn.get_forward_context", return_value=context),
        patch(
            "vllm_ascend.attention.gdn.fused_gdn_prepare",
            return_value=(prepared_qkv, prepared_z, prepared_b, prepared_a, core_attn_out),
        ) as prepare,
    ):
        qwen_gdn_packed_attention_core_norm_with_output(
            mixed_qkvz,
            mixed_ba,
            core_attn_out,
            "layers.0.linear_attn",
            False,
        )

    prepare.assert_called_once_with(
        mixed_qkvz,
        mixed_ba,
        12,
        2,
        2,
        core_attn_out=core_attn_out,
    )
    layer._forward_core.assert_called_once_with(
        prepared_qkv,
        prepared_b,
        prepared_a,
        core_attn_out,
        z=prepared_z,
    )


def test_fla_prefill_uses_host_metadata_with_strided_ssm_cache():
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
    for field in (
        "chunk_indices_chunk64",
        "chunk_offsets_chunk64",
        "update_chunk_offsets_chunk64",
        "final_chunk_indices_chunk64",
        "chunk_indices_large_block",
        "block_indices_cumsum",
    ):
        assert getattr(chunk_metadata, field) is None

    forward_context = ForwardContext(
        no_compile_layers={model.prefix: model},
        attn_metadata={model.prefix: metadata},
        slot_mapping={},
    )
    # Fused prefill paths are gated on bfloat16 inputs; use bf16 so the
    # request keeps dispatching to the fused FLA prefill path.
    mixed_qkv = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    core_attn_out = torch.empty(2, 1, 2)
    gating = (
        torch.zeros(1, 2, 1),
        torch.ones(1, 2, 1),
    )
    fused_op = object()

    def gather_state(state, indices, has_initial_state, **kwargs):
        assert state is model.ssm_state
        assert kwargs == {}
        assert has_initial_state.tolist() == [True]
        return state.index_select(0, indices).contiguous()

    def scatter_state(state, indices, values):
        assert state is model.ssm_state
        state.index_copy_(0, indices, values)

    def fla_prefill(**kwargs):
        assert kwargs["prebuilt_meta"] is chunk_metadata
        assert kwargs["fused_fwd"] is fused_op
        return kwargs["v"].clone(), kwargs["initial_state"] + 1

    with (
        override_forward_context(forward_context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: True),
        ),
        patch("vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=fused_op),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating", return_value=gating),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fla_gdn_prefill", side_effect=fla_prefill) as fla_mock,
        patch("vllm_ascend.attention.gdn.gather_ssm_states", side_effect=gather_state) as gather_mock,
        patch("vllm_ascend.attention.gdn.scatter_ssm_states_", side_effect=scatter_state) as scatter_mock,
        patch("vllm_ascend.attention.gdn.chunk_gated_delta_rule") as triton_fallback,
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
    fla_mock.assert_called_once()
    triton_fallback.assert_not_called()
    torch.testing.assert_close(model.ssm_state[0], torch.zeros_like(model.ssm_state[0]))
    torch.testing.assert_close(model.ssm_state[1], torch.full_like(model.ssm_state[1], 3))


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
    cpu_impl.impl(
        "qwen_gdn_attention_core_norm_with_output",
        qwen_gdn_attention_core_norm_with_output,
    )
    cpu_impl.impl(
        "qwen_gdn_packed_attention_core_norm_with_output",
        qwen_gdn_packed_attention_core_norm_with_output,
    )
    model = _GDNForwardWrapper()
    hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    output = torch.empty_like(hidden_states)
    metadata = _make_prefill_metadata()
    forward_context = ForwardContext(
        no_compile_layers={model.prefix: model},
        attn_metadata={model.prefix: metadata},
        slot_mapping={},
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

    gating = (
        torch.zeros(1, 2, 1),
        torch.zeros(1, 2, 1),
    )

    with (
        override_forward_context(forward_context),
        patch.object(torch.accelerator, "is_available", return_value=False),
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
        patch("vllm_ascend.attention.gdn.chunk_gated_delta_rule", side_effect=chunk_attention),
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
        for _ in range(2):
            compiled_output = _run_gdn_forward(compiled_model, hidden_states, output)
            torch.testing.assert_close(compiled_output, hidden_states + 1)

    assert connector.save_kv_layer.call_count == 3
    for execution, (conv_state, ssm_state) in enumerate(observed_states, start=1):
        torch.testing.assert_close(conv_state, torch.full_like(conv_state, execution))
        torch.testing.assert_close(ssm_state, torch.full_like(ssm_state, execution))


def _make_pcp_builder(
    pcp_rank: int,
    head_parallel_size: int,
    *,
    local_capacity: int = 4,
    global_capacity: int = 8,
) -> recurrent_pcp.PCPRecurrentMetadataBuilderMixin:
    builder = object.__new__(recurrent_pcp.PCPRecurrentMetadataBuilderMixin)
    builder.pcp_size = 2
    builder.pcp_rank = pcp_rank
    builder.head_parallel_size = head_parallel_size
    builder._pcp_restore_idx = torch.zeros(global_capacity, dtype=torch.long)
    builder._pcp_restore_mask = torch.zeros(global_capacity, dtype=torch.bool)
    builder._pcp_local_idx = torch.zeros(local_capacity, dtype=torch.long)
    builder._pcp_local_mask = torch.zeros(local_capacity, dtype=torch.bool)
    builder._pcp_scatter_idx = torch.zeros(global_capacity, dtype=torch.long)
    builder._pcp_scatter_mask = torch.zeros(global_capacity, dtype=torch.bool)
    builder._pcp_logical_idx = torch.arange(global_capacity, dtype=torch.long)
    builder._pcp_rank_counts = CpuGpuBuffer(2, dtype=torch.long, device="cpu", pin_memory=False)
    return builder


@pytest.mark.parametrize("tp_size", [1, 2])
def test_non_hc_sp_pcp_qwen4_gdn_scatters_pcp_and_reduces_tp(monkeypatch, tp_size):
    """Verify non-HC-SP GDN ReduceScatters over pcp_group and AllReduces only local rows over TP."""

    def masked_select(values, indices, valid):
        return torch.where(valid.reshape(-1, *([1] * (values.ndim - 1))), values.index_select(0, indices), 0)

    def packed_norm_scatter(qkvz, _ba, _out, scatter_out, indices, mask, *_):
        scatter_out.copy_(masked_select(qkvz[:, :2], indices, mask).reshape_as(scatter_out))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", masked_select)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", recurrent_pcp.pcp_gather_tokens)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)

    # Use odd local_tokens=3 (global_tokens=6, while TP=2 scatter_tokens pads to 8) to verify slicing [:num_tokens].
    gathered = torch.tensor([[1.0], [6.0], [0.0], [2.0], [3.0], [4.0]]).expand(6, 8).clone()
    restore = torch.tensor([0, 3, 4, 5, 1], dtype=torch.long)
    owners = (torch.tensor([0, 4]), torch.tensor([1, 2, 3]))
    padded_idx = torch.tensor([0, 4, 0, 1, 2, 3], dtype=torch.long)
    segments_by_rank = [
        [SimpleNamespace(rank_local_batch_slice=slice(0, 2))],
        [SimpleNamespace(rank_local_batch_slice=slice(0, 3))],
    ]

    for pcp_rank, local_indices in enumerate(owners):
        tp = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=0,
            all_reduce=Mock(side_effect=lambda value: value * tp_size),
        )
        pcp = SimpleNamespace(
            world_size=2,
            rank_in_group=pcp_rank,
            all_gather=Mock(return_value=gathered),
            all_reduce=Mock(side_effect=AssertionError("PCP GDN must not run full pcp_group.all_reduce")),
            reduce_scatter=Mock(
                side_effect=lambda value, dim, r=pcp_rank: value[r * 3 : (r + 1) * 3] * 2,
            ),
        )
        monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda pcp_g=pcp: pcp_g)

        builder = _make_pcp_builder(pcp_rank=pcp_rank, head_parallel_size=2 * tp_size, local_capacity=3)
        metadata = builder._attach_pcp(
            SimpleNamespace(),
            SimpleNamespace(
                local_num_tokens=3,
                global_batch=SimpleNamespace(num_tokens=5),
                hidden_restore_idx=restore,
                local_token_indices=local_indices,
                padded_gather_idx=padded_idx,
                segments_by_rank=segments_by_rank,
            ),
        )
        projection = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
        nn.Module.__init__(projection)
        projection.input_is_parallel = projection.return_bias = True
        projection.reduce_results = True
        projection.skip_bias_add = False
        projection.bias = None
        projection.tp_rank = pcp_rank
        projection.pcp_group = pcp
        projection.tp_group = tp
        projection.head_parallel_group = pcp
        projection.quant_method = SimpleNamespace(apply=lambda _layer, value, _bias: value)

        attention = _GDNForwardWrapper()
        del attention.in_proj_qkv
        attention.in_proj_qkvz = _Linear(8)
        attention.gqa_interleaved_layout = False
        attention.use_packed_gdn = True
        attention.out_proj = projection

        context = ForwardContext(no_compile_layers={}, attn_metadata={attention.prefix: metadata}, slot_mapping={})
        with override_forward_context(context):
            out = attention(gathered[pcp_rank * 3 : (pcp_rank + 1) * 3])
        # Active rows equal gathered[physical] * (2 * tp_size), padded slot equals 0.
        raw_vals = torch.tensor([1.0, 6.0, 0.0]) if pcp_rank == 0 else torch.tensor([2.0, 3.0, 4.0])
        torch.testing.assert_close(out, (raw_vals * (2 * tp_size))[:, None].expand(3, 2))
        pcp.reduce_scatter.assert_called_once()
        assert tp.all_reduce.call_count == int(tp_size > 1)
        if tp_size > 1:
            assert tp.all_reduce.call_args.args[0].shape == (3, 2)


def test_pcp_manager_replicated_decode_graph_padding_keeps_scatter_aligned(monkeypatch):
    """Verify _attach_pcp aligns scatter_idx/mask when replicated decode graph padding expands local_num_tokens."""
    from dataclasses import replace as dc_replace

    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu import pcp_manager as upstream_pcp_mod
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2 import pcp_manager as ascend_pcp_mod
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers

    def cpu_h2d(value, out=None, device=None):
        tensor = torch.as_tensor(value)
        if out is not None:
            out.copy_(tensor)
            return out
        return tensor.clone()

    monkeypatch.setattr(upstream_pcp_mod, "async_tensor_h2d", cpu_h2d)
    monkeypatch.setattr(ascend_pcp_mod, "async_tensor_h2d", cpu_h2d)

    block_tables = SimpleNamespace(
        cp_interleave=1,
        num_kv_cache_groups=1,
        input_block_tables=(torch.zeros((8, 4), dtype=torch.int32),),
        slot_mappings=torch.zeros((1, 16), dtype=torch.int64),
        gather_block_tables=lambda idx, n: (torch.zeros((n, 4), dtype=torch.int32),),
        compute_slot_mappings=lambda *_a, **_kw: torch.zeros((1, 8), dtype=torch.int64),
        num_blocks=SimpleNamespace(np=torch.ones((1, 8), dtype=torch.int32).numpy()),
    )
    manager = ascend_pcp_mod.AscendPCPManager(
        pcp_world_size=2,
        pcp_rank=1,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=8,
        max_num_tokens=8,
        block_tables=block_tables,
        dcp_world_size=2,
        dcp_rank=0,
    )
    global_buffers = AscendInputBuffers(max_num_reqs=8, max_num_tokens=8, device=torch.device("cpu"))
    vllm_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        speculative_config=None,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
    )
    manager.set_runner_state(vllm_cfg, SimpleNamespace(), global_buffers)

    # 2 live decode requests (1 token each), FULL_DECODE_ONLY graph padded to 4 tokens / 4 reqs.
    raw_global = AscendInputBatch.make_dummy(
        2,
        2,
        global_buffers,
        max_query_len=1,
        uniform_token_count=1,
        num_reqs_after_padding=4,
    )
    global_batch = dc_replace(raw_global, is_dummy=False, num_tokens_after_padding=4)
    local_batch = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=2, num_reqs=None),
    )
    assert local_batch.num_tokens_after_padding == 4
    ctx = manager.build_attention_context()
    assert ctx.padded_gather_idx is not None and ctx.padded_gather_idx.shape == (4,)

    builder = _make_pcp_builder(pcp_rank=1, head_parallel_size=2)
    meta = builder._attach_pcp(SimpleNamespace(), ctx)
    assert meta.pcp_scatter_idx.tolist() == [0, 1, 0, 0, 0, 1, 0, 0]
    assert meta.pcp_scatter_mask.tolist() == [True, True, False, False, True, True, False, False]
