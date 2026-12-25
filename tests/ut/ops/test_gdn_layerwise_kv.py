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

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _can_prequant_pcp_gdn_projections,
    _pack_conv_weights,
    initialize_packed_conv_weight,
    qwen_gdn_attention_core_norm_with_output,
    qwen_gdn_packed_attention_core_norm_scatter_with_output,
    qwen_gdn_packed_attention_core_norm_with_output,
)
from vllm_ascend.attention.gdn_attn_builder import (
    GDNCausalConv1dMetadata,
    GDNPrefillMetadata,
    _build_non_spec_chunked_prefill_metadata,
)
from vllm_ascend.device.hardware import AscendDeviceType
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
    monkeypatch.setattr(qwen4, "get_ascend_device_type", lambda: AscendDeviceType.A2)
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
    model.out_proj.reduce_results = True  # The decoder has HC sequence parallelism disabled.
    model.out_proj.can_reduce_scatter_rows = Mock(return_value=True)
    metadata = SimpleNamespace(pcp_scatter_idx=torch.arange(4), pcp_scatter_mask=torch.ones(4, dtype=torch.bool))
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
    model.out_proj.can_reduce_scatter_rows.assert_not_called()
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

    def packed_core(qkvz, _ba, out, _prefix, _is_prefill, restore_idx=None):
        logical = qkvz[:, :2].index_select(0, restore_idx) if restore_idx is not None else qkvz[:, :2]
        out.copy_(logical.reshape_as(out))

    def packed_norm_scatter(qkvz, _ba, _out, scatter_out, indices, mask, _prefix, _is_prefill, restore_idx=None):
        logical = qkvz[:, :2].index_select(0, restore_idx) if restore_idx is not None else qkvz[:, :2]
        scatter_out.copy_(masked_select(logical, indices, mask).reshape_as(scatter_out))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", masked_select)
    pcp_gather = Mock(wraps=recurrent_pcp.pcp_gather_tokens)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", pcp_gather)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_core)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)
    monkeypatch.setattr(qwen4, "get_ascend_device_type", lambda: device)
    monkeypatch.setattr(qwen4.upstream_model, "sp_reduce_scatter", qwen4._qwen4_exp_sp_reduce_scatter)
    monkeypatch.setattr(sequence_parallel, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.ops.vllm, "ascend_sp_reduce_scatter_impl", sequence_parallel._ascend_sp_reduce_scatter_impl
    )
    shard_size = (local_tokens + 1) // 2
    for pcp_rank, indices in enumerate(owners):
        builder = SimpleNamespace(
            pcp_size=2,
            pcp_rank=pcp_rank,
            head_parallel_size=4,
            _pcp_restore_idx=torch.zeros(8, dtype=torch.long),
            _pcp_restore_mask=torch.zeros(8, dtype=torch.bool),
            _pcp_local_idx=torch.zeros(4, dtype=torch.long),
            _pcp_local_mask=torch.zeros(4, dtype=torch.bool),
            _pcp_scatter_idx=torch.zeros(8, dtype=torch.long),
            _pcp_scatter_mask=torch.zeros(8, dtype=torch.bool),
            _pcp_logical_idx=torch.arange(8),
        )
        metadata = recurrent_pcp.PCPRecurrentMetadataBuilderMixin._attach_pcp(
            builder,
            SimpleNamespace(),
            SimpleNamespace(
                local_num_tokens=local_tokens,
                global_batch=SimpleNamespace(num_tokens=tokens),
                hidden_restore_idx=restore,
                local_token_indices=indices,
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
                reduce_scatter=Mock(
                    side_effect=lambda value, dim, rank=pcp_rank: (
                        value[rank * local_tokens : (rank + 1) * local_tokens] * 2
                    )
                ),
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
            communication.attach_mock(pcp.reduce_scatter, "pcp_reduce_scatter")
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
                expected_calls = ["pcp_all_gather", "pcp_reduce_scatter", "decoder_tp_scatter"]
            else:
                expected_calls = ["pcp_all_gather", "combined_reduce_scatter"]
            assert [entry[0] for entry in communication.mock_calls] == expected_calls
            pcp_gather.assert_not_called()


def _make_pcp_builder(pcp_rank=0, head_parallel_size=2):
    builder = recurrent_pcp.PCPRecurrentMetadataBuilderMixin.__new__(recurrent_pcp.PCPRecurrentMetadataBuilderMixin)
    builder.pcp_size = 2
    builder.pcp_rank = pcp_rank
    builder.head_parallel_size = head_parallel_size
    builder._pcp_restore_idx = torch.zeros(8, dtype=torch.long)
    builder._pcp_restore_mask = torch.zeros(8, dtype=torch.bool)
    builder._pcp_local_idx = torch.zeros(4, dtype=torch.long)
    builder._pcp_local_mask = torch.zeros(4, dtype=torch.bool)
    builder._pcp_scatter_idx = torch.zeros(8, dtype=torch.long)
    builder._pcp_scatter_mask = torch.zeros(8, dtype=torch.bool)
    builder._pcp_logical_idx = torch.arange(8)
    return builder


def _make_pcp_packed_attention(pcp, tp, *, reduce_results=True, tp_rank=0, in_proj_qkvz=None, in_proj_ba=None):
    proj = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    nn.Module.__init__(proj)
    proj.input_is_parallel = proj.return_bias = True
    proj.reduce_results = reduce_results
    proj.skip_bias_add = False
    proj.bias = None
    proj.tp_rank = tp_rank
    proj.pcp_group = pcp
    proj.tp_group = tp
    proj.head_parallel_group = None
    proj.quant_method = SimpleNamespace(apply=lambda _layer, value, _bias: value)
    attn = _GDNForwardWrapper()
    del attn.in_proj_qkv
    attn.in_proj_qkvz = in_proj_qkvz if in_proj_qkvz is not None else _Linear(8)
    if in_proj_ba is not None:
        attn.in_proj_ba = in_proj_ba
    attn.gqa_interleaved_layout = False
    attn.use_packed_gdn = True
    attn.out_proj = proj
    return attn


@pytest.mark.parametrize(
    ("tp_size", "reduce_results", "has_unique_rows", "expected_calls"),
    [
        pytest.param(1, True, True, ["pcp_all_gather", "pcp_reduce_scatter"], id="tp1-pure-pcp-scatter"),
        pytest.param(
            2, True, True, ["pcp_all_gather", "pcp_reduce_scatter", "tp_all_reduce"], id="tp2-non-sp-pcp-scatter"
        ),
        pytest.param(
            2, False, False, ["pcp_all_gather", "pcp_all_reduce", "pcp_select"], id="replicated-rows-fallback"
        ),
    ],
)
def test_pcp_only_reduce_scatter_covers_tp1_non_sp_and_replicated_fallback(
    tp_size, reduce_results, has_unique_rows, expected_calls, monkeypatch
):
    local_tokens, pcp_rank = 3, 1
    owners = (torch.tensor([0, 2, 4]), torch.tensor([1, 3]))
    restore = torch.tensor([0, 3, 1, 4, 2], dtype=torch.long)
    gathered = torch.full((6, 8), -99.0)
    for rank, idx in enumerate(owners):
        gathered[rank * local_tokens : rank * local_tokens + idx.numel()] = (idx.float() + 1)[:, None]

    def masked_select(values, indices, valid):
        return torch.where(valid.reshape(-1, *([1] * (values.ndim - 1))), values.index_select(0, indices), 0)

    def packed_core(qkvz, _ba, out, _prefix, _is_prefill, restore_idx=None):
        assert restore_idx is not None
        out.copy_(qkvz[:, :2].index_select(0, restore_idx).reshape_as(out))

    def packed_norm_scatter(qkvz, _ba, _out, scatter_out, indices, mask, _prefix, _is_prefill, restore_idx=None):
        assert restore_idx is not None and indices.numel() == 6
        scatter_out.copy_(
            masked_select(qkvz[:, :2].index_select(0, restore_idx), indices, mask).reshape_as(scatter_out)
        )

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", masked_select)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_core)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)

    indices = owners[pcp_rank]
    metadata = _make_pcp_builder(pcp_rank, 2 * tp_size)._attach_pcp(
        SimpleNamespace(),
        SimpleNamespace(
            local_num_tokens=local_tokens,
            global_batch=SimpleNamespace(num_tokens=5),
            hidden_restore_idx=restore,
            local_token_indices=indices,
        ),
    )
    metadata.pcp_has_unique_rows = has_unique_rows

    pcp = SimpleNamespace(
        world_size=2,
        all_gather=Mock(return_value=gathered),
        all_reduce=Mock(side_effect=lambda v: v * 2),
        reduce_scatter=Mock(side_effect=lambda v, dim: v[pcp_rank * local_tokens : (pcp_rank + 1) * local_tokens] * 2),
    )
    tp = SimpleNamespace(world_size=tp_size, all_reduce=Mock(side_effect=lambda v: v * 3))
    pcp_select = Mock(wraps=recurrent_pcp.pcp_scatter_tokens)
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", pcp_select)

    comm = Mock()
    for name, fn in (
        ("pcp_all_gather", pcp.all_gather),
        ("pcp_all_reduce", pcp.all_reduce),
        ("pcp_reduce_scatter", pcp.reduce_scatter),
        ("tp_all_reduce", tp.all_reduce),
        ("pcp_select", pcp_select),
    ):
        comm.attach_mock(fn, name)

    attn = _make_pcp_packed_attention(pcp, tp, reduce_results=reduce_results, tp_rank=pcp_rank)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={attn.prefix: metadata}, slot_mapping={})
    with override_forward_context(ctx):
        result = attn(gathered[pcp_rank * local_tokens : (pcp_rank + 1) * local_tokens])

    assert [c[0] for c in comm.mock_calls] == expected_calls
    if tp_size == 2 and reduce_results:
        assert tp.all_reduce.call_args.args[0].shape == (local_tokens, 2)
    scale = 6.0 if (tp_size == 2 and reduce_results) else 2.0
    expected = torch.zeros(local_tokens, 2)
    expected[: indices.numel()] = (scale * (indices.float() + 1))[:, None]
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    ("segments", "is_dummy", "local_to_global", "num_tokens", "expected_unique"),
    [
        ([[SimpleNamespace(num_tokens=2)], [SimpleNamespace(num_tokens=2)]], False, None, 4, True),
        ([[SimpleNamespace(num_tokens=2)], [SimpleNamespace(num_tokens=2)]], False, None, 2, False),
        (None, True, None, 4, True),
        (None, True, (0, 1), 2, False),
    ],
)
def test_pcp_attach_marks_replicated_and_dummy_row_uniqueness(
    segments, is_dummy, local_to_global, num_tokens, expected_unique
):
    metadata = _make_pcp_builder()._attach_pcp(
        SimpleNamespace(),
        SimpleNamespace(
            local_num_tokens=2,
            global_batch=SimpleNamespace(num_tokens=num_tokens, is_dummy=is_dummy),
            hidden_restore_idx=torch.arange(num_tokens, dtype=torch.long),
            local_token_indices=None if is_dummy else torch.arange(2, dtype=torch.long),
            segments_by_rank=segments,
            local_to_global_req_indices=local_to_global,
        ),
    )
    assert metadata.pcp_has_unique_rows is expected_unique


def test_pcp_prequant_all_gather_shares_prepared_input(monkeypatch):
    from vllm_ascend.attention.gdn import _prequant_pcp_all_gather
    from vllm_ascend.ops.head_parallel import HeadParallelColumnLinear
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    def make_proj(scheme, out_dim):
        proj = HeadParallelColumnLinear.__new__(HeadParallelColumnLinear)
        nn.Module.__init__(proj)
        proj.gather_output = proj.skip_bias_add = False
        proj.bias = proj.custom_op = None
        proj.return_bias = True
        proj.quant_method = AscendLinearMethod(scheme)
        proj._out_dim = out_dim
        return proj

    int8_qkvz, int8_ba = AscendW8A8DynamicLinearMethod(), AscendW8A8DynamicLinearMethod()
    seen_inputs: list[PreparedLinearInput] = []

    def apply_proj(layer, x, _bias, _tp_rank=0):
        assert isinstance(x, PreparedLinearInput)
        seen_inputs.append(x)
        return x.quantized[:, : layer._out_dim].to(x.output_dtype)

    monkeypatch.setattr(
        int8_qkvz,
        "prepare_input_for_overlap",
        Mock(side_effect=lambda _l, x: PreparedLinearInput(x.to(torch.int8), torch.ones(x.shape[0]), x.dtype)),
    )
    monkeypatch.setattr(int8_qkvz, "apply", apply_proj)
    monkeypatch.setattr(int8_ba, "apply", apply_proj)
    qkvz, ba = make_proj(int8_qkvz, 8), make_proj(int8_ba, 2)
    local_hidden = torch.ones((2, 8), dtype=torch.bfloat16)

    mx_a = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    mx_b = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    mx_a.group_size = mx_b.group_size = 32
    mx_a.dynamic_mx_quant_scale_alg = mx_b.dynamic_mx_quant_scale_alg = 0
    mx_qkvz, mx_ba = make_proj(mx_a, 8), make_proj(mx_b, 2)
    assert _can_prequant_pcp_gdn_projections(qkvz, ba, local_hidden)
    assert _can_prequant_pcp_gdn_projections(mx_qkvz, mx_ba, local_hidden)
    assert not _can_prequant_pcp_gdn_projections(qkvz, mx_ba, local_hidden)
    mx_qkvz.mxfp8_tp_padding = (0, 16)
    assert not _can_prequant_pcp_gdn_projections(mx_qkvz, mx_ba, local_hidden)
    del mx_qkvz.mxfp8_tp_padding

    # FP8 byte-view AllGather uses uint8 transport and restores float8_e4m3fn.
    gathered_dtypes: list[torch.dtype] = []

    def gather_fp8(tensor, dim=0):
        gathered_dtypes.append(tensor.dtype)
        return torch.cat([tensor, tensor], dim=dim)

    monkeypatch.setattr(
        mx_a,
        "prepare_input_for_overlap",
        lambda _l, x: PreparedLinearInput(
            x.to(torch.float8_e4m3fn), torch.ones((x.shape[0], 1), dtype=torch.uint8), x.dtype
        ),
    )
    mx_packet = _prequant_pcp_all_gather(mx_qkvz, local_hidden, SimpleNamespace(world_size=2, all_gather=gather_fp8))
    assert mx_packet is not None and gathered_dtypes == [torch.uint8, torch.uint8]
    assert mx_packet.quantized.dtype == torch.float8_e4m3fn and mx_packet.quantized.shape == (4, 8)

    pcp = SimpleNamespace(
        world_size=2,
        all_gather=Mock(side_effect=lambda t, dim=0: torch.cat([t, t], dim=0)),
        reduce_scatter=Mock(side_effect=lambda t, dim=0: t[:2]),
    )
    attn = _make_pcp_packed_attention(pcp, SimpleNamespace(world_size=1), in_proj_qkvz=qkvz, in_proj_ba=ba)
    metadata = SimpleNamespace(
        pcp_restore_idx=torch.tensor([0, 2, 1, 3], dtype=torch.int64),
        pcp_local_idx=torch.tensor([0, 2], dtype=torch.int64),
        pcp_scatter_idx=torch.tensor([0, 2, 1, 3], dtype=torch.int64),
        pcp_scatter_mask=torch.ones(4, dtype=torch.bool),
        pcp_has_unique_rows=True,
    )

    def check_bf16_scatter(qkvz_in, _ba_in, core_out, scatter_out, *_args):
        assert core_out.dtype == torch.bfloat16 and scatter_out.dtype == torch.bfloat16
        scatter_out.copy_(qkvz_in[:, :2].reshape_as(scatter_out))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", check_bf16_scatter)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={attn.prefix: metadata}, slot_mapping={})
    with override_forward_context(ctx):
        out = attn(local_hidden)

    int8_qkvz.prepare_input_for_overlap.assert_called_once()
    assert len(seen_inputs) == 2 and seen_inputs[0] is seen_inputs[1] and seen_inputs[0].quantized.shape == (4, 8)
    assert out.dtype == torch.bfloat16 and out.shape == (2, 2)


@pytest.mark.parametrize("has_unique_rows", [True, False])
def test_compiled_dynamic_pcp_scatter_dispatches_at_runtime(has_unique_rows, monkeypatch):
    pcp = SimpleNamespace(
        world_size=2,
        all_gather=Mock(side_effect=lambda t, dim=0: torch.cat([t, t], dim=0)),
        reduce_scatter=Mock(side_effect=lambda t, dim=0: t[:2] * 2),
        all_reduce=Mock(side_effect=lambda t: t * 2),
    )
    tp = SimpleNamespace(world_size=1)
    attn = _make_pcp_packed_attention(pcp, tp)
    metadata = SimpleNamespace(
        pcp_restore_idx=torch.tensor([0, 2, 1, 3], dtype=torch.int64),
        pcp_local_idx=torch.tensor([0, 2], dtype=torch.int64),
        pcp_local_mask=torch.ones(2, dtype=torch.bool),
        pcp_scatter_idx=torch.tensor([0, 2, 1, 3], dtype=torch.int64),
        pcp_scatter_mask=torch.ones(4, dtype=torch.bool),
        pcp_has_unique_rows=has_unique_rows,
    )
    # Tracing with attn_metadata=None selects dynamic PCP restore + reduce-scatter custom ops.
    core_mock = Mock()
    rs_mock = Mock(side_effect=lambda t, pcp_size, name: t[: t.shape[0] // pcp_size])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", core_mock)
    monkeypatch.setattr(torch.ops.vllm, "pcp_reduce_scatter_or_select", rs_mock)
    with override_forward_context(
        ForwardContext(no_compile_layers={attn.prefix: attn}, attn_metadata=None, slot_mapping={})
    ):
        out = attn(torch.ones(2, 8))
    assert out.shape == (2, 2)
    assert core_mock.call_args.args[-3:] == (None, True, True)
    rs_mock.assert_called_once()

    # Runtime pcp_reduce_scatter_or_select uses ReduceScatter for unique rows and AllReduce+select otherwise.
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", lambda v, idx, _m: v.index_select(0, idx))
    ctx = ForwardContext(no_compile_layers={attn.prefix: attn}, attn_metadata={attn.prefix: metadata}, slot_mapping={})
    with override_forward_context(ctx):
        res = recurrent_pcp.pcp_reduce_scatter_or_select(torch.arange(8.0).reshape(4, 2), 2, attn.prefix)
    assert res.shape == (2, 2)
    if has_unique_rows:
        pcp.reduce_scatter.assert_called_once()
        pcp.all_reduce.assert_not_called()
    else:
        pcp.all_reduce.assert_called_once()
        pcp.reduce_scatter.assert_not_called()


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


@pytest.mark.parametrize("scatter", [False, True])
def test_packed_custom_op_forwards_restore_idx_and_full_rank_ordered_z(scatter):
    layer = SimpleNamespace(key_dim=4, value_dim=4, tp_size=1, num_v_heads=2, head_v_dim=2, _forward_core=Mock())
    mixed_qkvz, mixed_ba, core_attn_out = torch.empty(4, 16), torch.empty(4, 4), torch.empty(4, 2, 2)
    scatter_out, scatter_idx, scatter_mask = (
        torch.empty(4, 2, 2),
        torch.tensor([0, 1, 2, 0], dtype=torch.int64),
        torch.tensor([True, True, True, False]),
    )
    restore_idx = torch.tensor([0, 2, 1, 0], dtype=torch.int64)
    prepared = (torch.empty(4, 12), torch.empty(4, 2, 2), torch.empty(4, 2), torch.empty(4, 2), core_attn_out)
    ctx = SimpleNamespace(no_compile_layers={"layers.0.linear_attn": layer})

    with (
        patch("vllm_ascend.attention.gdn.get_forward_context", return_value=ctx),
        patch("vllm_ascend.attention.gdn.fused_gdn_prepare", return_value=prepared) as prepare,
    ):
        if scatter:
            qwen_gdn_packed_attention_core_norm_scatter_with_output(
                mixed_qkvz,
                mixed_ba,
                core_attn_out,
                scatter_out,
                scatter_idx,
                scatter_mask,
                "layers.0.linear_attn",
                False,
                restore_idx,
            )
        else:
            qwen_gdn_packed_attention_core_norm_with_output(
                mixed_qkvz, mixed_ba, core_attn_out, "layers.0.linear_attn", False, restore_idx
            )

    prepare.assert_called_once_with(
        mixed_qkvz, mixed_ba, 12, 2, 2, core_attn_out=core_attn_out, restore_idx=restore_idx
    )
    extra = (
        dict(norm_scatter_out=scatter_out, norm_scatter_idx=scatter_idx, norm_scatter_mask=scatter_mask)
        if scatter
        else {}
    )
    layer._forward_core.assert_called_once_with(
        prepared[0], prepared[2], prepared[3], core_attn_out, z=prepared[1], restore_idx=restore_idx, **extra
    )


@pytest.mark.parametrize("scatter", [False, True])
def test_forward_core_passes_untruncated_rank_ordered_z_when_padded(scatter):
    model = _GDNForwardWrapper()
    model.norm.weight = torch.ones(2)
    model.norm.eps = 1e-6
    model.norm.activation = "swish"
    metadata = _make_prefill_metadata()
    metadata.num_actual_tokens = 2
    forward_context = ForwardContext(
        no_compile_layers={model.prefix: model},
        attn_metadata={model.prefix: metadata},
        slot_mapping={},
    )
    # Logical row 1 lives at physical row 3 (>= num_actual_tokens=2), so slicing
    # z[:num_actual_tokens] would drop the gate for logical row 1.
    restore_idx = torch.tensor([0, 3, 0, 0], dtype=torch.int64)
    z = torch.arange(8, dtype=torch.float32).reshape(4, 1, 2)
    mixed_qkv = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    core_attn_out = torch.zeros(4, 1, 2)
    scatter_out = torch.zeros(4, 1, 2) if scatter else None
    scatter_idx = torch.tensor([0, 0, 0, 1], dtype=torch.int64) if scatter else None
    scatter_mask = torch.tensor([True, False, False, True]) if scatter else None
    gating = (torch.zeros(1, 2, 1), torch.ones(1, 2, 1))
    norm_scatter_mock = Mock()

    with (
        override_forward_context(forward_context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: False),
        ),
        patch.object(AscendGatedDeltaNetAttention, "_probe_fused_chunk", return_value=False),
        patch("vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating", return_value=gating),
        patch("vllm_ascend.attention.gdn.clear_ssm_states"),
        patch(
            "vllm_ascend.attention.gdn.chunk_gated_delta_rule",
            side_effect=lambda **kwargs: (kwargs["v"].clone(), kwargs["initial_state"]),
        ),
        patch("vllm_ascend.attention.gdn.causal_conv1d_fn", side_effect=lambda x, *a, **k: x.clone()),
        patch("vllm_ascend.attention.gdn.gdn_layer_norm_scatter_npu", norm_scatter_mock),
        patch("vllm_ascend.attention.gdn.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        AscendGatedDeltaNetAttention._forward_core(
            model,
            mixed_qkv,
            torch.zeros(4, 1),
            torch.zeros(4, 1),
            core_attn_out,
            z=z,
            norm_scatter_out=scatter_out,
            norm_scatter_idx=scatter_idx,
            norm_scatter_mask=scatter_mask,
            restore_idx=restore_idx,
        )

    norm_scatter_mock.assert_called_once()
    call_args = norm_scatter_mock.call_args
    assert call_args.args[1] is z
    if scatter:
        assert call_args.args[4] is scatter_idx
        assert call_args.args[5] is scatter_mask
        assert call_args.kwargs["out"] is scatter_out
        assert call_args.kwargs["restore_idx"] is restore_idx
    else:
        assert call_args.args[4] is None
        assert call_args.args[5] is None
        assert call_args.kwargs["out"].shape == (2, 1, 2)
        torch.testing.assert_close(call_args.kwargs["restore_idx"], torch.tensor([0, 3], dtype=torch.int64))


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
