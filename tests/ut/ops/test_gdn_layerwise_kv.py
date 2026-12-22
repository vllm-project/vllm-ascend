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
    ("tp_size", "reduce_results", "combined"),
    [(1, True, False), (2, True, False), (2, False, False), (2, False, True)],
)
def test_packed_pcp4_prefill_preserves_reduction_order(tp_size, reduce_results, combined, monkeypatch):
    logical = torch.arange(1, 65, dtype=torch.float32).view(8, 8)
    scatter = torch.tensor([0, 7, 1, 6, 2, 5, 3, 4])
    gathered = logical[scatter]
    metadata = SimpleNamespace(
        pcp_fused_permutation=True,
        pcp_restore_idx=scatter.argsort(),
        pcp_scatter_idx=scatter,
        pcp_scatter_mask=torch.ones(8, dtype=torch.bool),
    )

    def recurrence(qkvz, ba, restore):
        # The input projections remain in rank order. Recurrence must see logical rows.
        torch.testing.assert_close(qkvz, gathered)
        torch.testing.assert_close(ba[restore], logical[:, :2])
        return qkvz[restore, :2].cumsum(dim=0)

    def packed_norm(qkvz, ba, out, _prefix, _prefill, restore):
        x = recurrence(qkvz, ba, restore)
        out.copy_((x * qkvz[restore, -2:]).reshape_as(out))

    def packed_norm_scatter(qkvz, ba, _core, out, indices, mask, _prefix, _prefill, restore):
        assert mask.all()
        x = recurrence(qkvz, ba, restore)
        out.copy_((x[indices] * qkvz[:, -2:]).reshape_as(out))

    def select_local(value, size, _prefix):
        assert size == 4
        calls.append("select")
        return value[metadata.pcp_local_idx]

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_norm)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", Mock(side_effect=AssertionError))
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", select_local)
    model = _GDNForwardWrapper()
    del model.in_proj_qkv
    model.in_proj_qkvz = _Linear(8)
    model.gqa_interleaved_layout = False
    model.use_packed_gdn = True
    model.pcp_uses_dcp = False
    model.num_v_heads = model.tp_size = 4 * tp_size
    projection = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    nn.Module.__init__(projection)
    projection.input_is_parallel = projection.return_bias = True
    projection.skip_bias_add = False
    projection.bias = projection.head_parallel_group = None
    projection.reduce_results = reduce_results
    weights = torch.arange(1, 8 * tp_size + 1, dtype=logical.dtype).reshape(-1, 2)
    projection.quant_method = SimpleNamespace(apply=lambda layer, value, _bias: value * weights[layer.tp_rank])
    model.out_proj = projection
    context = ForwardContext(no_compile_layers={}, attn_metadata={model.prefix: metadata}, slot_mapping={})

    # Use the real projection on this rank and distinct reference contributions from its peers.
    def reduce_with_peers(name, parts, rank, rows=...):
        others = parts.sum(dim=0) - parts[rank]

        def reduce(value, dim=0):
            calls.append(name)
            assert dim == 0
            torch.testing.assert_close(value, parts[rank])
            return (value + others)[rows]

        return reduce

    reference = logical[:, :2].cumsum(dim=0) * logical[:, -2:]
    parts = (weights[:, None, :] * reference).reshape(tp_size, 4, 8, 2)
    physical = parts[:, :, scatter]
    for group_rank in range(4 * tp_size):
        calls = []
        # The projection shards are TP-major, but collective destinations are PCP-major.
        pcp_rank, tp_rank = divmod(group_rank, tp_size)
        rows = slice(2 * pcp_rank, 2 * pcp_rank + 2)
        metadata.pcp_local_idx = scatter[rows]
        projection.tp_rank = tp_rank * 4 + pcp_rank
        projection.pcp_group = SimpleNamespace(
            world_size=4,
            device_communicator=None,
            all_gather=Mock(return_value=gathered),
            all_reduce=reduce_with_peers("pcp", parts[tp_rank], pcp_rank),
        )
        projection.tp_group = SimpleNamespace(
            world_size=tp_size, all_reduce=reduce_with_peers("tp", parts.sum(dim=1), tp_rank)
        )
        expected_rows = rows
        if combined:
            expected_rows = slice(group_rank, group_rank + 1)
            projection.head_parallel_group = SimpleNamespace(
                world_size=4 * tp_size,
                reduce_scatter=reduce_with_peers("combined", physical.flatten(0, 1), projection.tp_rank, expected_rows),
            )
        with override_forward_context(context):
            result = model(gathered[rows])
        expected = parts.sum(dim=(0, 1)) if combined or reduce_results else parts[tp_rank].sum(dim=0)
        torch.testing.assert_close(result, expected[scatter[expected_rows]])
        projection.pcp_group.all_gather.assert_called_once()
        expected_tp = ["tp"] if reduce_results and tp_size > 1 else []
        assert calls == (["combined"] if combined else ["pcp", *expected_tp, "select"])


@pytest.mark.parametrize(
    ("rank_rows", "use_dcp", "expect_combined"),
    [
        pytest.param(([0, 2, 4], [1, 3, 5]), False, False, id="three-real-tokens-per-pcp-rank"),
        pytest.param(([0, 2, 4], [1, 3]), False, False, id="three-slots-with-pcp-padding"),
        pytest.param(([0, 2, 4, 6], [1, 3, 5]), False, True, id="four-aligned-slots"),
        pytest.param(([0, 1, 6, 7], [2, 3, 4, 5]), False, True, id="unpadded-fused-permutation"),
        pytest.param(([0, 1], [0, 1]), True, False, id="dcp-replicated-short-prefill"),
        pytest.param(([0, 1, 2, 5], [0, 1, 3, 4]), True, False, id="dcp-replicated-and-sharded"),
        pytest.param(([0, 1, 6, 7], [2, 3, 4, 5]), True, True, id="dcp-fully-sharded"),
    ],
)
@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_qwen4_decoder_scatter_matches_pcp_and_tp_token_ownership(
    rank_rows, use_dcp, expect_combined, device, monkeypatch
):
    from vllm_ascend.models.common.ops import sequence_parallel
    from vllm_ascend.models.qwen4_exp import model as qwen4

    local_tokens = max(map(len, rank_rows))
    tokens = max(map(max, rank_rows)) + 1
    owners = [torch.tensor(rows) for rows in rank_rows]
    restore = torch.empty(tokens, dtype=torch.long)
    gathered = torch.full((2 * local_tokens, 8), -99.0)
    # Rank zero is the canonical source of any replicated rows.
    for pcp_rank in (1, 0):
        indices = owners[pcp_rank]
        physical = pcp_rank * local_tokens + torch.arange(indices.numel())
        restore[indices] = physical
        gathered[physical] = (indices.float() + 1)[:, None]

    def masked_select(values, indices, valid):
        return torch.where(valid.reshape(-1, *([1] * (values.ndim - 1))), values.index_select(0, indices), 0)

    def packed_core(qkvz, _ba, out, *_):
        out.copy_(qkvz[:, :2].reshape_as(out))

    def packed_norm_scatter(qkvz, _ba, _out, scatter_out, indices, mask, _prefix, _prefill, restore_idx=None):
        if restore_idx is not None:
            qkvz = qkvz[restore_idx]
        scatter_out.copy_(masked_select(qkvz[:, :2], indices, mask).reshape_as(scatter_out))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", masked_select)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", recurrent_pcp.pcp_gather_tokens)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_core)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_norm_scatter)
    monkeypatch.setattr(qwen4, "get_ascend_device_type", lambda: device)
    monkeypatch.setattr(qwen4.upstream_model, "sp_reduce_scatter", qwen4._qwen4_exp_sp_reduce_scatter)
    monkeypatch.setattr(sequence_parallel, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.ops.vllm, "ascend_sp_reduce_scatter_impl", sequence_parallel._ascend_sp_reduce_scatter_impl
    )
    shard_size = (local_tokens + 1) // 2
    for pcp_rank in (1, 0):
        indices = owners[pcp_rank]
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
        metadata.num_actual_tokens = tokens
        metadata.pcp_fused_permutation = not use_dcp and expect_combined and tokens == gathered.shape[0]
        expected_local = torch.zeros(2 * shard_size, 2)
        expected_local[: indices.numel()] = (4 * (indices.float() + 1))[:, None]
        for tp_rank in range(2):
            group_rank = pcp_rank * 2 + tp_rank
            pcp = SimpleNamespace(
                world_size=2,
                device_communicator=None,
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
            attention.pcp_uses_dcp = use_dcp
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
            if expect_combined:
                expected_calls = ["pcp_all_gather", "combined_reduce_scatter"]
            else:
                expected_calls = ["pcp_all_gather", "pcp_all_reduce", "pcp_select", "decoder_tp_scatter"]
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


@pytest.mark.parametrize("restore_idx", [None, torch.tensor([0, 2, 1])])
def test_packed_custom_op_keeps_prepare_outputs_inside_boundary(restore_idx):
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
            restore_idx,
        )

    prepare.assert_called_once_with(
        mixed_qkvz,
        mixed_ba,
        12,
        2,
        2,
        core_attn_out=core_attn_out,
        restore_idx=restore_idx,
    )
    layer._forward_core.assert_called_once_with(
        prepared_qkv,
        prepared_b,
        prepared_a,
        core_attn_out,
        z=prepared_z,
        restore_idx=restore_idx,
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
