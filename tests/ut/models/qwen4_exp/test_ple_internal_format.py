# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import MambaSpec

from tests.ut.ops.test_gdn_attn_builder import BatchSpec, _make_vllm_config, create_common_attn_metadata
from tests.ut.worker.test_pcp_manager_v2 import (
    _cpu_block_tables,
    _make_factory_pcp_manager,
    _make_pcp_config,
    _make_policy_batch,
    _mock_async_copy_to_cpu,
    _partition_batch,
)
from vllm_ascend.models.qwen4_exp import ple


def test_compact_prefill_output_matches_dense_reference() -> None:
    torch.manual_seed(0)
    source = torch.randn(3, 5, 4)
    conv_output = source.clone()
    q_starts = torch.tensor([0, 2, 5, 6], dtype=torch.int64)
    positions = torch.arange(6, dtype=torch.int64)
    req_indices = torch.searchsorted(q_starts[1:], positions, right=True)
    col_indices = positions - q_starts[req_indices]
    valid_state = torch.tensor([True, False, True])

    dense = F.silu(source).transpose(1, 2).contiguous()
    valid_tokens = torch.arange(4).view(1, 4) < torch.tensor([2, 3, 1]).view(3, 1)
    dense.masked_fill_(~(valid_tokens & valid_state.view(3, 1)).unsqueeze(-1), 0)
    expected = dense[req_indices, col_indices]
    output = torch.empty(6, 5)

    output.zero_()
    storage = conv_output.untyped_storage().data_ptr()
    for request_start in range(0, 3, 2):
        ple._accumulate_compact_prefill_output(
            conv_output[request_start : request_start + 2],
            output,
            req_indices,
            col_indices,
            valid_state,
            request_start,
        )

    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(conv_output, F.silu(source))
    assert conv_output.untyped_storage().data_ptr() == storage


def test_compact_prefill_path_bounds_convolution_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(2)
    num_prefills = 9
    hidden_size = 4
    query_len = 3
    num_prefill_tokens = num_prefills * query_len
    metadata = SimpleNamespace(
        query_start_loc_p=torch.arange(
            0,
            num_prefill_tokens + 1,
            query_len,
            dtype=torch.int32,
        ),
        non_spec_query_start_loc=torch.arange(
            0,
            num_prefill_tokens + 1,
            query_len,
            dtype=torch.int32,
        ),
        has_initial_states_p=torch.ones(num_prefills, dtype=torch.bool),
        max_prefill_query_len=query_len,
    )
    layer = SimpleNamespace(conv_state_len=9, short_conv_dilation=3)
    x_p = torch.randn(num_prefill_tokens, hidden_size)
    conv_weights = torch.randn(hidden_size, 4)
    conv_state = torch.randn(num_prefills, hidden_size, layer.conv_state_len)
    state_indices = torch.arange(num_prefills, dtype=torch.int32)
    batch_sizes: list[int] = []
    conv1d = F.conv1d

    def record_batch_size(*args: object, **kwargs: object) -> torch.Tensor:
        assert isinstance(args[0], torch.Tensor)
        batch_sizes.append(args[0].shape[0])
        return conv1d(*args, **kwargs)

    monkeypatch.setattr(ple.F, "conv1d", record_batch_size)
    ple._short_conv_dilated_prefill_batched(
        layer,
        x_p,
        metadata,
        conv_state,
        conv_weights,
        state_indices,
        num_prefills,
        0,
        num_prefill_tokens,
    )

    assert batch_sizes == [4, 4, 1]


def test_set_internal_format_prefers_high_level_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(allow_internal_format=True)
    low_level_calls: list[dict] = []
    monkeypatch.setattr(ple, "torch", SimpleNamespace(npu=SimpleNamespace(config=config)))
    monkeypatch.setattr(ple, "torch_npu", SimpleNamespace(_C=SimpleNamespace(_npu_setOption=low_level_calls.append)))

    ple._set_allow_internal_format(False)

    assert config.allow_internal_format is False
    assert low_level_calls == []


def test_set_internal_format_falls_back_to_low_level_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # torch_npu 2.10 (910B): torch.npu.config exists but carries no attribute.
    low_level_calls: list[dict] = []
    monkeypatch.setattr(ple, "torch", SimpleNamespace(npu=SimpleNamespace(config=SimpleNamespace())))
    monkeypatch.setattr(ple, "torch_npu", SimpleNamespace(_C=SimpleNamespace(_npu_setOption=low_level_calls.append)))

    ple._set_allow_internal_format(False)

    assert low_level_calls == [{"ALLOW_INTERNAL_FORMAT": "disable"}]


def test_set_internal_format_without_any_api_only_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ple, "torch", SimpleNamespace(npu=SimpleNamespace()))
    monkeypatch.setattr(ple, "torch_npu", SimpleNamespace(_C=SimpleNamespace()))

    ple._set_allow_internal_format(False)  # must not raise


@dataclass
class _DummyPLEMetadata:
    checkpoint: object | None = None
    non_spec_query_start_loc: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None


def _install_ple_forward_context(monkeypatch: pytest.MonkeyPatch, attn_metadata: object) -> object:
    import vllm.forward_context as forward_context_module
    import vllm.model_executor.layers.mamba.mamba_utils as mamba_utils
    import vllm.v1.attention.backends.short_conv_attn as short_conv_attn

    monkeypatch.setattr(short_conv_attn, "PleShortConvAttentionMetadata", _DummyPLEMetadata)
    monkeypatch.setattr(
        forward_context_module,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=attn_metadata),
    )
    return mamba_utils


def _make_ple_layer(state: torch.Tensor, dispatch: object) -> SimpleNamespace:
    return SimpleNamespace(
        prefix="layers.1.ple",
        kv_cache=[state],
        conv_state_len=9,
        num_spec_tokens=3,
        conv1d=SimpleNamespace(weight=torch.randn(4, 1, 4)),
        _short_conv_dilated_dispatch=dispatch,
    )


def _ple_pcp_batches(monkeypatch, layer, lengths, pcp, dcp=1):
    device = torch.device("cpu")
    config = _make_pcp_config(CUDAGraphMode.NONE)
    config.parallel_config.prefill_context_parallel_size = pcp
    config.parallel_config.decode_context_parallel_size = dcp
    batch = _make_policy_batch(lengths, [n > 1 for n in lengths])
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _mock_async_copy_to_cpu)
    cfg = _make_vllm_config(num_speculative_tokens=3)
    cfg.cache_config.replayssm_buffer_len = 0
    cfg.parallel_config = config.parallel_config
    cfg.compilation_config.static_forward_context[layer.prefix] = layer
    spec = MambaSpec(block_size=16, shapes=((12, 4),), dtypes=(torch.float32,))
    seq_lens = [n + (10 if i != 1 else 0) for i, n in enumerate(lengths)]
    common = create_common_attn_metadata(BatchSpec(seq_lens, lengths), 16, device)
    common.block_table_tensor[:, 0] = torch.tensor([2, 1, 3, 0][: len(lengths)])
    for rank in range(pcp):
        manager = _make_factory_pcp_manager(
            config, rank, batch_capacity=batch.num_tokens, block_tables=_cpu_block_tables(capacity=batch.num_tokens)
        )
        _partition_batch(manager, batch)
        common.pcp_context = manager.build_attention_context()
        group = SimpleNamespace(rank_in_group=rank)
        monkeypatch.setattr("vllm_ascend.ops.recurrent_pcp.get_pcp_group", Mock(return_value=group))
        builder = ple.AscendPCPPLEMetadataBuilder(spec, [layer.prefix], cfg, device)
        yield common.pcp_context, builder.build(0, common)


@pytest.mark.parametrize("dcp", [1, 2])
def test_pcp_prefill_matches_global_convolution(monkeypatch, dcp):
    torch.manual_seed(0)
    # Long dual chunks, short new and resumed requests, and a null block.
    lengths = [97, 7, 5, 4]
    state = torch.randn(4, 12, 4)
    layer: SimpleNamespace = _make_ple_layer(
        state.clone(), lambda **kw: ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch(layer, **kw)
    )
    layer.short_conv_dilation = 3
    inputs = torch.randn(sum(lengths), 4)
    writebacks = []

    def prefill(inputs, residual, conv_state, conv_weights, state_indices, outer_residual, **kwargs):
        # Fusing the residuals in the kernel changes BF16 rounding.
        assert outer_residual is None
        write_back = kwargs.get("write_back", True)
        writebacks.append(write_back)
        for i, slot in enumerate(state_indices):
            if slot == ple.NULL_BLOCK_ID:
                continue
            start, end = kwargs["query_start_loc"][i : i + 2]
            history = conv_state[slot, :9] if kwargs["has_initial_states"][i] else inputs.new_zeros(9, 4)
            x = torch.cat((history, inputs[start:end]))
            y = F.conv1d(x.T.unsqueeze(0), conv_weights[:, None], groups=4, dilation=kwargs["dilation"])
            # CPU SiLU can round differently for different segment lengths in FP32.
            residual[start:end].copy_(F.silu(y.squeeze(0).T.double()))
            if write_back:
                conv_state[slot, :9] = x[-9:]

    monkeypatch.setattr("vllm.models.qwen4_exp.amd.ple_layer.ple_conv", ple._ple_conv_ascend)
    monkeypatch.setattr(ple, "ple_conv_prefill", prefill)
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", Mock())
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr("vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", lambda: False)
    forward = SimpleNamespace(attn_metadata={})
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: forward)
    wrapped = ple._wrap_ple_short_conv(Mock())
    batches = list(_ple_pcp_batches(monkeypatch, layer, lengths, 2, dcp))
    # Run the upstream dispatcher once on the original, unpartitioned batch.
    expected = torch.zeros_like(inputs)
    expected_state = state.clone()
    ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch(
        layer, inputs, expected, None, batches[0][1], expected_state, layer.conv1d.weight[:, 0]
    )
    local_inputs, sends = [], []
    for context, metadata in batches:
        local = inputs.new_full((context.local_num_tokens, 4), float("nan"))
        local[: context.local_token_indices.numel()] = inputs[context.local_token_indices]
        local_inputs.append(local)
        sends.append(local[metadata.pcp_send_rows])
    assert len({len(s) for s in sends}) == 1
    assert len(sends[0]) < len(local_inputs[0])
    group = Mock()
    group.all_gather.return_value = torch.cat(sends)
    monkeypatch.setattr(ple, "get_pcp_group", lambda: group)
    for (context, metadata), local, send in zip(batches, local_inputs, sends, strict=True):
        layer.kv_cache[0].copy_(state)
        forward.attn_metadata[layer.prefix] = metadata
        output, outer = torch.randn_like(local), torch.randn_like(local)
        reference = output.clone()
        ids = context.local_token_indices
        reference[: ids.numel()] += expected[ids]
        wrapped(layer, local, output, outer)
        torch.testing.assert_close(group.all_gather.call_args.args[0], send, equal_nan=True)
        torch.testing.assert_close(output, reference + outer, rtol=0, atol=0)
        torch.testing.assert_close(layer.kv_cache[0], expected_state, rtol=0, atol=0)
    assert group.all_gather.call_count == 2
    assert writebacks == [True, False, False]  # Global reference, then the two local ranks.


# [5, 49] needs 45 window rows on rank 0 and 54 on rank 1. Both must fall back.
# With [127, 5], the largest boundary payload fills all 17 local rows.
@pytest.mark.parametrize("lengths,pcp,dcp", [([1, 50], 2, 1), ([32], 2, 1), ([5, 49], 2, 1), ([127, 5], 8, 2)])
def test_pcp_prefill_keeps_global_layout_for_mixed_or_short_batch(monkeypatch, lengths, pcp, dcp):
    layer = _make_ple_layer(torch.empty(3, 12, 4), Mock())
    for context, metadata in _ple_pcp_batches(monkeypatch, layer, lengths, pcp, dcp):
        assert torch.equal(metadata.pcp_restore_idx[: sum(lengths)], context.hidden_restore_idx)


# With [159, 5], each full 10-token chunk contributes only its last 9 rows.
@pytest.mark.parametrize("lengths,dcp,send_rows,local_tokens", [([256], 1, 18, 32), ([159, 5], 2, 19, 21)])
def test_pcp_prefill_gathers_only_boundary_rows(monkeypatch, lengths, dcp, send_rows, local_tokens):
    layer = _make_ple_layer(torch.empty(3, 12, 4), Mock())
    for _, metadata in _ple_pcp_batches(monkeypatch, layer, lengths, 8, dcp):
        assert metadata.pcp_send_rows.numel() == send_rows
        assert metadata.pcp_local.num_prefill_tokens == local_tokens


def test_ple_wrap_dispatches_sd_state(monkeypatch: pytest.MonkeyPatch) -> None:
    updates: list[bool] = []
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", updates.append)
    wait = Mock()
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", wait)
    original = Mock()
    calls: list[dict[str, Any]] = []
    # SD layout: [slots, window, channels]. The trailing capacity is kept.
    state = torch.randn(3, 14, 4)
    layer = _make_ple_layer(state, lambda **kwargs: calls.append(kwargs))
    metadata = _DummyPLEMetadata()
    mamba_utils = _install_ple_forward_context(monkeypatch, {layer.prefix: metadata})
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: False)
    inputs = torch.randn(2, 4, dtype=torch.bfloat16)
    residual = torch.randn(2, 4)
    outer_residual = torch.randn(2, 4)

    wrapped = ple._wrap_ple_short_conv(original)

    assert wrapped(layer, inputs, residual, outer_residual) is None
    original.assert_not_called()
    assert updates == [False, True]
    wait.assert_called_once_with(layer.prefix)
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["inputs"] is inputs
    assert kwargs["residual"] is residual
    assert kwargs["outer_residual"] is outer_residual
    assert kwargs["metadata"] is metadata
    assert kwargs["conv_state"].shape == (3, 12, 4)
    assert kwargs["conv_weights"].shape == (4, 4)
    assert kwargs["conv_weights"].dtype == inputs.dtype


def test_ple_wrap_transposes_dim_first_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", lambda _enabled: None)
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    calls: list[dict[str, Any]] = []
    # DS layout: [slots, channels, window].
    state = torch.randn(3, 4, 14)
    layer = _make_ple_layer(state, lambda **kwargs: calls.append(kwargs))
    metadata = _DummyPLEMetadata()
    mamba_utils = _install_ple_forward_context(monkeypatch, {layer.prefix: metadata})
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: True)

    wrapped = ple._wrap_ple_short_conv(Mock())

    wrapped(layer, torch.randn(2, 4), torch.randn(2, 4), None)

    conv_state = calls[0]["conv_state"]
    assert conv_state.shape == (3, 12, 4)
    assert conv_state.untyped_storage().data_ptr() == state.untyped_storage().data_ptr()


def test_ple_checkpoint_uses_channel_first_view(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.models.qwen4_exp.amd import ple_layer

    ple.patch_upstream_ple_short_conv()
    export = Mock()
    monkeypatch.setattr(ple.MambaPrefillCheckpointExporter, "export", export)
    state = torch.zeros(3, 14, 4)[:, -12:]
    ple_layer.MambaPrefillCheckpointExporter(state_len=9).export(Mock(), conv_state=state)
    view = export.call_args.kwargs["conv_state"]
    assert view.shape == (3, 4, 12)
    view[1, 2, 8] = 1
    assert state[1, 8, 2] == 1


@pytest.mark.parametrize(
    "mode,history,dtype,model_alignment,grid,expected",
    [
        ("align", 9, torch.bfloat16, 64, 128, 128),
        ("align", 9, torch.float32, 64, 128, 128),
        ("align", 9, torch.float16, 64, 128, None),
        ("align", 9, torch.bfloat16, None, 128, None),
        ("align", 9, torch.bfloat16, 64, None, None),
        ("align", 9, torch.bfloat16, 1, 8, None),
        ("align", 0, torch.bfloat16, 64, 128, None),
        ("all", 9, torch.bfloat16, 64, 128, None),
    ],
)
def test_ple_checkpoint_spec(monkeypatch, mode, history, dtype, model_alignment, grid, expected):
    spec = ple.MambaSpec(shapes=((12, 4),), dtypes=(dtype,), block_size=128)
    layer = ple.AscendQwen4ExpPLELayer.__new__(ple.AscendQwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.cache_config = SimpleNamespace(mamba_cache_mode=mode, enable_prefix_caching=True)
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    layer.conv_state_len = history
    monkeypatch.setattr(ple, "get_ascend_config", lambda: SimpleNamespace(gdn_internal_prefill_checkpoints=True))
    monkeypatch.setattr(ple, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(layer, "get_state_dtype", lambda: (dtype,))
    monkeypatch.setattr(ple, "get_mamba_cache_mode", lambda cache_config: cache_config.mamba_cache_mode)
    monkeypatch.setattr(ple.Qwen4ExpPLELayer, "get_kv_cache_spec", lambda self, config: spec, raising=False)
    monkeypatch.setattr(ple, "get_mamba_prefill_checkpoint_alignment", lambda config: model_alignment)
    monkeypatch.setattr(ple, "get_mamba_prefill_checkpoint_grid", lambda config: grid)

    config = SimpleNamespace()
    assert layer.get_kv_cache_checkpoint_alignment(config) == expected
    actual = layer.get_kv_cache_spec(config)
    if "num_prefill_checkpoint_blocks" not in ple.MambaSpec.__dataclass_fields__:
        assert actual is spec
        return
    if expected is None:
        assert actual is spec
    else:
        assert actual.num_prefill_checkpoint_blocks == 1
        assert actual.prefill_checkpoint_alignment == expected
        assert actual.shapes == spec.shapes


@pytest.mark.parametrize(
    "opt_in,prefix_caching,pp_size,expected",
    [(True, True, 1, 1), (False, True, 1, None), (True, True, 2, None), (True, False, 1, None)],
)
def test_ple_checkpoint_capability_requires_opt_in_and_single_pp_stage(
    monkeypatch, opt_in, prefix_caching, pp_size, expected
):
    layer = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=prefix_caching),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        conv_state_len=9,
        get_state_dtype=lambda: (torch.bfloat16,),
    )
    monkeypatch.setattr(ple, "get_ascend_config", lambda: SimpleNamespace(gdn_internal_prefill_checkpoints=opt_in))
    monkeypatch.setattr(ple, "get_pp_group", lambda: SimpleNamespace(world_size=pp_size))

    layer.get_prefill_checkpoint_alignment = lambda: ple.AscendQwen4ExpPLELayer.get_prefill_checkpoint_alignment(layer)
    assert ple.AscendQwen4ExpPLELayer.get_cache_checkpoint_alignment(layer) == expected


@pytest.mark.parametrize("dim_first", [False, True])
def test_ple_wrap_exports_history_with_non_spec_token_map(monkeypatch: pytest.MonkeyPatch, dim_first: bool) -> None:
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", lambda _enabled: None)
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    exporter = Mock()
    monkeypatch.setattr(ple, "MambaPrefillCheckpointExporter", lambda: exporter)
    state = torch.randn(3, 14, 4)
    cache = state.transpose(-1, -2) if dim_first else state
    layer = _make_ple_layer(cache, Mock())
    metadata = _DummyPLEMetadata()
    metadata.checkpoint = object()
    metadata.non_spec_query_start_loc = torch.tensor([0, 1, 12])
    metadata.non_spec_token_indx = torch.tensor([0, *range(4, 15)])
    mamba_utils = _install_ple_forward_context(monkeypatch, {layer.prefix: metadata})
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: dim_first)
    inputs = torch.randn(15, 4)

    ple._wrap_ple_short_conv(Mock())(layer, inputs, torch.zeros_like(inputs), None)

    args, kwargs = exporter.export.call_args
    assert args == (metadata.checkpoint,)
    assert layer._short_conv_dilated_dispatch.call_args.kwargs["metadata"].checkpoint is None
    exporter.export.assert_called_once()
    assert kwargs["raw_qkv"] is inputs
    assert kwargs["cu_seqlens"] is metadata.non_spec_query_start_loc
    assert kwargs["token_indices"] is metadata.non_spec_token_indx
    cache_window = kwargs["conv_state"]
    expected = state[:, 2:11].transpose(1, 2)
    assert cache_window.data_ptr() == expected.data_ptr()
    assert cache_window.shape == expected.shape
    assert cache_window.stride() == expected.stride()


def test_ple_checkpoint_requires_non_spec_query_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    updates: list[bool] = []
    monkeypatch.setattr(ple, "_set_allow_internal_format", updates.append)
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    layer = _make_ple_layer(torch.randn(3, 14, 4), Mock())
    metadata = _DummyPLEMetadata()
    metadata.checkpoint = object()
    metadata.non_spec_query_start_loc = None
    mamba_utils = _install_ple_forward_context(monkeypatch, {layer.prefix: metadata})
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: False)

    with pytest.raises(ValueError, match="non_spec_query_start_loc"):
        ple._wrap_ple_short_conv(Mock())(layer, torch.randn(2, 4), torch.zeros(2, 4), None)
    assert updates == [False, True]


def test_ple_wrap_is_a_noop_without_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    updates: list[bool] = []
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", updates.append)
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    dispatch = Mock()
    layer = _make_ple_layer(torch.randn(3, 14, 4), dispatch)
    _install_ple_forward_context(monkeypatch, None)
    residual = torch.zeros(2, 4)
    outer_residual = torch.ones(2, 4)

    wrapped = ple._wrap_ple_short_conv(Mock())

    assert wrapped(layer, torch.randn(2, 4), residual, outer_residual) is None
    dispatch.assert_not_called()
    torch.testing.assert_close(residual, outer_residual)
    assert updates == [False, True]


def test_ple_internal_format_is_restored_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates: list[bool] = []
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", updates.append)
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    layer = _make_ple_layer(torch.randn(3, 14, 4), Mock(side_effect=RuntimeError("expected short-conv failure")))
    metadata = _DummyPLEMetadata()
    mamba_utils = _install_ple_forward_context(monkeypatch, {layer.prefix: metadata})
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: False)
    wrapped = ple._wrap_ple_short_conv(Mock())

    with pytest.raises(RuntimeError, match="expected short-conv failure"):
        wrapped(layer, torch.randn(2, 4), torch.randn(2, 4), None)
    assert updates == [False, True]


def test_installing_ple_patch_is_idempotent() -> None:
    from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer

    original_attr = "_ascend_original_short_conv"
    initial_method = Qwen4ExpPLELayer._short_conv
    had_original = hasattr(Qwen4ExpPLELayer, original_attr)
    initial_original = getattr(Qwen4ExpPLELayer, original_attr, None)

    def original(_layer: object, inputs: torch.Tensor) -> torch.Tensor:
        return inputs

    try:
        if had_original:
            delattr(Qwen4ExpPLELayer, original_attr)
        Qwen4ExpPLELayer._short_conv = original
        ple.patch_upstream_ple_short_conv()
        installed = Qwen4ExpPLELayer._short_conv
        ple.patch_upstream_ple_short_conv()

        assert Qwen4ExpPLELayer._short_conv is installed
        assert getattr(Qwen4ExpPLELayer, original_attr) is original
    finally:
        Qwen4ExpPLELayer._short_conv = initial_method
        if had_original:
            setattr(Qwen4ExpPLELayer, original_attr, initial_original)
        elif hasattr(Qwen4ExpPLELayer, original_attr):
            delattr(Qwen4ExpPLELayer, original_attr)


def test_installing_ple_prefill_patch_is_idempotent() -> None:
    original_attr = "_ascend_original_short_conv_dilated_prefill_batched"

    def original(_layer: object, *_args: object) -> torch.Tensor:
        return torch.empty(0)

    class LegacyPLELayer:
        _short_conv_dilated_prefill_batched = original

    ple._patch_legacy_prefill(LegacyPLELayer)
    installed = LegacyPLELayer._short_conv_dilated_prefill_batched
    ple._patch_legacy_prefill(LegacyPLELayer)

    assert installed is ple._short_conv_dilated_prefill_batched
    assert LegacyPLELayer._short_conv_dilated_prefill_batched is installed
    assert getattr(LegacyPLELayer, original_attr) is original


def test_legacy_prefill_patch_skips_removed_upstream_method() -> None:
    class FusedPLELayer:
        pass

    ple._patch_legacy_prefill(FusedPLELayer)

    assert not hasattr(
        FusedPLELayer,
        "_ascend_original_short_conv_dilated_prefill_batched",
    )
    assert not hasattr(FusedPLELayer, "_short_conv_dilated_prefill_batched")


def test_pcp_ple_does_not_advertise_internal_checkpoints() -> None:
    layer = ple.AscendPCPPLELayer.__new__(ple.AscendPCPPLELayer)
    assert layer.get_prefill_checkpoint_alignment() is None
    assert layer.get_cache_checkpoint_alignment() is None


def test_pcp_wrap_preserves_gather_scatter_without_checkpoint_export(monkeypatch) -> None:
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", Mock())
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(ple, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    exporter = Mock()
    monkeypatch.setattr(ple, "MambaPrefillCheckpointExporter", exporter)
    gathered = torch.randn(4, 4)
    monkeypatch.setattr(ple, "pcp_gather_tokens", lambda *_args: gathered)
    monkeypatch.setattr(ple, "pcp_scatter_tokens", lambda tensor, *_args: tensor[:2])
    calls = []

    def dispatch(**kwargs):
        calls.append(kwargs)
        kwargs["residual"].fill_(2)

    layer = _make_ple_layer(torch.randn(3, 14, 4), dispatch)
    metadata = _DummyPLEMetadata()
    metadata.pcp_restore_idx = object()
    metadata.checkpoint = object()  # PCP must never export from rank-local inputs.
    mamba_utils = _install_ple_forward_context(monkeypatch, {layer.prefix: metadata})
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: False)
    residual = torch.zeros(2, 4)
    ple._wrap_ple_short_conv(Mock())(layer, torch.randn(2, 4), residual, torch.ones(2, 4))

    assert calls[0]["inputs"] is gathered
    assert calls[0]["outer_residual"] is None
    assert calls[0]["metadata"].checkpoint is None
    torch.testing.assert_close(residual, torch.full_like(residual, 3))
    exporter.assert_not_called()
