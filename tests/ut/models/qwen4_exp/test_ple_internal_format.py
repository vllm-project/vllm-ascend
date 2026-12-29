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


class _DummyPLEMetadata:
    pass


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
        monkeypatch.setattr(ple, "get_pcp_group", Mock(return_value=group))
        builder = ple.AscendPCPPLEMetadataBuilder(spec, [layer.prefix], cfg, device)
        yield common.pcp_context, builder.build(0, common)


def _pcp_ple_forward(monkeypatch, metadata):
    monkeypatch.setattr(ple, "_get_allow_internal_format", lambda: True)
    monkeypatch.setattr(ple, "_set_allow_internal_format", Mock())
    monkeypatch.setattr(ple, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr("vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", lambda: False)
    forward = SimpleNamespace(attn_metadata=metadata)
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: forward)
    return ple._wrap_ple_short_conv(Mock())


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY])
def test_pcp_ple_reuses_global_convolution_layout_on_replay(monkeypatch, mode):
    device = torch.device("cpu")
    config = _make_vllm_config(cudagraph_mode=mode)
    config.cache_config.replayssm_buffer_len = 0
    config.parallel_config.prefill_context_parallel_size = 2
    config.compilation_config.max_cudagraph_capture_size = 2
    spec = MambaSpec(block_size=16, shapes=((12, 4),), dtypes=(torch.float32,))
    group = Mock(rank_in_group=1)
    monkeypatch.setattr(ple, "get_pcp_group", lambda: group)
    builder = ple.AscendPCPPLEMetadataBuilder(spec, ["layers.1.ple"], config, device)
    assert builder.decode_cudagraph_max_bs == 4
    assert config.compilation_config.max_cudagraph_capture_size == 2
    assert not hasattr(builder, "_pcp_gather_indices")

    def batch(restore, local):
        size = len(restore)
        common = create_common_attn_metadata(BatchSpec([8] * size, [1] * size), 16, device)
        common.pcp_context = SimpleNamespace(
            segments_by_rank=None,
            local_num_tokens=2,
            global_batch=SimpleNamespace(num_tokens=size),
            hidden_restore_idx=torch.tensor(restore),
            local_token_indices=local,
        )
        return common

    dummy = batch([0, 1, 2, 3], None)
    if mode == CUDAGraphMode.FULL_DECODE_ONLY:
        captured = builder.build_for_cudagraph_capture(dummy)
    else:
        captured = builder.build(0, dummy)
    assert captured.pcp_local_idx.tolist() == [2, 3]
    assert not hasattr(captured, "pcp_output_indices")

    replay = builder.build(0, batch([0, 2, 1], torch.tensor([1])))
    for field in ("pcp_restore_idx", "pcp_restore_mask", "pcp_local_idx", "pcp_local_mask"):
        assert getattr(captured, field).data_ptr() == getattr(replay, field).data_ptr()
    assert captured.pcp_restore_idx.tolist() == [0, 2, 1, 0]
    assert captured.pcp_restore_mask.tolist() == [True, True, True, False]

    def dispatch(inputs, residual, **kwargs):
        torch.testing.assert_close(inputs, torch.tensor([[10.0], [20.0], [30.0], [0.0]]).expand(-1, 4))
        residual.copy_(inputs + 1)

    layer = _make_ple_layer(torch.empty(4, 12, 4), dispatch)
    wrapped = _pcp_ple_forward(monkeypatch, {layer.prefix: captured})
    gathered = torch.tensor([[10.0], [30.0], [20.0], [float("nan")]]).expand(-1, 4).contiguous()
    group.all_gather.return_value = gathered
    output = torch.zeros_like(gathered[2:])
    wrapped(layer, gathered[2:], output, torch.ones_like(output))
    torch.testing.assert_close(output, torch.tensor([[22.0], [1.0]]).expand(-1, 4))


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
    metadata_by_layer = {}
    wrapped = _pcp_ple_forward(monkeypatch, metadata_by_layer)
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
        metadata_by_layer[layer.prefix] = metadata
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
