# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import vllm_ascend.attention.attention_v1 as attn_module
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendAttentionState,
    AscendC8AttentionBackendImpl,
    AttentionType,
    FIAParamProvider,
)
from vllm_ascend.compilation.updatable_graph import GraphUpdateTask
from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor


def _make_impl(impl_cls=AscendAttentionBackendImpl):
    impl = impl_cls.__new__(impl_cls)
    impl.num_heads = 2
    impl.num_kv_heads = 1
    impl.head_size = 4
    impl.scale = 0.5
    impl.attn_type = AttentionType.DECODER
    impl.use_bnsd_kv_cache = False
    impl.key_cache = None
    impl.value_cache = None
    impl.sliding_window = None
    impl._non_causal_swa_attn_mask = None
    impl.sinks = None
    impl.enable_c8_quant = False
    impl._use_max_workspace_for_fia_graph = False
    impl._layer_name = "layer"
    return impl


def _make_metadata(state=AscendAttentionState.PrefillNoCache):
    return SimpleNamespace(
        attn_state=state,
        actual_seq_lengths_q=[3],
        max_query_len=3,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        seq_lens_list=[3],
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        num_actual_tokens=3,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        causal=True,
        attn_mask=None,
    )


def _strided_kv(num_tokens=3, offset=0):
    backing = torch.arange(num_tokens * 8, dtype=torch.float32) + offset
    return backing.view(num_tokens, 1, 8)[..., ::2]


@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("cross_attention", [False, True])
def test_non_pa_params_preserve_current_kv_inputs(contiguous, cross_attention):
    impl = _make_impl()
    metadata = _make_metadata()
    if cross_attention:
        impl.attn_type = AttentionType.ENCODER_DECODER
        metadata.seq_lens = torch.tensor([5], dtype=torch.int32)
    key = _strided_kv(5 if cross_attention else 3)
    value = _strided_kv(key.shape[0], offset=100)
    assert not key.is_contiguous()
    assert not value.is_contiguous()
    if contiguous:
        key = key.contiguous()
        value = value.contiguous()

    actual_key, actual_value, _, block_table, seq_lens = impl._get_fia_params(key, value, metadata)

    assert block_table is None
    assert seq_lens == ([5] if cross_attention else [3])
    for actual, original in ((actual_key, key), (actual_value, value)):
        assert actual is original
        assert actual.is_contiguous() == contiguous


@pytest.mark.parametrize("use_bnsd", [False, True])
@pytest.mark.parametrize(
    "state",
    [
        AscendAttentionState.PrefillCacheHit,
        AscendAttentionState.DecodeOnly,
        AscendAttentionState.ChunkedPrefill,
        AscendAttentionState.SpecDecoding,
    ],
)
def test_pa_params_preserve_cache_storage_and_stride(use_bnsd, state):
    impl = _make_impl()
    impl.use_bnsd_kv_cache = use_bnsd
    shape = (2, 2, 1, 3, 4) if use_bnsd else (2, 2, 3, 1, 4)
    backing = torch.arange(48, dtype=torch.float32).view(shape)
    impl.key_cache, impl.value_cache = backing[:, 0], backing[:, 1]
    metadata = _make_metadata(state)

    key, value, block_size, block_table, _ = impl._get_fia_params(_strided_kv(), _strided_kv(), metadata)

    assert block_size == 3
    assert block_table.data_ptr() == metadata.block_tables.data_ptr()
    for actual, original in ((key, impl.key_cache), (value, impl.value_cache)):
        assert not actual.is_contiguous()
        assert actual.data_ptr() == original.data_ptr()
        assert actual.storage_offset() == original.storage_offset()
        assert actual.stride(0) == original.stride(0)
        torch.testing.assert_close(actual.reshape(original.shape), original)


@pytest.mark.parametrize("branch", ["causal", "non_causal", "sliding_window"])
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("cross_attention", [False, True])
def test_forward_non_pa_branches_receive_contiguous_kv(branch, contiguous, cross_attention):
    impl = _make_impl()
    metadata = _make_metadata()
    metadata.causal = branch != "non_causal"
    impl.sliding_window = 16 if branch == "sliding_window" else None
    if cross_attention:
        impl.attn_type = AttentionType.ENCODER_DECODER
        metadata.seq_lens = torch.tensor([5], dtype=torch.int32)
    num_kv_tokens = 5 if cross_attention else 4
    key, value = _strided_kv(num_kv_tokens), _strided_kv(num_kv_tokens, offset=100)
    if contiguous:
        key, value = key.contiguous(), value.contiguous()
    query = torch.zeros(3, 2, 4)
    output = torch.empty_like(query)

    with (
        patch.object(attn_module, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(attn_module.envs_vllm, "VLLM_BATCH_INVARIANT", False),
        patch.object(attn_module, "get_current_hardware_profile", return_value=Mock(supports=lambda _: False)),
        patch.object(attn_module.torch_npu, "npu_fused_infer_attention_score", create=True) as direct_fia,
        patch.object(attn_module.DeviceOperator, "npu_fused_infer_attention_score") as device_fia,
    ):
        selected_fia = device_fia if branch == "causal" else direct_fia
        selected_fia.return_value = (torch.ones_like(query), None)
        result = impl.forward_fused_infer_attention(query, key, value, metadata, output)

    selected_fia.assert_called_once()
    kwargs = selected_fia.call_args.kwargs
    if branch == "non_causal":
        assert kwargs["sparse_mode"] == 0
        assert "atten_mask" not in kwargs
    assert kwargs["block_table"] is None
    assert kwargs["actual_seq_lengths_kv"] == ([5] if cross_attention else [3])
    for name, original in (("key", key), ("value", value)):
        assert kwargs[name].is_contiguous()
        torch.testing.assert_close(kwargs[name], original if cross_attention else original[:3])
        assert (kwargs[name].data_ptr() == original.data_ptr()) == contiguous
    assert result is output
    torch.testing.assert_close(output, torch.ones_like(query))


@pytest.mark.parametrize("window,expected_mode,expected_tokens", [(None, 0, attn_module.SWA_INT_MAX), (3, 4, 2)])
def test_non_causal_fia_mask_params(window, expected_mode, expected_tokens):
    impl = _make_impl()
    impl.sliding_window = window
    metadata = _make_metadata()
    metadata.causal = False
    mask = object()
    builder = SimpleNamespace(get_splitfuse_attn_mask=lambda: mask)
    with patch.object(attn_module, "AttentionMaskBuilder", return_value=builder) as builder_cls:
        actual = impl._get_fia_mask_params(metadata, torch.device("cpu"))
        repeated = impl._get_fia_mask_params(metadata, torch.device("cpu"))

    assert actual == (mask if window is not None else None, expected_mode, expected_tokens, expected_tokens)
    assert repeated == actual
    if window is None:
        builder_cls.assert_not_called()
    else:
        builder_cls.assert_called_once()


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("use_pa", [False, True])
def test_graph_workspace_and_task_preserve_fia_layout_contract(v2, use_pa):
    impl = _make_impl()
    metadata = _make_metadata(AscendAttentionState.DecodeOnly if use_pa else AscendAttentionState.PrefillNoCache)
    query = torch.zeros(3, 2, 4)
    key, value = _strided_kv(), _strided_kv()
    if use_pa:
        backing = torch.arange(48, dtype=torch.float32).view(2, 2, 3, 1, 4)
        impl.key_cache, impl.value_cache = backing[:, 0], backing[:, 1]
    output = torch.empty_like(query)
    workspace_name = (
        "_npu_fused_infer_attention_score_v2_get_max_workspace"
        if v2
        else "_npu_fused_infer_attention_score_get_max_workspace"
    )
    op_name = "npu_fused_infer_attention_score_v2" if v2 else "npu_fused_infer_attention_score"
    with (
        patch.object(attn_module, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False)),
        patch.object(attn_module.torch_npu, op_name, create=True),
        patch.object(attn_module.torch_npu, workspace_name, create=True) as get_workspace,
        patch.object(attn_module, "get_capture_resource", side_effect=lambda _, factory, *args: factory()),
        patch.object(attn_module, "register_task") as register,
    ):
        graph_fia = impl.full_graph_fia_v2 if v2 else impl.full_graph_fia
        result, num_tokens = graph_fia(query, key, value, metadata, output)

    get_workspace.assert_called_once()
    register.assert_called_once()
    workspace_kwargs = get_workspace.call_args.kwargs
    task_kwargs = register.call_args.args[1]
    expected_key = impl.key_cache.view(2, 3, 4) if use_pa else key
    expected_value = impl.value_cache.view(2, 3, 4) if use_pa else value
    for kwargs in (workspace_kwargs, task_kwargs):
        assert kwargs["block_table"] is (metadata.block_tables if use_pa else None)
        for name, original in (("key", expected_key), ("value", expected_value)):
            assert kwargs[name].is_contiguous() == (not use_pa)
            torch.testing.assert_close(kwargs[name], original)
            if use_pa:
                assert kwargs[name].data_ptr() == original.data_ptr()
                assert kwargs[name].stride() == original.stride()
    assert task_kwargs["key"] is workspace_kwargs["key"]
    assert task_kwargs["value"] is workspace_kwargs["value"]
    if not v2:
        runtime_metadata = _make_metadata(
            AscendAttentionState.PrefillNoCache if use_pa else AscendAttentionState.DecodeOnly
        )
        provider = register.call_args.args[2]
        runtime_kwargs = {**task_kwargs, **provider.resolve({"layer": runtime_metadata})}
        assert runtime_kwargs["block_table"] is (runtime_metadata.block_tables if use_pa else None)
        assert runtime_kwargs["key"] is task_kwargs["key"]
        assert runtime_kwargs["value"] is task_kwargs["value"]
    assert result is output
    assert num_tokens == 3


@pytest.mark.parametrize("continuing_prefill", [False, True])
def test_c8_chunked_non_pa_prefill_receives_contiguous_kv(continuing_prefill):
    impl = _make_impl(AscendC8AttentionBackendImpl)
    impl.key_cache = torch.empty(2, 32, 1, 4, dtype=torch.int8)
    impl.value_cache = torch.empty_like(impl.key_cache)
    impl._nz_5d_view = Mock(side_effect=lambda cache, _: cache)
    dense_key, dense_value = _strided_kv(5).contiguous(), _strided_kv(5).contiguous()
    impl._dequant_paged_kv_to_dense = Mock(return_value=(dense_key, dense_value))
    metadata = _make_metadata(AscendAttentionState.ChunkedPrefill)
    if continuing_prefill:
        metadata.seq_lens_list = [5]
    key, value = _strided_kv(), _strided_kv()
    query = torch.zeros(3, 2, 4)
    output = torch.empty_like(query)
    with patch.object(
        attn_module.torch_npu,
        "npu_fused_infer_attention_score",
        create=True,
        return_value=(torch.ones_like(query), None),
    ) as fia:
        result = impl._forward_c8_chunked_prefill(query, key, value, metadata, output, SimpleNamespace())

    fia.assert_called_once()
    kwargs = fia.call_args.kwargs
    assert kwargs["block_table"] is None
    expected_key, expected_value = (dense_key, dense_value) if continuing_prefill else (key, value)
    for name, original in (("key", expected_key), ("value", expected_value)):
        assert kwargs[name].is_contiguous()
        torch.testing.assert_close(kwargs[name], original)
    assert impl._dequant_paged_kv_to_dense.call_count == int(continuing_prefill)
    assert result is output
    torch.testing.assert_close(output, torch.ones_like(query))


@pytest.mark.parametrize("contiguous", [False, True])
def test_c8_fused_non_pa_prefill_receives_contiguous_kv(contiguous):
    impl = _make_impl(AscendC8AttentionBackendImpl)
    metadata = _make_metadata()
    query = torch.zeros(3, 2, 4)
    key, value = _strided_kv(4), _strided_kv(4, offset=100)
    if contiguous:
        key, value = key.contiguous(), value.contiguous()
    output = torch.empty_like(query)

    with patch.object(
        attn_module.torch_npu,
        "npu_fused_infer_attention_score",
        create=True,
        return_value=(torch.ones_like(query), None),
    ) as fia:
        result = impl._forward_c8_fused_infer_attention(query, key, value, metadata, output, SimpleNamespace())

    fia.assert_called_once()
    kwargs = fia.call_args.kwargs
    assert kwargs["block_table"] is None
    for name, original in (("key", key), ("value", value)):
        assert kwargs[name].is_contiguous()
        torch.testing.assert_close(kwargs[name], original[:3])
        assert (kwargs[name].data_ptr() == original.data_ptr()) == contiguous
    assert result is output
    torch.testing.assert_close(output, torch.ones_like(query))


@pytest.mark.parametrize("sliding_window,is_draft_model", [(None, False), (16, True), (16, False)])
@pytest.mark.parametrize("state", [AscendAttentionState.PrefillNoCache, AscendAttentionState.DecodeOnly])
@pytest.mark.parametrize("is_non_pa", [False, True])
def test_graph_provider_preserves_captured_pa_mode(sliding_window, is_draft_model, state, is_non_pa):
    metadata = _make_metadata(state)
    provider = FIAParamProvider("layer", sliding_window, is_draft_model, is_non_pa=is_non_pa)

    params = provider.resolve({"layer": metadata})

    assert params["actual_seq_lengths"] is metadata.actual_seq_lengths_q
    assert params["actual_seq_lengths_kv"] is metadata.seq_lens_list
    assert params["block_table"] is (None if is_non_pa else metadata.block_tables)


def _capture_full_graph_fia_head256(
    *,
    adaptor=BaseDeviceAdaptor,
    capture_q_lens: list[int] | None = None,
    capture_kv_lens: list[int] | None = None,
    sliding_window: int | None = None,
    head_size: int = 256,
    num_heads: int = 16,
    num_kv_heads: int = 2,
):
    impl = _make_impl()
    impl.head_size = head_size
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.sliding_window = sliding_window
    impl.key_cache = torch.empty(2, 4, num_kv_heads, head_size, dtype=torch.bfloat16)
    impl.value_cache = torch.empty_like(impl.key_cache)

    q_lens = capture_q_lens or [1] * 16
    cum_q: list[int] = []
    total = 0
    for q_len in q_lens:
        total += q_len
        cum_q.append(total)
    kv_lens = capture_kv_lens or [16] * len(q_lens)

    capture_metadata = _make_metadata(AscendAttentionState.DecodeOnly)
    capture_metadata.actual_seq_lengths_q = cum_q
    capture_metadata.max_query_len = max(q_lens)
    capture_metadata.seq_lens_list = kv_lens
    capture_metadata.seq_lens = torch.tensor(kv_lens, dtype=torch.int32)
    capture_metadata.block_tables = torch.arange(len(q_lens) * 4, dtype=torch.int32).view(len(q_lens), 4)
    capture_metadata.num_actual_tokens = total
    capture_metadata.attn_mask = torch.zeros(4, 4, dtype=torch.bool)

    query = torch.zeros(total, num_heads, head_size, dtype=torch.bfloat16)
    key = torch.zeros(total, num_kv_heads, head_size, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    output = torch.empty_like(query)

    with (
        patch.object(attn_module, "DeviceOperator", adaptor),
        patch.object(attn_module, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False)),
        patch.object(attn_module.torch_npu, "npu_fused_infer_attention_score", create=True),
        patch.object(
            attn_module.torch_npu, "_npu_fused_infer_attention_score_get_max_workspace", create=True
        ) as get_ws,
        patch.object(attn_module, "get_capture_resource", side_effect=lambda _, factory, *args: factory()),
        patch.object(attn_module, "register_task") as register,
    ):
        impl.full_graph_fia(query, key, value, capture_metadata, output)

    return get_ws.call_args.kwargs, register.call_args.args, capture_metadata


@pytest.mark.parametrize("q_len", list(range(9, 16)))
@pytest.mark.parametrize("kv_len", [1024, 4106])
def test_full_graph_fia_replay_splits_changed_query_lengths_9_to_15(q_len, kv_len):
    ws_kwargs, (op, task_kwargs, provider), capture_meta = _capture_full_graph_fia_head256()
    # Capture dummy has q_len=1 per request, so capture stays unsplit.
    assert ws_kwargs["actual_seq_lengths"] == capture_meta.actual_seq_lengths_q
    assert task_kwargs["actual_seq_lengths"] == capture_meta.actual_seq_lengths_q
    task = GraphUpdateTask(op, task_kwargs, provider, 0, object(), Mock())

    # Replay 1: changed length into the Split-K bug window (9..15, kv_len >= 1024).
    replay_meta = _make_metadata(AscendAttentionState.ChunkedPrefill)
    replay_meta.actual_seq_lengths_q = [q_len]
    replay_meta.max_query_len = q_len
    replay_meta.seq_lens_list = [kv_len]
    replay_meta.block_tables = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32)

    with patch.object(attn_module, "DeviceOperator", BaseDeviceAdaptor):
        bound_split = task.bind(provider.resolve({"layer": replay_meta}))

    assert bound_split.kwargs["actual_seq_lengths"] == [8, q_len]
    assert bound_split.kwargs["actual_seq_lengths_kv"] == [kv_len - (q_len - 8), kv_len]
    assert bound_split.kwargs["sparse_mode"] == 3
    torch.testing.assert_close(bound_split.kwargs["block_table"], replay_meta.block_tables[[0, 0]])
    # Base captured task kwargs must stay unmutated across replays.
    assert task.kwargs["actual_seq_lengths"] == capture_meta.actual_seq_lengths_q

    # Replay 2: same captured task switches back to unsplit single-token decode.
    decode_meta = _make_metadata(AscendAttentionState.DecodeOnly)
    decode_meta.actual_seq_lengths_q = [1]
    decode_meta.max_query_len = 1
    decode_meta.seq_lens_list = [kv_len]
    decode_meta.block_tables = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32)

    with patch.object(attn_module, "DeviceOperator", BaseDeviceAdaptor):
        bound_decode = task.bind(provider.resolve({"layer": decode_meta}))

    assert bound_decode.kwargs["actual_seq_lengths"] is decode_meta.actual_seq_lengths_q
    assert bound_decode.kwargs["actual_seq_lengths_kv"] is decode_meta.seq_lens_list
    assert bound_decode.kwargs["block_table"] is decode_meta.block_tables
    assert bound_decode.kwargs["sparse_mode"] == 0
    assert bound_decode.kwargs["atten_mask"] is None


def test_full_graph_fia_replay_splits_mixed_batch_with_changed_lengths():
    _, (op, task_kwargs, provider), _ = _capture_full_graph_fia_head256()
    task = GraphUpdateTask(op, task_kwargs, provider, 0, object(), Mock())

    mixed_meta = _make_metadata(AscendAttentionState.ChunkedPrefill)
    mixed_meta.actual_seq_lengths_q = [1, 12, 16]
    mixed_meta.max_query_len = 11
    mixed_meta.seq_lens_list = [2048, 1024, 512]
    mixed_meta.block_tables = torch.arange(24, dtype=torch.int32).view(6, 4)

    with patch.object(attn_module, "DeviceOperator", BaseDeviceAdaptor):
        bound = task.bind(provider.resolve({"layer": mixed_meta}))

    assert bound.kwargs["actual_seq_lengths"] == [1, 9, 12, 16]
    assert bound.kwargs["actual_seq_lengths_kv"] == [2048, 1021, 1024, 512]
    torch.testing.assert_close(bound.kwargs["block_table"], mixed_meta.block_tables[[0, 1, 1, 2]])


def test_full_graph_fia_capture_splits_affected_dummy_consistently():
    ws_kwargs, (_, task_kwargs, _), capture_meta = _capture_full_graph_fia_head256(
        capture_q_lens=[11],
        capture_kv_lens=[1024],
    )
    assert ws_kwargs["actual_seq_lengths"] == [8, 11]
    assert ws_kwargs["actual_seq_lengths_kv"] == [1021, 1024]
    torch.testing.assert_close(ws_kwargs["block_table"], capture_meta.block_tables[[0, 0]])
    assert task_kwargs["actual_seq_lengths"] == [8, 11]
    assert task_kwargs["actual_seq_lengths_kv"] == [1021, 1024]
    torch.testing.assert_close(task_kwargs["block_table"], capture_meta.block_tables[[0, 0]])


def test_full_graph_fia_swa_replay_splits_and_binds_unsplit_block_table():
    _, (op, task_kwargs, provider), _ = _capture_full_graph_fia_head256(sliding_window=512)
    task = GraphUpdateTask(op, task_kwargs, provider, 0, object(), Mock())

    split_meta = _make_metadata(AscendAttentionState.ChunkedPrefill)
    split_meta.actual_seq_lengths_q = [11]
    split_meta.max_query_len = 11
    split_meta.seq_lens_list = [1024]
    split_meta.block_tables = torch.tensor([[30, 31, 32, 33]], dtype=torch.int32)

    with patch.object(attn_module, "DeviceOperator", BaseDeviceAdaptor):
        bound_split = task.bind(provider.resolve({"layer": split_meta}))
    assert bound_split.kwargs["actual_seq_lengths"] == [8, 11]
    assert bound_split.kwargs["actual_seq_lengths_kv"] == [1021, 1024]
    torch.testing.assert_close(bound_split.kwargs["block_table"], split_meta.block_tables[[0, 0]])

    unsplit_meta = _make_metadata(AscendAttentionState.ChunkedPrefill)
    unsplit_meta.actual_seq_lengths_q = [4]
    unsplit_meta.max_query_len = 4
    unsplit_meta.seq_lens_list = [1024]
    unsplit_meta.block_tables = torch.tensor([[40, 41, 42, 43]], dtype=torch.int32)

    with patch.object(attn_module, "DeviceOperator", BaseDeviceAdaptor):
        bound_unsplit = task.bind(provider.resolve({"layer": unsplit_meta}))
    assert bound_unsplit.kwargs["actual_seq_lengths"] is unsplit_meta.actual_seq_lengths_q
    assert bound_unsplit.kwargs["actual_seq_lengths_kv"] is unsplit_meta.seq_lens_list
    assert bound_unsplit.kwargs["block_table"] is unsplit_meta.block_tables


@pytest.mark.parametrize(
    ("adaptor", "head_size", "num_heads", "num_kv_heads", "q_len", "kv_len"),
    [
        (A5DeviceAdaptor, 256, 16, 2, 11, 1024),
        (BaseDeviceAdaptor, 128, 16, 2, 11, 1024),
        (BaseDeviceAdaptor, 256, 8, 1, 11, 1024),
        (BaseDeviceAdaptor, 256, 16, 2, 8, 1024),
        (BaseDeviceAdaptor, 256, 16, 2, 16, 1024),
        (BaseDeviceAdaptor, 256, 16, 2, 11, 1023),
    ],
)
def test_full_graph_fia_replay_skips_split_for_unaffected_configurations(
    adaptor, head_size, num_heads, num_kv_heads, q_len, kv_len
):
    _, (op, task_kwargs, provider), _ = _capture_full_graph_fia_head256(
        adaptor=adaptor,
        head_size=head_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
    )
    task = GraphUpdateTask(op, task_kwargs, provider, 0, object(), Mock())
    replay_meta = _make_metadata(AscendAttentionState.ChunkedPrefill)
    replay_meta.actual_seq_lengths_q = [q_len]
    replay_meta.max_query_len = q_len
    replay_meta.seq_lens_list = [kv_len]
    replay_meta.block_tables = torch.tensor([[50, 51, 52, 53]], dtype=torch.int32)

    with patch.object(attn_module, "DeviceOperator", adaptor):
        bound = task.bind(provider.resolve({"layer": replay_meta}))

    assert bound.kwargs["actual_seq_lengths"] is replay_meta.actual_seq_lengths_q
    assert bound.kwargs["actual_seq_lengths_kv"] is replay_meta.seq_lens_list
    assert bound.kwargs["block_table"] is replay_meta.block_tables
