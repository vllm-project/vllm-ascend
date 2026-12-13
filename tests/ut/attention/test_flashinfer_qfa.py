# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.attention_c4_mxfp import AscendC4MXFPAttentionBackendImpl, c4_qfa_ops
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.flashinfer_qfa import metadata_supports_graph_capture
from vllm_ascend.attention.flashinfer_qfa_graph import FlashInferQFAGraphPlans


def test_flashinfer_c4_translates_both_qfa_calls(monkeypatch):
    flashinfer = SimpleNamespace(quant_flash_attn_metadata=Mock(), quant_flash_attn=Mock())
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    adapter = c4_qfa_ops()
    layouts = {"layout_q_descale": "N2TGD", "layout_kv": "PA_NZ", "mask_mode": 3}
    lengths = {"cu_seqlens_q": object(), "seqused_kv": object()}

    plan = adapter.quant_flash_attn_metadata(
        8, 1, 256, 5, cu_seqlens_kv=None, win_left=-1, win_right=-1, **lengths, **layouts
    )
    flashinfer.quant_flash_attn_metadata.assert_called_once_with(
        8, 1, 256, quant_mode=5, backend="ascendc", **lengths, **layouts
    )

    tensors = tuple(torch.empty(0) for _ in range(6))
    result = adapter.quant_flash_attn(
        *tensors, 5, p_scale=None, cu_seqlens_kv=None, sinks=None, metadata=plan, quant_schema=2, **lengths, **layouts
    )
    assert result is flashinfer.quant_flash_attn.return_value
    flashinfer.quant_flash_attn.assert_called_once_with(
        *tensors, quant_mode=5, backend="ascendc", metadata=plan, quant_schema=2, **lengths, **layouts
    )


def test_flashinfer_graph_refreshes_shared_buffers_before_replay(monkeypatch):
    def schedule(cu, kv, *_args, out=None):
        value = torch.cat((cu, kv)).view(1, -1)
        if out is None:
            return value
        return out.copy_(value)

    impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
    impl.num_heads = 8
    impl.num_kv_heads = 1
    impl.head_size = 256
    build = Mock(side_effect=schedule)
    monkeypatch.setattr(impl, "_build_qfa_plan", build)
    plans = FlashInferQFAGraphPlans({name: SimpleNamespace(impl=impl) for name in ("layer0", "layer1")})
    first = AscendMetadata(
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc_gpu=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([17, 33], dtype=torch.int32),
    )
    plans.prepare_capture({"layer0": first, "layer1": first})
    key = impl._qfa_plan_key(4, 3, "N2TGD")
    plan = first.qfa_metadata_cache[key]
    output, lse = first.flashinfer_qfa_out[key]
    assert output.shape == (4, 8, 256) and lse.numel() == 0
    assert build.call_count == 1

    second = AscendMetadata(
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc_gpu=torch.tensor([0, 4, 4], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([65, 0], dtype=torch.int32),
    )
    desc = SimpleNamespace(num_tokens=4, num_reqs=2, max_query_len=4, uniform_token_count=None)
    plans.refresh(desc, {"layer0": second, "layer1": second})
    assert build.call_count == 2
    assert build.call_args.kwargs["out"] is plan
    assert first.qfa_metadata_cache["lengths"][0].tolist() == [0, 4, 4]
    assert plan.tolist() == [[0, 4, 4, 65, 1]]


def test_flashinfer_capture_defers_metadata_to_the_graph(monkeypatch):
    impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
    impl.num_heads = 8
    impl.num_kv_heads = 1
    impl.head_size = 256
    build = Mock(return_value=torch.empty((1, 32), dtype=torch.int32))
    monkeypatch.setattr(impl, "_build_qfa_plan", build)
    context = {name: SimpleNamespace(impl=impl) for name in ("layer0", "layer1")}
    plans = FlashInferQFAGraphPlans(context, metadata_in_graph=True)
    metadata = AscendMetadata(
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc_gpu=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([17, 33], dtype=torch.int32),
    )
    by_layer = dict.fromkeys(context, metadata)
    plans.prepare_capture(by_layer)
    key = impl._qfa_plan_key(4, 3, "N2TGD")
    assert metadata.flashinfer_qfa_out[key][0].shape == (4, 8, 256)
    assert not metadata.qfa_metadata_cache
    build.assert_not_called()

    cu, kv = impl._qfa_step_lengths(metadata, 4)
    for _ in context:
        assert (
            impl._get_qfa_metadata(
                metadata, cu_seqlens_q=cu, seqused_kv=kv, max_seqlen_q=4, mask_mode=3, layout_q_descale="N2TGD"
            )
            is build.return_value
        )
    build.assert_called_once_with(cu, kv, 4, 3, "N2TGD")
    desc = SimpleNamespace(num_tokens=4, num_reqs=2, max_query_len=4, uniform_token_count=None)
    plans.refresh(desc, by_layer)
    assert build.call_count == 1
    by_layer["layer1"] = replace(metadata, max_query_len=5)
    with pytest.raises(RuntimeError, match="exceeds the captured query length bound"):
        plans.refresh(desc, by_layer)
    assert build.call_count == 1


@pytest.mark.parametrize("capability,expected", [("safe", True), ("unsafe", False), (None, False)])
def test_metadata_graph_capability_requires_registered_capture_safe(monkeypatch, capability, expected):
    lookup = Mock(return_value=(capability, ()))
    if capability is None:
        lookup.side_effect = KeyError("older wheel without graph requirements")
    runtime = SimpleNamespace(
        GraphCapability=SimpleNamespace(CAPTURE_SAFE="safe"),
        get_global_registry=lambda: SimpleNamespace(graph_requirements=lookup),
    )
    monkeypatch.setitem(sys.modules, "flashinfer.runtime", runtime)
    assert metadata_supports_graph_capture() is expected
    lookup.assert_called_once_with("ascendc/attention/quant_flash_attn_metadata/native/Ascend950")


def test_metadata_graph_capability_without_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer.runtime", None)
    assert not metadata_supports_graph_capture()


def test_qfa_shares_schedule_across_groups_without_sharing_slot_cache(monkeypatch):
    impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = 16, 2, 256
    build = Mock(side_effect=lambda *_args: torch.empty(1))
    monkeypatch.setattr(impl, "_build_qfa_plan", build)
    first = AscendMetadata(
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc_gpu=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([17, 33], dtype=torch.int32),
        qfa_shared_metadata_cache={},
    )
    second = replace(first, slot_mapping=torch.arange(4) + 10, qfa_metadata_cache={})

    def execute(metadata):
        cu, kv = impl._qfa_step_lengths(metadata, 4)
        plan = impl._get_qfa_metadata(
            metadata, cu_seqlens_q=cu, seqused_kv=kv, max_seqlen_q=4, mask_mode=3, layout_q_descale="N2TGD"
        )
        return cu, kv, plan

    first_result = execute(first)
    assert all(a is b for a, b in zip(first_result, execute(second)))
    build.assert_called_once()
    assert first.qfa_metadata_cache is not second.qfa_metadata_cache
    next_step = replace(second, seq_lens_gpu=torch.tensor([30, 80]), qfa_shared_metadata_cache={})
    _, length, plan = execute(next_step)
    assert length.tolist() == [30, 80]
    assert plan is not first_result[-1]
    assert build.call_count == 2


@pytest.mark.parametrize("metadata_in_graph", [False, True])
@pytest.mark.parametrize("num_speculative_tokens", range(1, 9))
def test_flashinfer_mtp_shares_schedules_and_keeps_output_buffers(
    monkeypatch, metadata_in_graph, num_speculative_tokens
):
    impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = 32, 2, 256
    query_len = num_speculative_tokens + 1
    tokens = 2 * query_len
    expected_layout = "N2TGD" if query_len <= 5 else "TND"
    key = impl._qfa_plan_key(query_len, 3, expected_layout)

    def build(cu, kv, max_query_len, mask, layout, *, out=None):
        assert (max_query_len, mask, layout) == (query_len, 3, expected_layout)
        computed = torch.cat((cu, kv))
        return computed if out is None else out.copy_(computed)

    spy = Mock(side_effect=build)
    monkeypatch.setattr(impl, "_build_qfa_plan", spy)
    plans = FlashInferQFAGraphPlans(
        {name: SimpleNamespace(impl=impl) for name in ("a", "b")}, metadata_in_graph=metadata_in_graph
    )
    first = AscendMetadata(
        num_actual_tokens=tokens,
        max_query_len=query_len,
        query_start_loc_gpu=torch.tensor([0, query_len, tokens]),
        seq_lens_gpu=torch.tensor([17, 33]),
        qfa_shared_metadata_cache={},
    )
    second = replace(first, qfa_metadata_cache={})
    plans.prepare_capture({"a": first, "b": second})
    assert first.flashinfer_qfa_out[key][0] is not second.flashinfer_qfa_out[key][0]

    captured = []
    for metadata in (first, second):
        cu, kv = impl._qfa_step_lengths(metadata, tokens)
        captured.append(
            impl._get_qfa_metadata(
                metadata,
                cu_seqlens_q=cu,
                seqused_kv=kv,
                max_seqlen_q=query_len,
                mask_mode=3,
                layout_q_descale=expected_layout,
            )
        )
    assert captured[0] is captured[1]
    assert spy.call_count == 1

    replay = replace(first, seq_lens_gpu=torch.tensor([65, 97]), qfa_shared_metadata_cache={}, qfa_metadata_cache={})
    desc = SimpleNamespace(num_tokens=tokens, num_reqs=2, max_query_len=query_len)
    plans.refresh(desc, {"a": replay, "b": replace(replay, qfa_metadata_cache={})})
    if metadata_in_graph:
        assert spy.call_count == 1
    else:
        assert spy.call_count == 2
        assert captured[0].tolist() == [0, query_len, tokens, 65, 97]


@pytest.mark.parametrize("shared", [False, True])
def test_qfa_discarded_capture_never_supplies_live_metadata(shared):
    first, second = (object.__new__(AscendC4MXFPAttentionBackendImpl) for _ in range(2))
    metadata = AscendMetadata(
        num_actual_tokens=5,
        query_start_loc_gpu=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([5], dtype=torch.int32),
        qfa_shared_metadata_cache={} if shared else None,
    )
    other = replace(metadata, qfa_metadata_cache={}) if shared else metadata
    scratch = metadata.qfa_shared_metadata_cache if shared else metadata.qfa_metadata_cache
    first._begin_qfa_layer(metadata)
    dry = first._qfa_step_lengths(metadata, 5)
    dry[0].zero_()
    dry[1].zero_()
    scratch["plan"] = object()
    second._begin_qfa_layer(other)
    assert second._qfa_step_lengths(other, 5) is dry
    first._begin_qfa_layer(metadata)
    live = first._qfa_step_lengths(metadata, 5)
    assert live[0].tolist() == [0, 5] and live[1].tolist() == [5]
    assert "plan" not in scratch
    second._begin_qfa_layer(other)
    assert second._qfa_step_lengths(other, 5) is live


def test_c8_rebuilds_slot_indices_on_reentry():
    from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl

    impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
    metadata = AscendMetadata(num_actual_tokens=1)
    impl._begin_qfa_layer(metadata)
    metadata.qfa_metadata_cache["k_scale_slots"] = object()
    impl._begin_qfa_layer(metadata)
    assert "k_scale_slots" not in metadata.qfa_metadata_cache


def test_explicit_qfa_graph_buffers_survive_reentry():
    impl = object.__new__(AscendC4MXFPAttentionBackendImpl)
    plan = object()
    metadata = AscendMetadata(num_actual_tokens=1, flashinfer_qfa_out={}, qfa_metadata_cache={"plan": plan})
    for _ in range(2):
        impl._begin_qfa_layer(metadata)
        assert metadata.qfa_metadata_cache["plan"] is plan
