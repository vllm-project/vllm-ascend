# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import mega_gdn as mg


@pytest.mark.parametrize("columns", [48, 64, 96])
def test_nz_round_trip(columns):
    weight = torch.arange(32 * columns, dtype=torch.int8).view(32, columns)
    packed = mg.pack_decode_weight(weight)
    assert packed.shape == ((columns + 31) // 32, 2, 16, 32)
    unpacked = packed.permute(1, 2, 0, 3).reshape(32, -1)
    assert torch.equal(unpacked[:, :columns], weight)
    assert not unpacked[:, columns:].any()


@pytest.mark.parametrize("tp,expected", [(1, False), (2, True), (4, False)])
def test_layer_gate(monkeypatch, tp, expected):
    monkeypatch.setattr(mg, "get_ascend_config", lambda: NS(enable_mega_gdn_prefill=True, enable_mega_gdn_decode=True))
    monkeypatch.setattr(mg, "get_ascend_device_type", lambda: mg.AscendDeviceType.A3)
    layer = NS(
        hidden_size=5120,
        num_k_heads=16,
        num_v_heads=48,
        tp_size=tp,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        gqa_interleaved_layout=False,
        out_proj=NS(),
        vllm_config=NS(lora_config=None),
    )
    mg.configure_mega_gdn(layer)
    assert getattr(layer, "_use_mega_gdn", False) is expected


@pytest.mark.parametrize(
    "pages,offsets,ok",
    [
        ([2, 1], [0, 3, 5], True),
        ([0, 2], [0, 3, 5], False),
        ([1, 1], [0, 3, 5], False),
        ([1, 3], [0, 3, 5], False),
        ([1, 2], [0, 5, 5], False),
        ([1, 2], [0, 3, 4], False),
    ],
)
def test_prefill_pages(pages, offsets, ok):
    meta = NS(
        num_prefills=2,
        prefill_state_indices=torch.tensor(pages),
        prefill_query_start_loc=torch.tensor(offsets),
        prefill_has_initial_state=torch.tensor([False, True]),
    )
    result = mg._prefill_args(meta, 5, 3)
    assert (result is not None) is ok
    if ok:
        assert result[0].dtype == result[2].dtype == torch.int32
        assert result[1].dtype == torch.bool
        assert mg._prefill_args(meta, 5, 3) is result


def test_batch_dispatch(monkeypatch):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    layer = NS(_mega_prefill=True, _mega_decode=True, kv_cache=[None, torch.empty(1, dtype=torch.float32)])
    x = torch.empty((8, 1), dtype=torch.bfloat16)
    meta = NS(
        num_decodes=0,
        num_prefills=1,
        num_spec_decodes=0,
        non_spec_token_indx=None,
        num_prefill_tokens=8,
        num_spec_decode_tokens=8,
    )
    assert mg._phase(layer, meta, x) == "prefill"
    meta.checkpoint = object()
    assert mg._phase(layer, meta, x) is None
    meta.checkpoint = None
    meta.num_spec_decodes = 2
    assert mg._phase(layer, meta, x) is None
    meta.num_prefills = 0
    assert mg._phase(layer, meta, x) == "decode"
    meta.num_decodes = 1
    assert mg._phase(layer, meta, x) is None
    meta.num_spec_decodes = 0
    assert mg._phase(layer, meta, x) is None


@pytest.mark.parametrize("reduce", [True, False])
def test_decode_reduction(monkeypatch, reduce):
    x = torch.ones((4, 2), dtype=torch.bfloat16)
    meta = NS(
        num_decodes=0,
        num_prefills=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=4,
        spec_state_indices_tensor=torch.tensor([[3]]),
        spec_decode_metadata=NS(spec_causal_conv1d=NS(query_start_loc=torch.tensor([0, 4]))),
    )
    layer = NS(_mega_decode=True, kv_cache=[None] * 3, layer_norm_epsilon=1e-6, out_proj=NS(reduce_results=reduce))
    ctx = NS(no_compile_layers={"a": layer}, attn_metadata={"a": meta})
    monkeypatch.setattr(mg, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(mg, "_weights", lambda _: ((None,) * 3,) * 3 + ((),))
    monkeypatch.setattr(mg, "_nd", lambda a: a)
    monkeypatch.setattr(mg, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(mg, "maybe_save_kv_layer_to_connector", Mock())
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=NS(mega_gdn_decode=Mock(return_value=x))))
    collective = Mock(return_value=2 * x)
    monkeypatch.setattr(mg, "tensor_model_parallel_all_reduce", collective)
    assert torch.equal(mg._mega_gdn(x, "a"), 2 * x if reduce else x)
    assert collective.call_count == int(reduce)
