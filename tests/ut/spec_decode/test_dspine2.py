# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd.

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.spec_decode.dspine import speculator as upstream

from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAKVCacheFormat,
    QSAStaticInt8VParameters,
    quantize_qsa_rows,
    quantize_qsa_values,
    read_qsa_rows,
)
from vllm_ascend.worker.v2.spec_decode import _UPSTREAM_TO_ASCEND_SPECULATOR


@pytest.mark.skipif(not hasattr(upstream, "DSpine2GraphManager"), reason="Requires vLLM DSpine2 draft graphs")
@pytest.mark.parametrize("fail", [False, True])
def test_dspine2_capture_restores_communicator(monkeypatch, fail):
    from contextlib import contextmanager, nullcontext

    from vllm_ascend.worker.v2.spec_decode.dspine import speculator as ascend

    events = []

    @contextmanager
    def switch():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def capture(manager, worker):
        events.append("capture")
        if fail:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(ascend, "communicator_switch", switch)
    monkeypatch.setattr(upstream.DSpine2GraphManager, "capture_draft", capture)
    cls = ascend.AscendDSpine2Speculator.graph_manager_cls
    assert issubclass(cls, ascend.AscendGraphManagerMixin)
    with pytest.raises(RuntimeError, match="capture failed") if fail else nullcontext():
        object.__new__(cls).capture_draft(Mock(_qsa_layers={}, _gdn_layers={}))
    assert events == ["enter", "capture", "exit"]


@pytest.mark.skipif(not hasattr(upstream, "DSpine2GraphManager"), reason="Requires vLLM DSpine2 draft graphs")
@pytest.mark.parametrize("replace", ["key", "value", "k_scale", "v_scale", "table", "state"])
def test_dspine2_graph_declines_rebound_c8_storage(monkeypatch, replace):
    from contextlib import nullcontext

    from vllm_ascend.worker.v2.spec_decode.dspine import speculator as ascend

    cache = [torch.zeros(2, 128, 1, 256, dtype=torch.int8) for _ in range(2)]
    cache.append(torch.ones(2, 1, 128, 1))
    attn = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8, kv_cache=cache, fa_v=SimpleNamespace(scale=torch.ones(1, 256))
    )
    tables = [torch.ones(2, 4, dtype=torch.int32)]
    state = [None, torch.ones(2, 32)]
    worker = Mock(
        _qsa_layers={23: attn},
        _gdn_layers={34: SimpleNamespace(kv_cache=state)},
        _kv_group_by_qsa_lid={23: 0},
        block_tables=SimpleNamespace(input_block_tables=tables),
    )
    monkeypatch.setattr(ascend, "communicator_switch", nullcontext)
    monkeypatch.setattr(upstream.DSpine2GraphManager, "capture_draft", Mock())
    replay = Mock(return_value=True)
    monkeypatch.setattr(upstream.DSpine2GraphManager, "replay_draft", replay)
    manager = object.__new__(ascend.DSpine2AclGraphManager)
    manager.capture_draft(worker)
    tables[0].zero_()
    assert manager.replay_draft(2, {})
    if replace == "v_scale":
        attn.fa_v.scale = attn.fa_v.scale.clone()
    elif replace == "table":
        tables[0] = tables[0].clone()
    elif replace == "state":
        state[1] = state[1].clone()
    else:
        index = ["key", "value", "k_scale"].index(replace)
        cache[index] = cache[index].clone()
    assert not manager.replay_draft(2, {})
    replay.assert_called_once()


@pytest.mark.skipif(not hasattr(upstream, "DSpine2Speculator"), reason="Requires vLLM DSpine2 support")
def test_dspine2_eager_draft_preserves_target_graph(monkeypatch):
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    from vllm_ascend.worker.v2 import spec_decode

    name = f"{upstream.__name__}.DSpine2Speculator"
    cls = resolve_obj_by_qualname(_UPSTREAM_TO_ASCEND_SPECULATOR[name])
    target = SimpleNamespace(mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    config = SimpleNamespace(
        compilation_config=target,
        speculative_config=SimpleNamespace(
            enforce_eager=True, speculator_config=SimpleNamespace(speculator_class=name)
        ),
    )
    factory = Mock(return_value=object.__new__(cls))
    monkeypatch.setattr(spec_decode, "resolve_obj_by_qualname", lambda _: factory)
    worker = spec_decode.init_speculator(config, torch.device("cpu"))
    worker.speculative_config = config.speculative_config
    worker.init_cudagraph_manager(target.cudagraph_mode)
    worker.capture()
    assert factory.call_args.args[0].compilation_config.mode == CompilationMode.NONE
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


def test_dspine2_is_registered_to_ascend_speculator():
    first = "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpineSpeculator"
    assert _UPSTREAM_TO_ASCEND_SPECULATOR[first] == (
        "vllm_ascend.worker.v2.spec_decode.dspine.speculator.AscendDSpineSpeculator"
    )
    qualname = "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpine2Speculator"
    assert _UPSTREAM_TO_ASCEND_SPECULATOR[qualname] == (
        "vllm_ascend.worker.v2.spec_decode.dspine.speculator.AscendDSpine2Speculator"
    )


@pytest.mark.skipif(not hasattr(upstream, "DSpine2Speculator"), reason="Requires vLLM DSpine2 support")
def test_dspine2_uses_upstream_worker_and_ascend_reader():
    name = f"{upstream.__name__}.DSpine2Speculator"
    cls = resolve_obj_by_qualname(_UPSTREAM_TO_ASCEND_SPECULATOR[name])
    assert issubclass(cls, upstream.DSpine2Speculator)
    assert cls.propose is upstream.DSpine2Speculator.propose
    assert cls._update_gdn_history is upstream.DSpine2Speculator._update_gdn_history
    worker = object.__new__(cls)
    md = SimpleNamespace(
        spec_sequence_masks=torch.tensor([True, False, True]),
        spec_state_indices_tensor=torch.tensor([[2, 3], [5, 6]]),
        non_spec_state_indices_tensor=torch.tensor([7]),
    )
    slots = worker._gdn_state_slots(md, torch.tensor([2, 4, 1]))
    assert slots.tolist() == [3, 7, 5]


@pytest.mark.skipif(not hasattr(upstream, "DSpine2Speculator"), reason="Requires vLLM DSpine2 support")
def test_upstream_qsa_mapping_reads_ascend_main_cache():
    name = f"{upstream.__name__}.DSpine2Speculator"
    worker = object.__new__(resolve_obj_by_qualname(_UPSTREAM_TO_ASCEND_SPECULATOR[name]))
    worker.device = torch.device("cpu")
    key = torch.arange(3 * 128).view(3, 128, 1, 1).expand(-1, -1, -1, 256).bfloat16().contiguous()
    attn = SimpleNamespace(layer_name="qsa", kv_cache=(key, -key), qsa_kv_format=QSAKVCacheFormat.BF16)
    worker._qsa_layers = {23: attn}
    config = SimpleNamespace(group_id_by_layer={"qsa.indexer": 0, "qsa": 1})
    tables = SimpleNamespace(input_block_tables=[None, torch.tensor([[2, 1], [0, 3]])], block_sizes=[4, 128])
    worker.set_attn(None, config, tables, None, None, [])
    read = worker._make_qsa_kv_reader(2)
    k, v = read(23, torch.tensor([[127, 128, 129], [0, 128, 256]]), torch.tensor([2, 3]))
    expected = torch.stack((key[2, 127], key[1, 0]))
    torch.testing.assert_close(k[0, :2], expected)
    torch.testing.assert_close(v[0, :2], -expected)
    assert not k[0, 2].any() and not k[1].any()
    assert not v[0, 2].any() and not v[1].any()


@pytest.mark.skipif(not hasattr(upstream, "DSpine2Speculator"), reason="Requires vLLM DSpine2 support")
@pytest.mark.parametrize("accepted", [True, False])
def test_sparse_reader_dispatch(monkeypatch, accepted):
    from vllm_ascend.worker.v2.spec_decode.dspine import speculator

    worker = object.__new__(speculator.AscendDSpine2Speculator)
    slots = SimpleNamespace(device=SimpleNamespace(type="npu"))
    valid = torch.tensor([True])
    attn = SimpleNamespace(kv_cache=(torch.empty(2, 128, 1, 256),))
    fused = Mock(return_value=(1, 2) if accepted else None)
    indices = Mock(return_value=(3, 4, 5))
    eager = Mock(return_value=(6, 7))
    monkeypatch.setattr(speculator, "HAS_TRITON", True)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.qwen4_exp.union_cache", SimpleNamespace(gather_qsa_rows=fused)
    )
    monkeypatch.setattr(upstream, "qsa_page_indices", indices)
    monkeypatch.setattr(speculator, "read_qsa_rows", eager)
    result = worker._read_qsa_rows(attn, slots, valid)
    fused.assert_called_once_with(attn, slots, valid)
    if accepted:
        assert result == (1, 2)
        indices.assert_not_called()
        eager.assert_not_called()
    else:
        assert result == (6, 7)
        indices.assert_called_once_with(slots, valid, 2, 128)
        eager.assert_called_once_with(attn, 3, 4, 5)


def _row(token=0):
    return torch.tensor([[1]]), torch.tensor([[token]]), torch.zeros(1, 1, 1, 1, dtype=torch.bool)


def test_reject_mx():
    attn = SimpleNamespace(qsa_kv_format=QSAKVCacheFormat.MXFP4_C4)
    with pytest.raises(NotImplementedError, match="BF16 and INT8 C8"):
        read_qsa_rows(attn, *_row())


@pytest.mark.parametrize("hnd", [True, False])
def test_ascend_int8_c8_reader_dequantizes_k_and_v(hnd):
    key_cache = torch.zeros((3, 1, 128, 256), dtype=torch.int8)
    value_cache = torch.zeros_like(key_cache)
    key_scales = torch.ones((3, 1, 128, 1), dtype=torch.float32)
    key_cache[1, 0, 0] = 2
    value_cache[1, 0, 0] = 3
    key_scales[1, 0, 0, 0] = 0.5
    v_scale = torch.full((1, 256), 0.25, dtype=torch.float32)
    if not hnd:
        key_cache, value_cache = key_cache.transpose(1, 2), value_cache.transpose(1, 2)
    attn = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8,
        kv_cache=(key_cache, value_cache, key_scales if hnd else key_scales.squeeze(-1)),
        num_kv_heads=1,
        head_dim=256,
        fa_v=SimpleNamespace(scale=v_scale),
    )
    k, v = read_qsa_rows(
        attn,
        torch.tensor([[1, 1, 2, 1]]),
        torch.tensor([[0, 1, 0, 0]]),
        torch.tensor([False, False, False, True])[:, None, None],
    )
    torch.testing.assert_close(k[0, 0, 0], torch.full((256,), 1.0, dtype=torch.bfloat16))
    torch.testing.assert_close(v[0, 0, 0], torch.full((256,), 0.75, dtype=torch.bfloat16))
    assert torch.equal(k[0, 3, 0], torch.zeros_like(k[0, 3, 0]))


@pytest.mark.parametrize("hnd", [True, False])
def test_bf16_page_boundaries_and_padding(hnd):
    key = torch.arange(3 * 128 * 2 * 2).reshape(3, 128, 2, 2).bfloat16()
    value = -key
    cache = (key.transpose(1, 2), value.transpose(1, 2)) if hnd else (key, value)
    attn = SimpleNamespace(qsa_kv_format=QSAKVCacheFormat.BF16, kv_cache=cache)
    k, v = read_qsa_rows(
        attn,
        torch.tensor([[1, 2, 2, 1]]),
        torch.tensor([[127, 0, 0, 1]]),
        torch.tensor([False, False, True, True])[:, None, None],
    )
    torch.testing.assert_close(k[0, :2], torch.stack((key[1, 127], key[2, 0])))
    torch.testing.assert_close(v, -k)
    assert not k[0, 2:].any()
    assert key[1, 1].any()


@pytest.mark.parametrize("scale", [None, torch.ones(256, 1)])
def test_missing_or_unprocessed_v_scale(scale):
    cache = torch.zeros(2, 128, 1, 256, dtype=torch.int8)
    attn = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8, kv_cache=(cache, cache), fa_v=SimpleNamespace(scale=scale)
    )
    with pytest.raises(ValueError, match="fa_v.scale"):
        read_qsa_rows(attn, *_row())


@pytest.mark.parametrize("tp_size", [1, 2])
def test_c8_modelslim_channel_scales(tp_size):
    scales = torch.linspace(0.01, 0.02, 512).reshape(512, 1)
    for rank in range(tp_size):
        fa_v = QSAStaticInt8VParameters(2, 256, tp_size, rank)
        fa_v.load_scale(fa_v.scale, scales)
        fa_v.process_weights_after_loading()
        local = scales.reshape(2, 256).chunk(tp_size)[rank]
        values = torch.arange(256).float().remainder(80).view(1, 1, 256) * local[None]
        keys = values * 2
        k, ks = quantize_qsa_rows(keys)
        v = quantize_qsa_values(values, local)
        cache = torch.zeros(2, 128, 2 // tp_size, 256, dtype=torch.int8)
        key, value = cache.clone(), cache.clone()
        key[1, 7], value[1, 7] = k[0], v[0]
        k_scale = torch.zeros(2, 2 // tp_size, 128, 1)
        k_scale[1, :, 7, 0] = ks[0]
        attn = SimpleNamespace(kv_cache=(key, value, k_scale), fa_v=fa_v, qsa_kv_format=QSAKVCacheFormat.INT8_C8)
        actual_k, actual_v = read_qsa_rows(attn, *_row(7))
        torch.testing.assert_close(actual_k[0], (k.float() * ks[..., None]).bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(actual_v[0], (v.float() * local).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("scales", [torch.ones(2, 128, 2), torch.ones(2, 2, 128).half(), torch.ones(1, 2, 128)])
def test_c8_rejects_invalid_key_scale_pages(scales):
    key = torch.zeros(2, 128, 2, 256, dtype=torch.int8)
    attn = SimpleNamespace(
        kv_cache=(key, key, scales),
        qsa_kv_format=QSAKVCacheFormat.INT8_C8,
        fa_v=SimpleNamespace(scale=torch.ones(2, 256)),
    )
    with pytest.raises(ValueError, match="INT8 K scales"):
        read_qsa_rows(attn, *_row())
