# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_op import A5DeviceAdaptor, DeviceOperator
from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@torch.inference_mode()
def test_qsa_v_scale_reload_replays_cache_write(monkeypatch):
    """Replay a one-token decode KV write after changing the V calibration."""
    if DeviceOperator is not A5DeviceAdaptor:
        pytest.skip("MXFP8 QSA requires A5")
    torch.npu.set_device(0)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda self: None)
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.qsa_kv_format = QSAKVCacheFormat.MXFP8_C8
    layer.num_kv_heads, layer.head_dim = 1, 256
    layer._qsa_model_dtype = torch.bfloat16
    layer.attn = torch.nn.Module()
    scale = torch.full((256,), 127, dtype=torch.uint8, device="npu")
    layer.attn.register_parameter("v_cache_scale", torch.nn.Parameter(scale, requires_grad=False))
    layer.process_weights_after_loading()
    cache = (
        torch.empty((1, 128, 1, 256), dtype=torch.float8_e4m3fn, device="npu"),
        torch.empty((1, 128, 1, 256), dtype=torch.float8_e4m3fn, device="npu"),
        torch.empty((1, 128, 1, 8), dtype=torch.uint8, device="npu"),
        torch.empty((1, 2, 1, 512), dtype=torch.uint8, device="npu"),
    )
    layer.bind_kv_cache(cache)
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(num_blocks=1),
        compilation_config=SimpleNamespace(static_forward_context={"qsa": layer}),
    )
    NPUModelRunner._fill_c8_mxfp_v_scale_caches(runner)
    token = torch.ones((1, 1, 256), dtype=torch.bfloat16, device="npu")
    slots = torch.zeros(1, dtype=torch.int64, device="npu")
    impl = qsa.AscendQSAImpl.__new__(qsa.AscendQSAImpl)

    def write():
        impl.do_kv_cache_update(layer, token, token, cache, slots)

    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        write()
        with torch.npu.graph(graph, stream=stream):
            write()
        graph.replay()
        row = cache[1][0, 0].view(torch.uint8)
        before = row.cpu()
        layer.attn.v_cache_scale.fill_(128)
        layer.process_weights_after_loading()
        NPUModelRunner.refresh_c8_mxfp_v_scale_cpu_copies(runner, kv_resident=True)
        slots.fill_(1)
        graph.replay()
        replay = cache[1][0, 1].view(torch.uint8).cpu()
        slots.fill_(2)
        write()
        eager = cache[1][0, 2].view(torch.uint8).cpu()
        assert not torch.equal(before, eager)
        assert torch.equal(replay, eager)
        assert torch.all(cache[3].cpu() == 128)
