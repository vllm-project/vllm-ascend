# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3 DFlash draft")
@pytest.mark.parametrize("pitch,dtype", [(2, torch.float16), (3, torch.bfloat16)])
@torch.inference_mode()
def test_dflash_window_replay(monkeypatch, pitch, dtype):
    pytest.importorskip("flash_attn_npu_3")
    from vllm_ascend.attention import flash_attention_v3 as fa3

    monkeypatch.setattr(fa3, "is_dflash_fa3_enabled", lambda _: True)
    enable_custom_op()
    device = torch.device("npu")
    width, page, window, boundary = 8, 128, 4096, 65536
    name = "model.layers.0.attn"
    impl = fa3.AscendFlashAttentionImpl(8, 128, 128**-0.5, 2, sliding_window=window)
    layer = NS(impl=impl, layer_name=name, _k_scale_float=1.0, _v_scale_float=1.0)
    config = NS(
        speculative_config=NS(draft_model_config=NS(hf_config=NS())),
        compilation_config=NS(cudagraph_capture_sizes=[], cudagraph_mode=None, static_forward_context={name: layer}),
        scheduler_config=NS(max_num_seqs=1),
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=NS(kv_cache_layout="LBHNC", get_resolved_kv_cache_layout=lambda: NS(name="LBHNC")),
    )
    builder = fa3.AscendFlashAttentionMetadataBuilder(NS(block_size=page, dtype=dtype), [name], config, device)

    last = boundary // page
    common = NS(
        num_reqs=1,
        max_query_len=width,
        num_actual_tokens=width,
        num_input_tokens=width,
        causal=True,
        pcp_partitioned=False,
        query_start_loc=torch.tensor([0, width], device=device, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, width], dtype=torch.int32),
        seq_lens=torch.tensor([boundary], device=device, dtype=torch.int32),
        block_table_tensor=torch.arange(last + 1, device=device, dtype=torch.int32)[None, :],
        slot_mapping=torch.full((width,), -1, device=device, dtype=torch.int32),
    )
    common.slot_mapping[0] = boundary
    meta = builder.build_for_cudagraph_capture(common)

    # With zero queries the result is the mean of the visible window.
    # At 64K the old marker leaves and the selected page's marker enters.
    storage = torch.zeros(last + 2, pitch, 2, page, 128, dtype=dtype, device=device)
    k_cache, v_cache = storage[:, 0], storage[:, 1]
    old = (boundary - window) // page
    v_cache[: old - 1].fill_(float("nan"))
    v_cache[old, :, 0] = 2 * window
    v_cache[last + 1, :, 0] = -window
    query = torch.zeros(width, 8, 128, dtype=dtype, device=device)
    key = torch.zeros(width, 2, 128, dtype=dtype, device=device)
    value = torch.zeros_like(key)
    value[0] = window
    output = torch.empty_like(query)

    def step():
        builder.update_draft_decode_metadata(meta)
        impl.forward(layer, query, key, value, (k_cache, v_cache), meta, output=output)

    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    for tail, block, marker in [(4, last, 1.0), (4, last + 1, -1.0), (8, last, 1.0), (0, last, 1.0)]:
        common.seq_lens.fill_(boundary + tail)
        common.block_table_tensor[0, -1] = block
        graph.replay()
        expected = torch.where(torch.arange(width) < width - tail, 2.0, marker)
        torch.testing.assert_close(
            output.cpu().float(), expected[:, None, None].expand(output.shape), atol=0.01, rtol=0
        )
