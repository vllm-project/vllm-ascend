# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline A3 test for DFlash without model weights or a server."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.compilation import backends
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend import ascend_config
from vllm_ascend.attention.backend_selector import _load_dflash_fa3
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3 DFlash draft")
@pytest.mark.parametrize(
    "width,kv_heads,dtype,windows",
    [(width, heads, torch.bfloat16, (4096,) * 5 + (None,)) for width in (4, 6) for heads in (1, 2, 4)]
    + [(8, 1, torch.float16, (None, 2048, 4096))],
)
@torch.inference_mode()
def test_graph_dynamic_lengths(width, kv_heads, dtype, windows, monkeypatch):
    try:
        backend = _load_dflash_fa3()
    except (ImportError, OSError) as exc:
        pytest.skip(f"Optional flash_attn_npu_3 extension unavailable: {exc}")

    enable_custom_op()
    torch.manual_seed(91)
    device = torch.device("npu")
    manager_page, page, dim = 4608 // kv_heads, 128, 128
    blocks = 29 * kv_heads
    query_heads = 4 * kv_heads
    capacity = blocks * manager_page
    scale = dim**-0.5
    rows = [(65530, 0), (65530, 131060), (65544, 101431), (131072, 65536), (65530, 0)]
    layers = {}
    for i, window in enumerate(windows):
        impl = backend.get_impl_cls()(query_heads, dim, scale, kv_heads, sliding_window=window)
        name = f"model.layers.{i}.self_attn.attn"
        layers[name] = NS(impl=impl, layer_name=name, _k_scale_float=1.0, _v_scale_float=1.0)
    spec = NS(
        num_speculative_tokens=width - 1,
        draft_model_config=NS(
            hf_config=NS(layer_types=["sliding_attention" if w else "full_attention" for w in windows])
        ),
    )
    spec.speculator_config = DFlashSpeculatorConfig(spec)
    config = NS(
        model_config=NS(get_total_num_hidden_layers=lambda: 0),
        compilation_config=NS(
            cudagraph_capture_sizes=[2 * width],
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            static_forward_context=layers,
        ),
        speculative_config=spec,
        scheduler_config=NS(max_num_seqs=2),
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=NS(kv_cache_layout="LBHNC", get_resolved_kv_cache_layout=lambda: NS(name="LBHNC")),
    )
    group = AttentionGroup(backend, list(layers), NS(block_size=manager_page), 0)
    group.kernel_block_size = page
    group.kernel_block_offsets = torch.arange(manager_page // page, dtype=torch.int32, device=device)
    group.kernel_block_table = torch.empty(1, 2, capacity // page, device=device, dtype=torch.int32)
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", NS(enable_dflash_fa3=True))
    with backends.set_model_tag("dflash_head"):
        builder = group.backend.get_builder_cls()(NS(block_size=page, dtype=dtype), group.layer_names, config, device)
    group.metadata_builders = [builder]
    assert group.supports_draft_decode_metadata_update
    assert len(builder.scheduler_specs) == len(set(windows))
    tables = torch.arange(2 * blocks, dtype=torch.int32, device=device).view(2, -1)
    swap = tables.flip(0)
    lengths = torch.tensor(rows, device=device, dtype=torch.int32)
    live = lengths[0].clone()
    slots = torch.full((2 * width,), -1, dtype=torch.int32, device=device)
    common = NS(
        num_reqs=2,
        max_query_len=width,
        num_actual_tokens=2 * width,
        num_input_tokens=2 * width,
        pcp_partitioned=False,
        seq_lens=live,
        causal=True,
        block_table_tensor=group.map_to_kernel_block_table(tables),
        slot_mapping=slots,
    )
    meta = builder.build_for_cudagraph_capture(common)
    by_layer = dict.fromkeys(layers, meta)
    q = torch.randn(len(layers), 2 * width, query_heads, dim, dtype=dtype)
    data = torch.randn(2, capacity, 2, kv_heads, dim, dtype=dtype)
    data[:, :, 1, :, :4] = torch.linspace(-2, 2, capacity)[None, :, None, None]
    data[0, :, 1, :, 4:8] = 1
    data[1, :, 1, :, 4:8] = -1
    # Match the packed K/V pages and the extra QFA alignment segment.
    pages = data.view(-1, page, 2, kv_heads, dim).permute(0, 2, 3, 1, 4)
    storage = torch.empty(len(pages), 3, kv_heads, page, dim, dtype=dtype, device=device)
    storage[:, :2].copy_(pages)
    cache = [(b[:, 0], b[:, 1]) for b in [storage] + [storage.clone() for _ in windows[1:]]]
    # Poison complete SWA pages preceding the first live window. A full
    # attention layer must still read its own unaffected historical pages.
    for window, (_, value) in zip(windows, cache):
        if window is not None:
            retired = (rows[0][0] - width - (window - 1)) // page
            value[:retired].fill_(float("nan"))
    # Write one live query row through the same scatter used for draft inserts.
    # Other slots stay padded. Write the original values back so reference
    # attention stays identical even when page rows are subsequently swapped.
    slots[0] = page + 2
    write = torch.zeros(2 * width, 2, kv_heads, dim, dtype=dtype, device=device)
    write[0].copy_(data[0, page + 2].to(device))
    for key, value in cache:
        key[1, :, 2].zero_()
        value[1, :, 2].zero_()
    queries = q.to(device)
    outputs = torch.empty_like(queries)

    def step(meta, by_layer):
        group.update_draft_decode_metadata(by_layer)
        for index, layer in enumerate(layers.values()):
            layer.impl.forward(
                layer, queries[index], write[:, 0], write[:, 1], cache[index], meta, output=outputs[index]
            )

    torch.npu.synchronize()
    with torch.npu.stream(torch.npu.Stream()):
        for _ in range(3):
            step(meta, by_layer)
        graph = torch.npu.NPUGraph()
        tiling = dict(meta.scheduler_metadata)
        with torch.npu.graph(graph):
            step(meta, by_layer)
        assert all(meta.scheduler_metadata[k] is buf for k, buf in tiling.items())
        del tiling
        # The manager discards the capture closure when it moves to the
        # next graph bucket. Both graphs must keep reading stable constants.
        smaller = builder.build_for_cudagraph_capture(
            NS(**{**vars(common), "num_reqs": 1, "num_actual_tokens": width, "num_input_tokens": width})
        )
        assert smaller.query_start_loc.data_ptr() == meta.query_start_loc.data_ptr()
        assert smaller.block_tables.data_ptr() != meta.block_tables.data_ptr()
        del smaller, step, by_layer, meta
        saved = []
        for index in range(len(rows)):
            live.copy_(lengths[index])
            group.map_to_kernel_block_table(swap if index == 2 else tables)
            graph.replay()
            saved.append(outputs.clone())
        torch.npu.synchronize()

    for key, value in cache:
        torch.testing.assert_close(key[1, :, 2].cpu(), data[0, page + 2, 0], rtol=0, atol=0)
        torch.testing.assert_close(value[1, :, 2].cpu(), data[0, page + 2, 1], rtol=0, atol=0)
    for index, pair in enumerate(rows):
        observed = saved[index].cpu().float()
        for row, end in enumerate(pair):
            if not end:
                continue
            source = 1 - row if index == 2 else row
            sl = slice(row * width, (row + 1) * width)
            for layer, window in enumerate(windows):
                start = max(0, end - width - (window - 1)) if window is not None else 0
                key, value = data[source, start:end].float().unbind(1)
                query = q[layer, sl].float().view(width, kv_heads, 4, dim)
                scores = torch.einsum("qhgd,khd->qhgk", query, key) * scale
                if window is not None:
                    distance = torch.arange(end - width, end)[:, None] - torch.arange(start, end)
                    scores.masked_fill_(((distance < 0) | (distance >= window))[:, None, None], -torch.inf)
                ref = torch.einsum("qhgk,khd->qhgd", scores.softmax(-1), value).reshape(width, query_heads, dim)
                torch.testing.assert_close(observed[layer, sl], ref, atol=0.003, rtol=0.015)
