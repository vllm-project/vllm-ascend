# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


def _warm_qsfa(monkeypatch, *, decode):
    from tilelang.jit import JITImpl

    from vllm_ascend.ops.tilelang.qsfa.packed_fp8_attention import PackedQsfa
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    layer = SimpleNamespace(scale=0.0625, qk_rope_head_dim=0, is_kimi_k31=False)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kernel = PackedQsfa(device, decode=decode)
        kernel.register_warmup(scale=layer.scale)
    registry.warmup()
    monkeypatch.setattr(JITImpl, "compile", lambda *args, **kwargs: pytest.fail("unexpected QSFA compilation"))
    return kernel, layer


def _inputs(rows, pages, rng, device):
    query = torch.randn(rows, 64, 512, dtype=torch.bfloat16, generator=rng).to(device)
    values = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    scales = torch.rand(pages, 128, 4, generator=rng) + 0.5
    packed = torch.cat((values.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
    return query, packed.view(torch.float8_e4m3fn).unsqueeze(2).to(device)


def _metadata(ends, lengths, table, indices, *, decode):
    return SimpleNamespace(
        num_actual_tokens=ends[-1],
        num_prefills=0 if decode else len(ends),
        num_decode_tokens=ends[-1] if decode else 0,
        pcp_partitioned=not decode,
        max_seq_len=max(lengths),
        cum_query_lens=torch.tensor(ends, dtype=torch.int32, device=indices.device),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device=indices.device),
        block_table=table.to(indices.device),
        indices=indices,
    )


def _run(kernel, layer, query, kv, meta):
    output = kernel.run(
        query, kv, meta.indices, meta.block_table, meta.cum_query_lens, meta.seq_lens, layer.scale, meta
    )
    assert output is not None
    return output


def _check_native(layer, query, kv, meta, output):
    from vllm_ascend.device.device_op import DeviceOperator

    valid = meta.num_actual_tokens
    expected = DeviceOperator.execute_sparse_flash_attention_process(
        layer, query[:valid], None, (kv,), meta.indices[:valid], meta, meta.cum_query_lens, meta.seq_lens
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_qsfa_decode_reuses_tail_across_pool_boundary(monkeypatch):
    kernel, layer = _warm_qsfa(monkeypatch, decode=True)
    device = kernel.device
    rng = torch.Generator().manual_seed(531)
    query, kv = _inputs(1, 17, rng, device)
    table = torch.randperm(17, dtype=torch.int32, generator=rng).unsqueeze(0).to(device)
    selection = torch.full((1, 1, 2176), -1, dtype=torch.int32, device=device)
    selection[0, 0, :2051] = torch.arange(2051, dtype=torch.int32, device=device)
    for width, visible in ((2051, 2051), (2176, 2052)):
        metadata = _metadata([1], [visible], table, selection[..., :width], decode=True)
        _run(kernel, layer, query, kv, metadata)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = _run(kernel, layer, query, kv, metadata)
        query.neg_()
        graph.replay()
        _check_native(layer, query, kv, metadata, output)


def _prefill_metadata(ends, lengths, table, rows, device):
    indices = torch.full((rows, 1, 2051), -1, dtype=torch.int32)
    start = 0
    for end, length in zip(ends, lengths):
        for row in range(start, end):
            visible = length - end + row + 1
            indices[row, 0, :visible] = torch.arange(visible, dtype=torch.int32)
        start = end
    return _metadata(ends, lengths, table, indices.to(device), decode=False)


@torch.inference_mode()
def test_qsfa_prefill_piecewise_reloads_metadata_at_mla_break(monkeypatch):
    from vllm.compilation import breakable_cudagraph
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.ops.mla import mla_forward
    from vllm_ascend.utils import weak_ref_tensor

    kernel, layer = _warm_qsfa(monkeypatch, decode=False)
    device = kernel.device
    monkeypatch.setattr(torch.cuda, "CUDAGraph", torch.npu.NPUGraph)
    monkeypatch.setattr(breakable_cudagraph, "weak_ref_tensor", weak_ref_tensor)

    def forward(layer_name, query, kv_cache, metadata, output):
        output.copy_(_run(kernel, layer, query, kv_cache[0], metadata))

    def forward_context(metadata):
        return ForwardContext(
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            no_compile_layers={"qsfa": layer},
            attn_metadata={"qsfa": metadata},
            slot_mapping={},
        )

    rng = torch.Generator().manual_seed(532)
    rows = 8
    table = torch.arange(8, dtype=torch.int32).view(2, 4)
    with torch.npu.stream(torch.npu.Stream()):
        query, kv = _inputs(rows, table.numel(), rng, device)
        first = _prefill_metadata((3, 7), (383, 385), table, rows, device)
        second = _prefill_metadata((1, 6), (511, 450), table.flip(0), rows, device)
        layer.mla_attn = SimpleNamespace(layer_name="qsfa", kv_cache=(kv,), impl=SimpleNamespace(forward=forward))
        static_query = query.clone()
        output = torch.empty_like(query)
        graph = breakable_cudagraph.BreakableCUDAGraphCapture()
        with override_forward_context(forward_context(first)), graph:
            static_query.copy_(query)
            mla_forward(static_query, output, "qsfa")
            result = output.clone()
        assert graph.num_eager_breaks == 1
        for metadata in (second, first):
            with override_forward_context(forward_context(metadata)):
                graph.replay()
            valid = metadata.num_actual_tokens
            _check_native(layer, query, kv, metadata, result[:valid])
            padding = result[valid:]
            torch.testing.assert_close(padding, torch.zeros_like(padding), rtol=0, atol=0)
