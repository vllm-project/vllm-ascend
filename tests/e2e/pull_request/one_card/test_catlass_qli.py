# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from types import SimpleNamespace

import pytest
import torch


def _shared_forward(monkeypatch):
    from vllm.config import CUDAGraphMode

    from vllm_ascend.attention import catlass_qli

    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    monkeypatch.setattr(catlass_qli, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(catlass_qli, "get_forward_context", lambda: context)
    return context


def _inputs(query_lengths, key_lengths, *, page_strided=False):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    import torch_npu

    torch.manual_seed(42)
    rows = sum(query_lengths)
    pages = (max(key_lengths) + 127) // 128
    q, sq = torch_npu.npu_dynamic_mx_quant(
        torch.randn(rows * 32, 128, device="npu", dtype=torch.bfloat16), dst_type=torch.float8_e4m3fn
    )
    k, sk = torch_npu.npu_dynamic_mx_quant(
        torch.randn(pages * 128, 128, device="npu", dtype=torch.bfloat16), dst_type=torch.float8_e4m3fn
    )
    q = q.view(rows, 32, 128)
    sq = sq.view(torch.float8_e8m0fnu).view(rows, 32, 2, 2)
    k = k.view(pages, 128, 1, 128)
    sk = sk.view(torch.float8_e8m0fnu).view(pages, 128, 1, 2, 2)
    if page_strided:
        # Match V2 hybrid cache: K and E8M0 scales share each physical page.
        page_bytes = 128 * (128 + 4) + 512
        raw = torch.empty(pages * page_bytes, dtype=torch.uint8, device="npu")
        key = torch.as_strided(raw, k.shape, (page_bytes, 128, 128, 1)).view(k.dtype)
        scale = torch.as_strided(raw, sk.shape, (page_bytes, 4, 4, 2, 1), 128 * 128).view(sk.dtype)
        key.view(torch.uint8).copy_(k.view(torch.uint8))
        scale.view(torch.uint8).copy_(sk.view(torch.uint8))
        k, sk = key, scale
    weights = torch.randn(rows, 32, device="npu", dtype=torch.float32) * 0.1
    starts = torch.tensor([0, *torch.tensor(query_lengths).cumsum(0).tolist()], dtype=torch.int32, device="npu")
    table = torch.stack([torch.randperm(pages) for _ in query_lengths]).int().npu()
    metadata = SimpleNamespace(
        query_start_loc=starts,
        actual_seq_lengths_key=torch.tensor(key_lengths, dtype=torch.int32, device="npu"),
        block_table=table,
    )
    return q, sq, weights, (k, sk), metadata


def _reference_check(indices, inputs):
    q, sq, weights, (k, sk), meta = inputs
    indices = indices.cpu().squeeze(1)

    # Independent FP32 reference from the actual MXFP8 bytes, including scales.
    def dequant(x, scales):
        scales = torch.pow(2.0, scales.view(torch.uint8).cpu().float() - 127)
        return (x.cpu().float().reshape(-1, 4, 32) * scales.reshape(-1, 4, 1)).reshape(-1, 128)

    q = dequant(q, sq).reshape(-1, 32, 128)
    k = dequant(k, sk)
    weights = weights.cpu()
    starts, lengths, table = meta.query_start_loc.cpu(), meta.actual_seq_lengths_key.cpu(), meta.block_table.cpu()
    for batch in range(len(lengths)):
        start, end = int(starts[batch]), int(starts[batch + 1])
        for row in range(start, end):
            visible = int(lengths[batch]) - (end - row) + 1
            valid = indices[row][indices[row] >= 0].long()
            assert len(valid) == min(2048, max(0, visible))
            assert len(valid.unique()) == len(valid)
            assert bool((valid < visible).all())
            if not len(valid):
                continue
            if end - start > 128 and row not in (start, start + 1, (start + end) // 2, end - 1):
                continue
            logical = torch.arange(visible)
            physical = table[batch, logical // 128].long() * 128 + logical % 128
            scores = ((q[row] @ k[physical].T).relu() * weights[row, :, None]).sum(0)
            selected = scores[valid].sort(descending=True).values
            expected = scores.topk(len(valid)).values
            # The supplied optimized kernel uses a BF16 QK/head-FMA handoff.
            # Check selected scores, not arbitrary index ordering across ties.
            torch.testing.assert_close(selected, expected, rtol=0.02, atol=0.05)
    assert bool((indices[int(starts[-1]) :] == -1).all())


@pytest.mark.parametrize(
    "query_lengths,key_lengths",
    [((6,), (3072,)), ((1, 1), (4096, 257)), ((1, 7, 6), (4096, 513, 128)), ((65,), (40000,)), ((2048,), (40960,))],
)
@pytest.mark.parametrize("page_strided", [False, True])
def test_catlass_qli_causal(query_lengths, key_lengths, page_strided):
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs(query_lengths, key_lengths, page_strided=page_strided)
    q, sq, weights, cache, metadata = inputs
    indices = try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata)
    assert indices is not None, "Expected actual CATLASS dispatch"
    torch.npu.synchronize()
    _reference_check(indices, inputs)


def test_catlass_qli_graph_replays_live_lengths():
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs((3, 3), (4096, 4000), page_strided=True)
    q, sq, weights, cache, metadata = inputs

    def run():
        result = try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata)
        assert result is not None
        return result

    warmup = torch.npu.Stream()
    warmup.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warmup):
        run()
    torch.npu.current_stream().wait_stream(warmup)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    for starts, lengths in (([0, 0, 6], [0, 4096]), ([0, 1, 2], [128, 257])):
        metadata.query_start_loc.copy_(torch.tensor(starts, dtype=torch.int32, device="npu"))
        metadata.actual_seq_lengths_key.copy_(torch.tensor(lengths, dtype=torch.int32, device="npu"))
        weights.mul_(0.8)
        graph.replay()
        torch.npu.synchronize()
        _reference_check(output, inputs)


@pytest.mark.parametrize("pcp", [False, True])
def test_catlass_qli_shares_plan_and_replays_live_lengths(monkeypatch, pcp):
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs((3, 3), (4096, 4000), page_strided=True)
    q, sq, weights, cache, metadata = inputs
    metadata.uses_pcp_sharded_layout = pcp
    context = _shared_forward(monkeypatch)
    planner = importlib.import_module("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_plan")
    original = planner.run_qli_v2_metadata_plan
    calls = []

    def counted(plan, **kwargs):
        calls.append(plan)
        return original(plan, **kwargs)

    monkeypatch.setattr(planner, "run_qli_v2_metadata_plan", counted)

    def run():
        return [
            try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata, layer_name=f"layer.{i}")
            for i in range(3)
        ]

    for _ in range(2):
        before = len(calls)
        outputs = run()
        torch.npu.synchronize()
        assert len(calls) == before + 1
        for output in outputs:
            _reference_check(output, inputs)
    assert len({id(plan) for plan in calls}) == 2
    before = len(calls)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run()
    assert len(calls) == before + 1, "Capture must contain its own planner, shared by three consumers"
    for starts, lengths in (([0, 0, 6], [0, 4096]), ([0, 1, 2], [128, 257])):
        metadata.query_start_loc.copy_(torch.tensor(starts, dtype=torch.int32, device="npu"))
        metadata.actual_seq_lengths_key.copy_(torch.tensor(lengths, dtype=torch.int32, device="npu"))
        weights.mul_(0.8)
        graph.replay()
        torch.npu.synchronize()
        for output in outputs:
            _reference_check(output, inputs)
    # Retaining the forward cache must not make a later graph reuse this graph's producer.
    another = torch.npu.NPUGraph()
    before = len(calls)
    with torch.npu.graph(another):
        other_outputs = run()
    assert len(calls) == before + 1
    another.replay()
    torch.npu.synchronize()
    _reference_check(other_outputs[0], inputs)
    metadata.actual_seq_lengths_key.fill_(512)
    graph.replay()
    torch.npu.synchronize()
    _reference_check(outputs[0], inputs)
    assert context.catlass_qli_metadata_plans


def test_catlass_qli_shared_plan_isolates_streams(monkeypatch):
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs((1, 1), (4096, 257), page_strided=True)
    q, sq, weights, cache, metadata = inputs
    context = _shared_forward(monkeypatch)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    outputs = []
    for i, stream in enumerate(streams):
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            outputs.append(
                try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata, layer_name=f"layer.{i}")
            )
    torch.npu.synchronize()
    assert len(context.catlass_qli_metadata_plans) == 2
    for output in outputs:
        _reference_check(output, inputs)


def test_catlass_qli_shared_plan_keeps_layer_data_independent(monkeypatch):
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs((65,), (40000,), page_strided=True)
    q, sq, weights, cache, metadata = inputs
    metadata.uses_pcp_sharded_layout = True
    context = _shared_forward(monkeypatch)
    for i in range(2):
        weights.normal_(std=0.1)
        output = try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata, layer_name=f"layer.{i}")
        local = try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata)
        torch.npu.synchronize()
        torch.testing.assert_close(output, local, rtol=0, atol=0)
        _reference_check(output, inputs)
    assert len(context.catlass_qli_metadata_plans) == 1


@pytest.mark.parametrize("query_lengths", [(1,), (63,), (65,), (129,), (513,), (0, 65, 0)])
def test_catlass_qli_pcp_query_bucket_accuracy(query_lengths):
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs(query_lengths, tuple(40000 for _ in query_lengths), page_strided=True)
    q, sq, weights, cache, metadata = inputs
    metadata.uses_pcp_sharded_layout = True
    indices = try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata)
    assert indices is not None and indices.shape == (q.shape[0], 1, 2048)
    torch.npu.synchronize()
    _reference_check(indices, inputs)


def test_catlass_qli_pcp_bucket_reuses_both_programs(monkeypatch):
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    main = importlib.import_module("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single")
    plan = importlib.import_module("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_plan")

    main._MAIN_CACHE.clear()
    plan._PLAN_CACHE.clear()
    calls = {"main": 0, "plan": 0}
    main_compile, plan_compile = main.compile_kernel, plan.compile_kernel

    def compile_main(*args, **kwargs):
        calls["main"] += 1
        return main_compile(*args, **kwargs)

    def compile_plan(*args, **kwargs):
        calls["plan"] += 1
        return plan_compile(*args, **kwargs)

    monkeypatch.setattr(main, "compile_kernel", compile_main)
    monkeypatch.setattr(plan, "compile_kernel", compile_plan)
    for rows, batch, expected_compiles in (
        (65, 1, 1),
        (97, 2, 1),
        (127, 3, 1),
        (65, 4, 1),
        (97, 8, 1),
        (127, 7, 1),
        (65, 2, 1),
        (65, 9, 2),
        (97, 15, 2),
        (127, 1, 2),
    ):
        query_lengths = (rows // batch,) * (batch - 1) + (rows - (rows // batch) * (batch - 1),)
        inputs = _inputs(query_lengths, (40000,) * batch, page_strided=True)
        q, sq, weights, cache, metadata = inputs
        metadata.uses_pcp_sharded_layout = True
        indices = try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata)
        torch.npu.synchronize()
        _reference_check(indices, inputs)
        assert calls == {"main": expected_compiles, "plan": expected_compiles}, (
            "Changing live query extents or batch within a bucket must reuse both programs, "
            "including after visiting a different bucket"
        )


def test_catlass_qli_pcp_bucket_graph_replays_live_lengths():
    from vllm_ascend.attention.catlass_qli import try_catlass_qli

    inputs = _inputs((65, 66), (4096, 4000), page_strided=True)
    q, sq, weights, cache, metadata = inputs
    metadata.uses_pcp_sharded_layout = True

    def run():
        return try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), weights, cache, metadata)

    warmup = torch.npu.Stream()
    warmup.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warmup):
        run()
    torch.npu.current_stream().wait_stream(warmup)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    for starts, lengths in (([0, 0, 75], [0, 4096]), ([0, 17, 66], [128, 257])):
        metadata.query_start_loc.copy_(torch.tensor(starts, dtype=torch.int32, device="npu"))
        metadata.actual_seq_lengths_key.copy_(torch.tensor(lengths, dtype=torch.int32, device="npu"))
        weights.mul_(0.8)
        graph.replay()
        torch.npu.synchronize()
        _reference_check(output, inputs)
