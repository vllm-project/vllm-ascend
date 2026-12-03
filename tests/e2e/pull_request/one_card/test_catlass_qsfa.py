# SPDX-License-Identifier: Apache-2.0

import multiprocessing
import os

import pytest
import torch


@pytest.mark.parametrize("query_lengths", [(6,), (6,) * 8, (1, 5, 6)])
@pytest.mark.parametrize("pages", [24, 1055])
def test_catlass_qsfa_paged_decode(query_lengths, pages):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    rng = torch.Generator().manual_seed(547)
    length = pages * 128
    batch = len(query_lengths)
    offsets = (0, *torch.tensor(query_lengths).cumsum(0).tolist())
    q = torch.randn(offsets[-1], 64, 576, generator=rng).bfloat16()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(batch)]).int()
    indices = torch.stack(
        [torch.randperm(length - step + row + 1, generator=rng)[:2048] for step in query_lengths for row in range(step)]
    ).int()
    output, _ = run(
        q.npu(),
        2,
        ori_kv=packed.unsqueeze(2).npu(),
        ori_sparse_indices=indices[:, None].npu(),
        ori_block_table=table.npu(),
        cu_seqlens_q=torch.tensor(offsets, dtype=torch.int32).npu(),
        seqused_ori_kv=torch.full((batch,), length, dtype=torch.int32).npu(),
        rope_head_dim=64,
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=offsets if batch > 1 else None,
    )
    assert output.shape == (offsets[-1], 64, 512) and output.dtype == torch.bfloat16
    values = (latent.float().view(pages, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    keys = torch.cat([values, rope.float().reshape(-1, 64)], dim=-1)
    output = output.cpu().float()
    for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for row in range(start, end):
            logical = indices[row].long()
            physical = table[req, logical // 128].long() * 128 + logical % 128
            ref = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
            assert (output[row] - ref).norm() / ref.norm() < 0.008


def test_catlass_qsfa_graph_replays_live_request_boundaries():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    rng = torch.Generator().manual_seed(547)
    pages = 24
    q = torch.randn(6, 64, 576, generator=rng).bfloat16().npu()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    cache = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2).npu()
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(2)]).int().npu()
    indices = torch.stack([torch.randperm(2600, generator=rng)[:2048] for _ in range(6)]).int()[:, None].npu()
    starts = torch.tensor([0, 3, 6], dtype=torch.int32).npu()
    lengths = torch.tensor([3000, 3072], dtype=torch.int32).npu()

    def attend(offsets):
        return run(
            q,
            2,
            ori_kv=cache,
            ori_sparse_indices=indices,
            ori_block_table=table,
            cu_seqlens_q=starts,
            seqused_ori_kv=lengths,
            softmax_scale=0.0625,
            ori_mask_mode=3,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=offsets,
        )[0]

    attend((0, 3, 6))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = attend((0, 3, 6))
    # MTP changes live boundaries. PCP graph padding can also leave an empty
    # request; neither case may use the equally spaced capture-time q_span.
    for offsets in ((0, 3, 6), (0, 1, 6), (0, 0, 6)):
        starts.copy_(torch.tensor(offsets, dtype=torch.int32).npu())
        lengths.copy_(torch.tensor([1024, 2800], dtype=torch.int32).npu())
        table.copy_(table.flip(1))
        expected = attend(offsets)
        graph.replay()
        torch.npu.synchronize()
        relative_error = (captured.float() - expected.float()).norm() / expected.float().norm()
        assert relative_error.item() < 0.008


def _compile_in_worker(cache_dir, barrier):
    # Use CATLASS's existing cache setting to reproduce concurrent cold starts.
    os.environ["CATLASS_DSL_CACHE_DIR"] = cache_dir
    import torch_npu  # noqa: F401

    from vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    torch.set_num_threads(1)
    query = torch.zeros(96, 64, 576, dtype=torch.bfloat16, device="npu")
    cache = torch.zeros(1, 128, 1, 656, dtype=torch.uint8, device="npu")
    indices = torch.zeros(96, 1, 2048, dtype=torch.int32, device="npu")
    table = torch.zeros(16, 1055, dtype=torch.int32, device="npu")
    offsets = tuple(range(0, 97, 6))
    starts = torch.tensor(offsets, dtype=torch.int32, device="npu")
    lengths = torch.full((16,), 128, dtype=torch.int32, device="npu")
    barrier.wait(timeout=120)
    output = run(
        query,
        2,
        ori_kv=cache,
        ori_sparse_indices=indices,
        ori_block_table=table,
        cu_seqlens_q=starts,
        seqused_ori_kv=lengths,
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=offsets,
    )[0]
    assert torch.equal(output.cpu(), torch.zeros(96, 64, 512, dtype=torch.bfloat16))


def test_catlass_qsfa_concurrent_cold_compile(tmp_path):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(3)
    workers = [context.Process(target=_compile_in_worker, args=(str(tmp_path), barrier)) for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=180)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=10)
