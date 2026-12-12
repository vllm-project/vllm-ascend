# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card NPU accuracy and compile tests for fused Triton VocabParallelEmbedding."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from torch._dynamo.backends.common import aot_autograd
from vllm.distributed import parallel_state as vllm_parallel_state

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.ops.triton.vocab_parallel_embedding import (
    _pytorch_vocab_parallel_embedding,
    fused_vocab_parallel_embedding,
)
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding

DEVICE = "npu"


@pytest.fixture(scope="module", autouse=True)
def _npu_env():
    init_device_properties_triton()
    yield
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("shape", "hidden_size", "org_range", "num_pad", "added_range", "weight_dtype", "input_dtype", "non_contig"),
    [
        # Tile boundary H=128 (BLOCK_H=128) and H=256 (BLOCK_H=256)
        ((16,), 128, (0, 1024), 0, (1024, 1024), torch.bfloat16, torch.int64, False),
        ((32,), 256, (1024, 2048), 0, (2048, 2048), torch.bfloat16, torch.int32, False),
        # Non-power-of-two H=300 (BLOCK_H=512) with 2D non-contiguous input + added vocab
        ((4, 17), 300, (100, 200), 16, (400, 420), torch.float16, torch.int32, True),
        # Tile boundaries H=512 (BLOCK_H=512) and H=768/1024 (BLOCK_H=1024)
        ((64,), 512, (512, 1024), 32, (2048, 2112), torch.bfloat16, torch.int64, False),
        ((32,), 768, (0, 2048), 0, (2048, 2048), torch.bfloat16, torch.int64, False),
        ((32,), 1024, (2048, 4096), 0, (4096, 4096), torch.bfloat16, torch.int32, False),
        # Representative LLM hidden dimensions: H=2560/4096 (BLOCK_H=4096), H=7168 (BLOCK_H=8192)
        ((1,), 2560, (0, 4096), 0, (4096, 4096), torch.bfloat16, torch.int64, False),
        ((32,), 2560, (4096, 8192), 0, (8192, 8192), torch.bfloat16, torch.int32, False),
        ((128,), 4096, (2048, 4096), 64, (8192, 8372), torch.bfloat16, torch.int64, False),
        ((64,), 7168, (0, 2048), 32, (4096, 4160), torch.float32, torch.int64, False),
        # Multi-tile hidden dimension exceeding _MAX_BLOCK_H=8192 (num_h_tiles=2)
        ((16,), 9216, (0, 512), 0, (512, 512), torch.bfloat16, torch.int64, False),
        # Empty token batch
        ((0,), 2560, (0, 1024), 0, (1024, 1024), torch.bfloat16, torch.int64, False),
    ],
)
@torch.inference_mode()
def test_fused_vpe_bit_exact(
    shape, hidden_size, org_range, num_pad, added_range, weight_dtype, input_dtype, non_contig
):
    org_start, org_end = org_range
    added_start, added_end = added_range
    num_rows = (org_end - org_start) + num_pad + (added_end - added_start)
    weight = torch.randn((num_rows, hidden_size), dtype=weight_dtype, device=DEVICE)

    if shape == (0,):
        input_ids = torch.empty(shape, dtype=input_dtype, device=DEVICE)
    else:
        total = 1
        for dim in shape:
            total *= dim
        flat = torch.randint(-5, max(org_end, added_end) + 50, (total,), dtype=input_dtype, device=DEVICE)
        input_ids = flat.view(shape[1], shape[0]).t() if non_contig else flat.view(shape)

    expected = _pytorch_vocab_parallel_embedding(input_ids, weight, org_start, org_end, num_pad, added_start, added_end)
    actual = fused_vocab_parallel_embedding(input_ids, weight, org_start, org_end, num_pad, added_start, added_end)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_fused_vpe_unaligned_slice_and_empty_shard():
    weight = torch.randn((1024, 512), dtype=torch.bfloat16, device=DEVICE)
    base_ids = torch.randint(-2, 2048, (33,), dtype=torch.int64, device=DEVICE)
    unaligned_ids = base_ids[1:]  # non-16-byte-aligned slice

    expected = _pytorch_vocab_parallel_embedding(unaligned_ids, weight, 512, 1536, 0, 1536, 1536)
    actual = fused_vocab_parallel_embedding(unaligned_ids, weight, 512, 1536, 0, 1536, 1536)
    assert torch.equal(actual, expected)

    empty_shard = torch.empty((0, 512), dtype=torch.bfloat16, device=DEVICE)
    out_empty = fused_vocab_parallel_embedding(unaligned_ids, empty_shard, 0, 0, 0, 0, 0)
    assert torch.equal(out_empty, torch.zeros((32, 512), dtype=torch.bfloat16, device=DEVICE))


class _SimulatedTPGroup:
    """Single-card GroupCoordinator shim that sums two TP shard outputs via torch.ops.vllm.all_reduce."""

    def __init__(self, rank: int, world_size: int, unique_name: str):
        self.rank_in_group = rank
        self.world_size = world_size
        self.unique_name = unique_name
        self.peer_output: torch.Tensor | None = None
        self.all_reduce_calls = 0

    def _all_reduce_out_place(self, tensor: torch.Tensor) -> torch.Tensor:
        self.all_reduce_calls += 1
        assert self.peer_output is not None
        return tensor + self.peer_output


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_fused_vpe_forward_torch_compile_fullgraph_with_tp_reduction(monkeypatch):
    """Compile actual AscendVocabParallelEmbedding.forward with TP dispatch and verify reduction."""
    vpe_mod = "vllm_ascend.ops.vocab_parallel_embedding"
    tp_size = 2
    org_vocab_size = 1800
    num_embeddings = 2048
    embedding_dim = 512
    padding_size = 64

    full_weight = torch.randn((num_embeddings, embedding_dim), dtype=torch.bfloat16, device=DEVICE)
    group_name = "test_fused_vpe_tp2_group"
    tp_group_rank0 = _SimulatedTPGroup(rank=0, world_size=tp_size, unique_name=group_name)
    tp_group_rank1 = _SimulatedTPGroup(rank=1, world_size=tp_size, unique_name=group_name)

    monkeypatch.setattr(f"{vpe_mod}.enable_pcp_embedding_lmhead_weight_sharding", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.embedding_tp_enable", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.lmhead_tp_enable", lambda: False)
    monkeypatch.setitem(vllm_parallel_state._groups, group_name, weakref.ref(tp_group_rank0))

    def _build_shard(group: _SimulatedTPGroup) -> AscendVocabParallelEmbedding:
        monkeypatch.setattr(f"{vpe_mod}.get_tp_group", lambda group=group: group)
        layer = AscendVocabParallelEmbedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            params_dtype=torch.bfloat16,
            org_num_embeddings=org_vocab_size,
            padding_size=padding_size,
            prefix="model.embed_tokens",
        ).to(DEVICE)
        layer.weight_loader(layer.weight, full_weight[:org_vocab_size])
        # Populate the rank's added-vocabulary shard rows matching VocabParallelEmbedding layout.
        si = layer.shard_indices
        added_count = si.added_vocab_end_index - si.added_vocab_start_index
        if added_count > 0:
            local_added_offset = (si.org_vocab_end_index - si.org_vocab_start_index) + si.num_org_vocab_padding
            layer.weight.data[local_added_offset : local_added_offset + added_count].copy_(
                full_weight[si.added_vocab_start_index : si.added_vocab_end_index]
            )
        return layer

    layer_rank0 = _build_shard(tp_group_rank0)
    layer_rank1 = _build_shard(tp_group_rank1)

    captured_graphs = []

    def _capture_compiler(gm, example_inputs):
        del example_inputs
        captured_graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled_rank0 = torch.compile(
        layer_rank0.forward,
        backend=aot_autograd(fw_compiler=_capture_compiler),
        fullgraph=True,
        dynamic=True,
    )

    try:
        # Exercise dynamic batch lengths including decode (M=1), non-aligned lengths,
        # unaligned slice input_ids[1:], and tokens spanning both org and added vocab shards.
        rank1_group_name = "test_fused_vpe_tp2_rank1_noop"
        noop_group = SimpleNamespace(rank_in_group=1, world_size=1, unique_name=rank1_group_name)
        layer_rank1.output_reduce_group = noop_group

        test_inputs = [
            torch.tensor([0], dtype=torch.int64, device=DEVICE),
            torch.tensor([1, 899, 900, 1799, 1800, 1923, 2047], dtype=torch.int64, device=DEVICE),
            torch.randint(0, num_embeddings, (33,), dtype=torch.int64, device=DEVICE)[1:],
            torch.randint(0, num_embeddings, (64,), dtype=torch.int32, device=DEVICE),
        ]
        for input_ids in test_inputs:
            # Compute rank-1 local shard contribution via the same fused path (reduction skipped on rank1 helper)
            tp_group_rank0.peer_output = layer_rank1.forward(input_ids)
            actual = compiled_rank0(input_ids)
            expected = F.embedding(input_ids.long(), full_weight)
            assert torch.equal(actual, expected)

        assert tp_group_rank0.all_reduce_calls == len(test_inputs)
        assert captured_graphs, "Expected compiled FX graph(s) for AscendVocabParallelEmbedding.forward"
        for gm in captured_graphs:
            targets = [str(node.target) for node in gm.graph.nodes]
            assert any("ascend_fused_vocab_parallel_embedding" in t for t in targets), targets
            assert any("all_reduce" in t for t in targets), targets

        # Verify eligibility guard fallback also compiles fullgraph=True (e.g. non-contiguous weight).
        fallback_graphs = []

        def _capture_fallback(gm, example_inputs):
            del example_inputs
            fallback_graphs.append(gm)
            return gm.forward

        torch._dynamo.reset()
        layer_rank0.weight = torch.nn.Parameter(layer_rank0.weight.data.t().contiguous().t(), requires_grad=False)
        assert not layer_rank0.weight.is_contiguous()
        compiled_fallback = torch.compile(
            layer_rank0.forward,
            backend=aot_autograd(fw_compiler=_capture_fallback),
            fullgraph=True,
            dynamic=True,
        )
        probe_ids = torch.tensor([0, 900, 1800, 2047], dtype=torch.int64, device=DEVICE)
        tp_group_rank0.peer_output = layer_rank1.forward(probe_ids)
        fallback_out = compiled_fallback(probe_ids)
        assert torch.equal(fallback_out, F.embedding(probe_ids, full_weight))
        assert fallback_graphs
        for gm in fallback_graphs:
            targets = [str(node.target) for node in gm.graph.nodes]
            assert not any("ascend_fused_vocab_parallel_embedding" in t for t in targets), targets
            assert any("all_reduce" in t for t in targets), targets
    finally:
        torch._dynamo.reset()
