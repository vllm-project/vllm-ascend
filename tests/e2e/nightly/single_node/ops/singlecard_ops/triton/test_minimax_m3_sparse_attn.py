# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Correctness tests for MiniMax M3 sparse-attention kernels on Ascend.

Covers ``msa_m3_triton`` index top-k operators, the CANN Ops
``generic_block_sparse_attention`` path, and optionally compares against the
Triton sparse-attention reference.

Default sparse-attention backend selection runs both Triton and torch_npu.
Select one backend with::

    cd tests/e2e/nightly/single_node/ops/singlecard_ops/triton/
    pytest test_minimax_m3_sparse_attn.py --msa-m3-sparse-backend=torch_npu

Test cases are adapted from
``reference/vllm_cp/tests/kernels/attention/test_minimax_m3.py``.
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.triton_test_utils import assert_same_kernel
from vllm_ascend.models.minimax_m3.ops import msa_m3_triton
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    _gbsa_softmax_precision,
    _sort_valid_gbsa_prefix,
    minimax_m3_sparse_attn,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    minimax_m3_sparse_attn_decode as minimax_m3_sparse_attn_decode_npu,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_index_decode,
    minimax_m3_index_score,
    minimax_m3_index_topk,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import (
    minimax_m3_sparse_attn as minimax_m3_sparse_attn_triton,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import (
    minimax_m3_sparse_attn_decode as minimax_m3_sparse_attn_decode_triton,
)
from vllm_ascend.ops.triton.msa import msa_m3_index_topk

NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()
CUDA_OR_ROCM_AVAILABLE = torch.cuda.is_available() or torch.version.hip is not None
if NPU_AVAILABLE:
    DEVICE = "npu"
elif CUDA_OR_ROCM_AVAILABLE:
    DEVICE = "cuda"
else:
    pytest.skip(
        "MiniMax M3 sparse-attention Triton tests require NPU, CUDA, or ROCm.",
        allow_module_level=True,
    )

BLOCK_SIZE = SPARSE_BLOCK_SIZE
NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
DTYPE = torch.bfloat16
TOPK = 16
SM_SCALE = HEAD_DIM**-0.5
_SPARSE_MEAN_ATOL = 2.5e-4
# BF16 online softmax has a separate budget from the FP32 softmax reference.
# Keep both mean and maximum bounds; FP32/Triton tolerances remain unchanged.
_SPARSE_BF16_MIXED_MEAN_ATOL = 1e-3
_SPARSE_BF16_MIXED_MAX_ATOL = 3.5e-2
_SPARSE_MAX_ATOL = 1.7e-2
SparseAttnBackend = Literal["triton", "torch_npu"]
_CANN_SPARSE_OP_AVAILABLE = False
# MiniMax-M3 production sparse_attention_config (w8a8 checkpoint).
PRODUCTION_SPARSE_TOPK = 16
PRODUCTION_INDEX_HEAD_DIM = 128
PRODUCTION_LOCAL_BLOCKS = 1
PRODUCTION_INIT_BLOCKS = 0
# Per-rank heads for TP>=4 (4 KV heads sharded across TP ranks).
PRODUCTION_NUM_IDX_HEADS_PER_RANK = 1
PRODUCTION_NUM_KV_HEADS_PER_RANK = 1
PRODUCTION_TP8_NUM_Q_HEADS = 8
PRODUCTION_TP16_NUM_Q_HEADS = 4
# ``num_nextn_predict_layers=1`` -> two query tokens per decode step.
PRODUCTION_MTP_DECODE_QUERY_LEN = 2
# Matches ``AscendMiniMaxM3SparseBackend.get_kv_cache_shape`` on Ascend.
PRODUCTION_KV_CACHE_LAYOUT = "ascend"
# Matches ``--max-model-len`` in online w8a8 serve scripts (10240 tokens).
PRODUCTION_MAX_SEQ_LEN = 10240
PRODUCTION_LONG_PREFILL_QUERY_LEN = 64


def _make_prepared_gbsa_builder(kv_dtype):
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
    from vllm_ascend.models.minimax_m3.msa_m3 import AscendMiniMaxM3SparseMetadataBuilder

    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "layer.attn": SimpleNamespace(num_heads=16, num_kv_heads=1, head_dim=128, topk_blocks=16),
            }
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=15,
            parallel_drafting=False,
            # vLLM >= v0.34.0 also accounts for extra drafter slots when it
            # derives ``max_decode_query_len``; this fixture drafts none.
            max_num_new_slots_for_drafting=0,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, tensor_parallel_size=1),
    )
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=kv_dtype)
    return AscendMiniMaxM3SparseMetadataBuilder(spec, ["layer.attn"], config, torch.device(DEVICE))


def _build_prepared_gbsa_decode(builder, seq_lens, lengths_cpu, query_len, table):
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata

    query_lens = (lengths_cpu > 0).to(torch.int32) * query_len
    prefix = torch.cat((torch.zeros(1, dtype=torch.int32), query_lens.cumsum(0).to(torch.int32)))
    tokens = int(prefix[-1])
    common = AscendCommonAttentionMetadata(
        query_start_loc=prefix.to(DEVICE),
        query_start_loc_cpu=prefix,
        seq_lens=seq_lens,
        _seq_lens_cpu=lengths_cpu,
        _num_computed_tokens_cpu=(lengths_cpu - query_lens).clamp_min(0),
        num_reqs=len(lengths_cpu),
        num_actual_tokens=tokens,
        max_query_len=query_len,
        max_seq_len=int(lengths_cpu.max()),
        block_table_tensor=table,
        slot_mapping=torch.arange(tokens, dtype=torch.int64, device=DEVICE),
        causal=True,
        graph_pad_size=len(lengths_cpu) * query_len,
        num_input_tokens=len(lengths_cpu) * query_len,
    )
    return builder.build(0, common).decode


def _assert_prepared_gbsa_dense_reference(query, kv, output, lengths, query_len, table_width):
    # This fixture selects the first 16 logical blocks in ascending order.
    # Form the independent dense FP32 reference only over those valid tokens.
    q = query.to(kv[0].dtype).cpu().float()
    for request, seq_len in enumerate(lengths):
        if seq_len == 0:
            continue
        start, stop = request * query_len, (request + 1) * query_len
        key, value = [cache.narrow(0, request * table_width, 16).reshape(2048, 128).cpu().float() for cache in kv]
        scores = q[start:stop].permute(1, 0, 2) @ key.T * 128**-0.5
        visible = seq_len - query_len + torch.arange(query_len) + 1
        scores.masked_fill_(torch.arange(2048)[None, None, :] >= visible[None, :, None], -torch.inf)
        expected = (scores.softmax(-1) @ value).permute(1, 0, 2)
        torch.testing.assert_close(output[start:stop].cpu().float(), expected, rtol=0.02, atol=2e-3)


@pytest.mark.parametrize("query_len", [1, 4, 8, 9, 16])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@torch.inference_mode()
def test_prepared_gbsa_counts_match_a5_indexer(query_len, kv_dtype):
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
    from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _decode_gbsa_block_counts
    from vllm_ascend.ops.triton.msa.msa_m3_index_topk import (
        minimax_m3_index_decode as a5_index_decode,
    )

    if not NPU_AVAILABLE or get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
        pytest.skip("Requires the A5 Triton decode indexer")
    seq_lens = torch.tensor([128, 2049, 65537, 0], dtype=torch.int32, device=DEVICE)
    table = torch.arange(4 * 1040, dtype=torch.int32, device=DEVICE).reshape(4, 1040)
    query = torch.randn(4 * query_len, 1, 128, dtype=torch.bfloat16, device=DEVICE).to(kv_dtype)
    cache = torch.randn(4 * 1040, 128, 128, dtype=torch.bfloat16, device=DEVICE).to(kv_dtype)
    indices, counts = a5_index_decode(query, cache, table, seq_lens, 65537, 16, 0, 1, 1, query_len, sm_scale=128**-0.5)
    expected = _decode_gbsa_block_counts(seq_lens, query_len, 1, 16, table.shape[-1])
    torch.testing.assert_close(counts, expected, rtol=0, atol=0)
    torch.testing.assert_close((indices >= 0).sum(-1).to(torch.int32), expected, rtol=0, atol=0)
    ordered, ordered_counts = a5_index_decode(
        query,
        cache,
        table,
        seq_lens,
        65537,
        16,
        0,
        1,
        1,
        query_len,
        sm_scale=128**-0.5,
        sort_indices=True,
    )
    torch.testing.assert_close(ordered, _sort_valid_gbsa_prefix(indices, counts), rtol=0, atol=0)
    torch.testing.assert_close(ordered_counts, counts, rtol=0, atol=0)


@pytest.mark.parametrize("query_len", [1, 4, 8, 9, 16])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("capture", [False, True])
@torch.inference_mode()
def test_decode_gbsa_prepared_metadata_replay(query_len, kv_dtype, capture, monkeypatch):
    """Run real GBSA with a stable schedule refreshed outside the captured layers."""
    if not NPU_AVAILABLE:
        pytest.skip("Prepared GBSA metadata requires an Ascend NPU")
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    profile = get_current_hardware_profile()
    if not profile.supports(HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE):
        pytest.skip("This hardware does not enable prepared GBSA metadata")
    if kv_dtype == torch.float8_e4m3fn and not profile.supports(HardwareCapability.FP8_ATTENTION):
        pytest.skip("This hardware does not enable FP8 KV attention")
    _ensure_cann_sparse_attention_ops()
    import cann_ops_transformer.ops as cann_ops

    batch, heads, kv_heads, dim, topk, table_width = 4, 16, 1, 128, 16, 1040
    tokens = batch * query_len
    torch.manual_seed(18426)
    query = torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device=DEVICE) * 0.1
    key = torch.randn((batch * table_width, BLOCK_SIZE, kv_heads, dim), dtype=torch.bfloat16, device=DEVICE) * 0.1
    value = torch.randn_like(key) * 0.1
    kv = (key.to(kv_dtype), value.to(kv_dtype))
    table = torch.arange(batch * table_width, dtype=torch.int32, device=DEVICE).view(batch, table_width)
    seq_lens = torch.empty(batch, dtype=torch.int32, device=DEVICE)
    indices = torch.empty((kv_heads, tokens, topk), dtype=torch.int32, device=DEVICE)
    counts = torch.empty((kv_heads, tokens), dtype=torch.int32, device=DEVICE)
    prefix = torch.arange(batch + 1, dtype=torch.int64, device=DEVICE) * query_len
    builder = _make_prepared_gbsa_builder(kv_dtype)
    schedule = builder.decode_gbsa_metadata_buffers[(heads, kv_heads, dim, topk, query_len)]
    cache = None
    outputs = [torch.empty_like(query) for _ in range(3)]
    calls = []
    native_metadata = cann_ops.generic_block_sparse_attention_metadata

    def record_metadata(*args, **kwargs):
        calls.append((kwargs["quant_mode"], kwargs["softmax_precision"]))
        return native_metadata(*args, **kwargs)

    monkeypatch.setattr(cann_ops, "generic_block_sparse_attention_metadata", record_metadata)

    def run_layers(reuse):
        for output in outputs:
            minimax_m3_sparse_attn_decode_npu(
                query,
                kv,
                indices,
                table,
                seq_lens,
                kv_heads,
                dim**-0.5,
                output,
                query_len,
                select_num_idx=counts,
                cu_seqlens_q=prefix,
                gbsa_metadata_cache=cache if reuse else None,
                indices_are_sorted=reuse,
            )

    graph = None
    for lengths in ([128, 2048, 8193, 65537], [129, 2049, 8194, 0], [257, 2050, 8195, 65538]):
        lengths_cpu = torch.tensor(lengths, dtype=torch.int32)
        visible = ((lengths_cpu[:, None] - query_len + torch.arange(query_len) + BLOCK_SIZE) // BLOCK_SIZE).clamp(
            0, topk
        )
        valid_counts = visible.reshape(1, -1)
        selected = torch.arange(topk).view(1, 1, topk).expand(kv_heads, tokens, topk)
        seq_lens.copy_(lengths_cpu)
        counts.copy_(valid_counts)
        indices.copy_(torch.where(selected < valid_counts.unsqueeze(-1), selected, -1))
        run_layers(False)
        expected = [output.clone() for output in outputs]
        calls.clear()
        metadata = _build_prepared_gbsa_decode(builder, seq_lens, lengths_cpu, query_len, table)
        assert metadata.gbsa_metadata_prepared
        cache = metadata.gbsa_metadata_cache
        assert next(iter(cache.values())) is schedule
        expected_mode = (
            5 if kv_dtype == torch.float8_e4m3fn else 0,
            1 if kv_dtype == torch.float8_e4m3fn else profile.minimax_m3_gbsa_bf16_softmax_precision,
        )
        assert calls == [expected_mode]
        # Metadata is generated by the real builder before recording any layer.
        # Replays below keep its storage address while lengths and padding change.
        if capture and graph is None:
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(3):
                    run_layers(True)
            torch.npu.current_stream().wait_stream(stream)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                run_layers(True)
        if capture:
            assert graph is not None
            graph.replay()
        else:
            run_layers(True)
        torch.npu.synchronize()
        assert calls == [expected_mode], "Layers must consume the prepared schedule without generating metadata"
        active = lengths_cpu.repeat_interleave(query_len) > 0
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual[active.to(DEVICE)], reference[active.to(DEVICE)], rtol=0, atol=0)
        _assert_prepared_gbsa_dense_reference(query, kv, outputs[0], lengths, query_len, table_width)


def _next_power_of_2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


TOPK_COMPUTE_MIN_TILE = 16
TOPK_SELECTION_TILE = 128


def _topk_compute_width(topk: int) -> int:
    """Mirror msa_m3_triton pairwise top-k compute tile width."""
    return max(TOPK_COMPUTE_MIN_TILE, _next_power_of_2(topk))


def _topk_select_width(topk: int) -> int:
    """Mirror msa_m3_triton local top-k selection tile width."""
    return max(TOPK_SELECTION_TILE, _topk_compute_width(topk))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "msa_m3_sparse_backend" not in metafunc.fixturenames:
        return

    selected_backend = metafunc.config.getoption("--msa-m3-sparse-backend")
    backends = ("triton", "torch_npu") if selected_backend == "all" else (selected_backend,)
    metafunc.parametrize("msa_m3_sparse_backend", backends, indirect=True, scope="session")


@pytest.fixture(scope="session")
def msa_m3_sparse_backend(request: pytest.FixtureRequest) -> SparseAttnBackend:
    backend: SparseAttnBackend = request.param
    if backend == "torch_npu":
        if not NPU_AVAILABLE:
            pytest.skip("torch_npu sparse backend requires NPU.")
        _ensure_cann_sparse_attention_ops()
    return backend


@pytest.fixture
def msa_m3_sparse_backend_triton_only(
    msa_m3_sparse_backend: SparseAttnBackend,
) -> SparseAttnBackend:
    if msa_m3_sparse_backend != "triton":
        pytest.skip("index / boundary tests only run with triton backend.")
    return msa_m3_sparse_backend


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    # vLLM cleanup calls torch.accelerator.empty_cache(), invalid on NPU.
    return False


def _ensure_cann_sparse_attention_ops() -> None:
    """Ensure the CANN Ops GBSA Python bindings are available."""
    global _CANN_SPARSE_OP_AVAILABLE
    if _CANN_SPARSE_OP_AVAILABLE:
        return

    try:
        from cann_ops_transformer.ops import (
            generic_block_sparse_attention,
            generic_block_sparse_attention_metadata,
        )
    except ImportError as exc:
        pytest.skip(f"CANN Ops generic block sparse attention is unavailable: {exc}")

    if not callable(generic_block_sparse_attention) or not callable(generic_block_sparse_attention_metadata):
        pytest.skip("CANN Ops generic block sparse attention bindings are not callable.")

    _CANN_SPARSE_OP_AVAILABLE = True


def _sparse_tolerances(backend: SparseAttnBackend, kv_dtype: torch.dtype) -> tuple[float, float]:
    if backend == "torch_npu" and kv_dtype == torch.bfloat16 and _gbsa_softmax_precision(kv_dtype) == 1:
        return _SPARSE_BF16_MIXED_MEAN_ATOL, _SPARSE_BF16_MIXED_MAX_ATOL
    return _SPARSE_MEAN_ATOL, _SPARSE_MAX_ATOL


def _run_prefill_sparse_attention(
    backend: SparseAttnBackend,
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kv_cache_fused: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    q_lens_t: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_seqlen_q: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
) -> None:
    del kv_cache_fused, q_lens_t
    if backend == "triton":
        minimax_m3_sparse_attn_triton(
            q,
            kv_cache,
            topk_idx,
            block_table,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            max_seqlen_q,
            num_kv_heads,
            sm_scale,
            output,
        )
        return

    minimax_m3_sparse_attn(
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        max_seqlen_q,
        num_kv_heads,
        sm_scale,
        output,
        block_size=BLOCK_SIZE,
    )


def _run_decode_sparse_attention(
    backend: SparseAttnBackend,
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kv_cache_fused: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    active_batch: int,
) -> None:
    del kv_cache_fused, active_batch
    if backend == "triton":
        minimax_m3_sparse_attn_decode_triton(
            q,
            kv_cache,
            topk_idx,
            block_table,
            seq_lens,
            num_kv_heads,
            sm_scale,
            output,
            decode_query_len,
        )
        return

    minimax_m3_sparse_attn_decode_npu(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        num_kv_heads,
        sm_scale,
        output,
        decode_query_len,
        block_size=BLOCK_SIZE,
    )


def _synchronize() -> None:
    if DEVICE == "npu":
        torch.npu.synchronize()
    else:
        torch.accelerator.synchronize()


def _gather_index_k(
    index_kv_cache: torch.Tensor,
    pages: torch.Tensor,
) -> torch.Tensor:
    if index_kv_cache.ndim == 3:
        return index_kv_cache[pages]
    if index_kv_cache.ndim == 4:
        return index_kv_cache[pages, :, 0, :]
    if index_kv_cache.ndim == 5 and index_kv_cache.shape[0] == 2:
        return index_kv_cache[0, pages, :, 0, :]
    raise ValueError(f"Unexpected index cache ndim: {index_kv_cache.ndim}")


def _allocate_index_kv_cache(
    num_pages: int,
    head_dim: int,
    layout: str,
    *,
    device: str = DEVICE,
) -> torch.Tensor:
    if layout == "3d":
        return torch.empty(num_pages, BLOCK_SIZE, head_dim, device=device)
    if layout == "4d":
        return torch.empty(num_pages, BLOCK_SIZE, 1, head_dim, device=device)
    if layout == "5d":
        return torch.empty(2, num_pages, BLOCK_SIZE, 1, head_dim, device=device)
    raise ValueError(f"Unknown index cache layout: {layout}")


def _fill_index_block(
    index_kv_cache: torch.Tensor,
    page: int,
    value: float,
) -> None:
    if index_kv_cache.ndim == 3:
        index_kv_cache[page].fill_(value)
    elif index_kv_cache.ndim == 4:
        index_kv_cache[page, :, 0, :].fill_(value)
    else:
        index_kv_cache[0, page, :, 0, :].fill_(value)


def _reference_index_topk(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: float,
) -> torch.Tensor:
    total_q, num_idx_heads, _ = idx_q.shape
    out = torch.full((num_idx_heads, total_q, topk), -1, device=idx_q.device, dtype=torch.int32)

    q_start = 0
    for req_id, (q_len, seq_len, prefix_len) in enumerate(
        zip(q_lens.tolist(), seq_lens.tolist(), prefix_lens.tolist())
    ):
        q_end = q_start + q_len
        q = idx_q[q_start:q_end]
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        pages = block_table[req_id, :num_blocks]
        k = _gather_index_k(index_kv_cache, pages).reshape(num_blocks * BLOCK_SIZE, -1)
        score = torch.einsum("qhd,kd->hqk", q.float(), k.float()) * sm_scale

        q_pos = prefix_len + torch.arange(q_len, device=idx_q.device)
        k_pos = torch.arange(k.shape[0], device=idx_q.device)
        score.masked_fill_(k_pos[None, :] > q_pos[:, None], -float("inf"))
        score = score.reshape(num_idx_heads, q_len, num_blocks, BLOCK_SIZE)
        score_tensor = score.max(dim=3).values

        valid_blocks = (q_pos + BLOCK_SIZE) // BLOCK_SIZE
        for local_q, num_valid_blocks in enumerate(valid_blocks.tolist()):
            end = min(init_blocks, num_valid_blocks)
            score_tensor[:, local_q, :end] = 1e30
            start = max(0, num_valid_blocks - local_blocks)
            score_tensor[:, local_q, start:num_valid_blocks] = 1e29

            picked = min(topk, num_valid_blocks)
            topk_idx = score_tensor[:, local_q].topk(picked, dim=1).indices
            out[:, q_start + local_q, :picked] = topk_idx
        q_start = q_end

    return out


def _assert_topk_indices_equal_unordered(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    assert actual.shape == expected.shape
    actual_flat = actual.cpu().reshape(-1, actual.shape[-1]).tolist()
    expected_flat = expected.cpu().reshape(-1, expected.shape[-1]).tolist()
    for actual_row, expected_row in zip(actual_flat, expected_flat):
        assert set(actual_row) == set(expected_row)


def test_prefill_topk_reuses_kernel_across_packing(msa_m3_sparse_backend_triton_only):
    # Keep score strides fixed while varying the longest query and programs per request.
    packings = ([512, 512], [528, 496], [512, 256, 256], [16] * 64)
    with assert_same_kernel(msa_m3_triton._prepare_prefill_topk_scores_kernel, launches=len(packings)):
        for lengths in packings:
            offsets = torch.tensor([0, *lengths], device=DEVICE).cumsum(0, dtype=torch.int32)
            prefix = torch.full((len(lengths),), BLOCK_SIZE, device=DEVICE, dtype=torch.int32)
            scores = torch.full((1, sum(lengths), 16), -torch.inf, device=DEVICE)
            scores[..., 0] = 0
            ids = minimax_m3_index_topk(scores, offsets, prefix, max(lengths), topk=1, init_blocks=0, local_blocks=1)
            expected = torch.cat([1 + torch.arange(n, dtype=torch.int32) // BLOCK_SIZE for n in lengths])
            torch.testing.assert_close(ids.cpu().flatten(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "module,kernel",
    [
        (msa_m3_triton, msa_m3_triton._decode_index_score_kernel),
        (msa_m3_index_topk, msa_m3_index_topk._decode_qk_score_kernel),
    ],
    ids=["legacy", "optimized"],
)
def test_decode_index_reuses_kernel_across_batches(msa_m3_sparse_backend_triton_only, module, kernel):
    # Increasing page scores make the last partial page and the split-K tail observable.
    pages = torch.arange(49, device=DEVICE, dtype=torch.int32)
    cache = pages[:, None, None].expand(-1, BLOCK_SIZE, HEAD_DIM).to(DTYPE).contiguous()
    # Vary both the split count and score stride, including a quotient or remainder of one.
    shapes = ((1, 17), (8, 17), (32, 17), (4, 49), (8, 49))
    query = torch.ones((32, 1, HEAD_DIM), device=DEVICE, dtype=DTYPE)
    table = pages.repeat(32, 1)
    with assert_same_kernel(kernel, launches=len(shapes)):
        for batch, num_pages in shapes:
            max_len = num_pages * BLOCK_SIZE - 1
            lengths = torch.full((batch,), max_len, device=DEVICE, dtype=torch.int32)
            result = module.minimax_m3_index_decode(
                query[:batch], cache, table[:batch], lengths, max_len, TOPK, 0, 0, 1, 1
            )
            ids = result[0] if isinstance(result, tuple) else result
            expected = pages[:num_pages][-TOPK:].cpu().expand(1, batch, -1)
            torch.testing.assert_close(ids.cpu().sort().values, expected, rtol=0, atol=0)


@pytest.mark.parametrize("index_layout", ["3d"])
def test_prefill_index_topk_correctness(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
    index_layout: str,
) -> None:
    topk = 6
    init_blocks = 0
    local_blocks = 1
    num_idx_heads = 2
    head_dim = 16
    q_lens = torch.tensor((4, 3), device=DEVICE, dtype=torch.int32)
    prefix_lens = torch.tensor((0, 1024), device=DEVICE, dtype=torch.int32)
    seq_lens = prefix_lens + q_lens
    batch = q_lens.numel()
    max_seq_len = int(seq_lens.max().item())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = batch * max_blocks

    cu_seqlens = torch.zeros(batch + 1, device=DEVICE, dtype=torch.int32)
    cu_seqlens[1:] = q_lens.cumsum(0)
    # Keep an invalid page directly before the view so a block_id=-1 access is
    # deterministic instead of silently reading neighboring allocator memory.
    block_table_storage = torch.empty(num_pages + 1, device=DEVICE, dtype=torch.int32)
    block_table_storage[0] = torch.iinfo(torch.int32).max
    block_table_storage[1:] = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32)
    block_table = block_table_storage[1:].reshape(batch, max_blocks)
    idx_q = torch.ones(q_lens.sum().item(), num_idx_heads, head_dim, device=DEVICE)
    index_kv_cache = _allocate_index_kv_cache(num_pages, head_dim, index_layout)
    for req_id in range(batch):
        for block_id in range(max_blocks):
            page = int(block_table[req_id, block_id].item())
            _fill_index_block(index_kv_cache, page, block_id + 1)

    sm_scale = head_dim**-0.5
    max_query_len = int(q_lens.max().item())
    score = minimax_m3_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        num_kv_heads=num_idx_heads,
        sm_scale=sm_scale,
    )
    actual = minimax_m3_index_topk(
        score,
        cu_seqlens,
        prefix_lens,
        max_query_len=max_query_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    expected = _reference_index_topk(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
        sm_scale,
    )
    _synchronize()
    _assert_topk_indices_equal_unordered(actual, expected)


@pytest.mark.parametrize("index_layout", ["3d"])
@pytest.mark.parametrize("num_reqs", [1, 2])
def test_prefill_index_topk_production_shape(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
    index_layout: str,
    num_reqs: int,
) -> None:
    """Reproduce online prefill shapes missed by the topk=6 correctness test.

    Production MiniMax-M3 uses sparse_topk_blocks=16 with TP=8 (1 index head
    per rank) and index_head_dim=128. The argmax top-k path compiles with
    BLOCK_SIZE_T=16 and BLOCK_SIZE_K=128; ``test_prefill_index_topk_correctness``
    keeps topk=6 (BLOCK_SIZE_T=16 via min tile), so it never exercises topk=16.
    """
    topk = PRODUCTION_SPARSE_TOPK
    init_blocks = PRODUCTION_INIT_BLOCKS
    local_blocks = PRODUCTION_LOCAL_BLOCKS
    num_idx_heads = PRODUCTION_NUM_IDX_HEADS_PER_RANK
    head_dim = PRODUCTION_INDEX_HEAD_DIM

    topk_width = _topk_compute_width(topk)
    select_width = _topk_select_width(topk)
    assert topk_width == 16, f"expected production prefill BLOCK_SIZE_T=16, got {topk_width}"
    assert select_width == 128, f"expected production prefill BLOCK_SIZE_K=128, got {select_width}"

    if num_reqs == 1:
        q_lens = torch.tensor((64,), device=DEVICE, dtype=torch.int32)
        prefix_lens = torch.tensor((4096,), device=DEVICE, dtype=torch.int32)
    else:
        q_lens = torch.tensor((64, 32), device=DEVICE, dtype=torch.int32)
        prefix_lens = torch.tensor((4096, 8192), device=DEVICE, dtype=torch.int32)
    seq_lens = prefix_lens + q_lens
    batch = q_lens.numel()
    max_seq_len = int(seq_lens.max().item())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = batch * max_blocks

    cu_seqlens = torch.zeros(batch + 1, device=DEVICE, dtype=torch.int32)
    cu_seqlens[1:] = q_lens.cumsum(0)
    block_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(batch, max_blocks)
    idx_q = torch.randn(q_lens.sum().item(), num_idx_heads, head_dim, device=DEVICE)
    index_kv_cache = _allocate_index_kv_cache(num_pages, head_dim, index_layout)
    for req_id in range(batch):
        for block_id in range(max_blocks):
            page = int(block_table[req_id, block_id].item())
            _fill_index_block(index_kv_cache, page, block_id + 1)

    sm_scale = head_dim**-0.5
    max_query_len = int(q_lens.max().item())
    score = minimax_m3_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        num_kv_heads=num_idx_heads,
        sm_scale=sm_scale,
    )
    actual = minimax_m3_index_topk(
        score,
        cu_seqlens,
        prefix_lens,
        max_query_len=max_query_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    expected = _reference_index_topk(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
        sm_scale,
    )
    _synchronize()
    _assert_topk_indices_equal_unordered(actual, expected)


@pytest.mark.parametrize("index_layout", ["3d"])
def test_prefill_index_topk_production_long_sequence(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
    index_layout: str,
) -> None:
    """Prefill index top-k at online max context length.

    Exercises the full 80-block KV table (10240 / 128) with production topk=16,
    which the shorter production-shape test (prefix <= 8192) does not reach.
    """
    topk = PRODUCTION_SPARSE_TOPK
    init_blocks = PRODUCTION_INIT_BLOCKS
    local_blocks = PRODUCTION_LOCAL_BLOCKS
    num_idx_heads = PRODUCTION_NUM_IDX_HEADS_PER_RANK
    head_dim = PRODUCTION_INDEX_HEAD_DIM
    q_len = PRODUCTION_LONG_PREFILL_QUERY_LEN
    prefix_len = PRODUCTION_MAX_SEQ_LEN - q_len

    q_lens = torch.tensor((q_len,), device=DEVICE, dtype=torch.int32)
    prefix_lens = torch.tensor((prefix_len,), device=DEVICE, dtype=torch.int32)
    seq_lens = prefix_lens + q_lens
    max_seq_len = int(seq_lens.max().item())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert max_blocks == PRODUCTION_MAX_SEQ_LEN // BLOCK_SIZE
    num_pages = max_blocks

    cu_seqlens = torch.zeros(2, device=DEVICE, dtype=torch.int32)
    cu_seqlens[1] = q_len
    block_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(1, max_blocks)
    idx_q = torch.randn(q_len, num_idx_heads, head_dim, device=DEVICE)
    index_kv_cache = _allocate_index_kv_cache(num_pages, head_dim, index_layout)
    for block_id in range(max_blocks):
        page = int(block_table[0, block_id].item())
        _fill_index_block(index_kv_cache, page, block_id + 1)

    sm_scale = head_dim**-0.5
    score = minimax_m3_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        max_query_len=q_len,
        max_seq_len=max_seq_len,
        num_kv_heads=num_idx_heads,
        sm_scale=sm_scale,
    )
    actual = minimax_m3_index_topk(
        score,
        cu_seqlens,
        prefix_lens,
        max_query_len=q_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    expected = _reference_index_topk(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
        sm_scale,
    )
    _synchronize()
    _assert_topk_indices_equal_unordered(actual, expected)


@pytest.mark.parametrize("index_layout", ["3d"])
@pytest.mark.parametrize("decode_query_len", [1, 4])
@pytest.mark.parametrize("num_padded_reqs", [0, 2])
def test_decode_index_topk_correctness(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
    index_layout: str,
    decode_query_len: int,
    num_padded_reqs: int,
) -> None:
    topk = 6
    init_blocks = 0
    local_blocks = 1
    num_idx_heads = 2
    head_dim = 16
    active_seq_lens = torch.tensor((7, 129, 1025), device=DEVICE, dtype=torch.int32)
    q_lens = torch.full_like(active_seq_lens, decode_query_len)
    prefix_lens = active_seq_lens - decode_query_len
    active_batch = active_seq_lens.numel()
    batch = active_batch + num_padded_reqs
    seq_lens = torch.cat(
        [
            active_seq_lens,
            torch.zeros(num_padded_reqs, device=DEVICE, dtype=torch.int32),
        ]
    )
    max_seq_len = int(active_seq_lens.max().item())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = active_batch * max_blocks

    active_block_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(active_batch, max_blocks)
    block_table = torch.zeros(batch, max_blocks, device=DEVICE, dtype=torch.int32)
    block_table[:active_batch] = active_block_table
    idx_q = torch.randn(batch * decode_query_len, num_idx_heads, head_dim, device=DEVICE)
    index_kv_cache = torch.randn(
        *_allocate_index_kv_cache(num_pages, head_dim, index_layout).shape,
        device=DEVICE,
    )

    actual = minimax_m3_index_decode(
        idx_q,
        index_kv_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        num_kv_heads=num_idx_heads,
        sm_scale=head_dim**-0.5,
        decode_query_len=decode_query_len,
    )
    expected = torch.full_like(actual, -1)
    active_tokens = active_batch * decode_query_len
    expected[:, :active_tokens] = _reference_index_topk(
        idx_q[:active_tokens],
        index_kv_cache,
        block_table[:active_batch],
        q_lens,
        active_seq_lens,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
        head_dim**-0.5,
    )
    _synchronize()
    _assert_topk_indices_equal_unordered(actual, expected)


@pytest.mark.parametrize("index_layout", ["3d"])
@pytest.mark.parametrize("decode_query_len", [1, PRODUCTION_MTP_DECODE_QUERY_LEN])
@pytest.mark.parametrize("num_reqs", [1, 2])
def test_decode_index_topk_production_cudagraph_shape(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
    index_layout: str,
    decode_query_len: int,
    num_reqs: int,
) -> None:
    """Reproduce online cudagraph decode shapes with production topk=16.

    Online serve (max-num-seqs=2, FULL_DECODE_ONLY) profiles decode with
    total_q in {1, 2} for decode_query_len=1, or {2, 4} when MTP is enabled.
    Covers sparse_topk_blocks=16 with 1 index head per rank (TP>=4).
    """
    total_q = num_reqs * decode_query_len
    num_idx_heads = PRODUCTION_NUM_IDX_HEADS_PER_RANK
    head_dim = PRODUCTION_INDEX_HEAD_DIM
    topk_width = _topk_compute_width(PRODUCTION_SPARSE_TOPK)
    select_width = _topk_select_width(PRODUCTION_SPARSE_TOPK)
    assert topk_width == 16, f"expected production decode BLOCK_SIZE_T=16, got {topk_width}"
    assert select_width == 128, f"expected production decode BLOCK_SIZE_K=128, got {select_width}"

    seq_lens = torch.full((num_reqs,), 10240, device=DEVICE, dtype=torch.int32)
    max_seq_len = int(seq_lens.max().item())
    max_blocks = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = num_reqs * max_blocks
    block_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(num_reqs, max_blocks)
    idx_q = torch.randn(total_q, num_idx_heads, head_dim, device=DEVICE)
    index_kv_cache = torch.randn(
        *_allocate_index_kv_cache(num_pages, head_dim, index_layout).shape,
        device=DEVICE,
    )

    actual = minimax_m3_index_decode(
        idx_q,
        index_kv_cache,
        block_table,
        seq_lens,
        max_seq_len=max_seq_len,
        topk=PRODUCTION_SPARSE_TOPK,
        init_blocks=PRODUCTION_INIT_BLOCKS,
        local_blocks=PRODUCTION_LOCAL_BLOCKS,
        num_kv_heads=num_idx_heads,
        sm_scale=head_dim**-0.5,
        decode_query_len=decode_query_len,
    )
    _synchronize()

    q_lens = torch.full((num_reqs,), decode_query_len, device=DEVICE, dtype=torch.int32)
    prefix_lens = seq_lens - q_lens
    expected = _reference_index_topk(
        idx_q,
        index_kv_cache,
        block_table,
        q_lens,
        seq_lens,
        prefix_lens,
        PRODUCTION_SPARSE_TOPK,
        PRODUCTION_INIT_BLOCKS,
        PRODUCTION_LOCAL_BLOCKS,
        head_dim**-0.5,
    )
    _assert_topk_indices_equal_unordered(actual, expected)


# ---------------------------------------------------------------------------
# Sparse attention Triton kernels (prefill / decode)
# ---------------------------------------------------------------------------


def _assert_sparse_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    backend: SparseAttnBackend = "triton",
    kv_dtype: torch.dtype = DTYPE,
) -> None:
    mean_atol, max_atol = _sparse_tolerances(backend, kv_dtype)
    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < mean_atol, f"mean error {error.mean().item():.6g} >= {mean_atol} (backend={backend})"
    assert error.max().item() < max_atol, f"max error {error.max().item():.6g} >= {max_atol} (backend={backend})"


@pytest.mark.parametrize(
    ("backend", "kv_dtype", "softmax_precision", "allows_mixed_error"),
    [
        ("torch_npu", torch.bfloat16, 1, True),
        ("torch_npu", torch.bfloat16, 0, False),
        ("torch_npu", torch.float16, 1, False),
        ("torch_npu", torch.float8_e4m3fn, 1, False),
        ("triton", torch.bfloat16, 1, False),
        ("triton", torch.bfloat16, 0, False),
    ],
)
def test_sparse_attention_tolerance_scope(backend, kv_dtype, softmax_precision, allows_mixed_error, monkeypatch):
    monkeypatch.setitem(globals(), "_gbsa_softmax_precision", lambda _: softmax_precision)
    expected = torch.zeros(512, dtype=torch.bfloat16)
    actual = torch.full_like(expected, 2**-11)
    if allows_mixed_error:
        _assert_sparse_close(actual, expected, backend=backend, kv_dtype=kv_dtype)
    else:
        with pytest.raises(AssertionError, match="mean error"):
            _assert_sparse_close(actual, expected, backend=backend, kv_dtype=kv_dtype)

    actual.zero_()
    actual[0] = 3 * 2**-7
    if allows_mixed_error:
        _assert_sparse_close(actual, expected, backend=backend, kv_dtype=kv_dtype)
    else:
        with pytest.raises(AssertionError, match="max error"):
            _assert_sparse_close(actual, expected, backend=backend, kv_dtype=kv_dtype)

    # Mean error stays below even the FP32 budget, but the outlier must fail.
    actual[0] = 2**-4
    with pytest.raises(AssertionError, match="max error"):
        _assert_sparse_close(actual, expected, backend=backend, kv_dtype=kv_dtype)


def _allocate_main_kv_cache_fused(
    num_pages: int,
    *,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = HEAD_DIM,
    device: str = DEVICE,
    dtype: torch.dtype = DTYPE,
) -> torch.Tensor:
    """Logical NHD main cache ``[num_blocks, 2, block, num_kv_heads, head_dim]``."""
    return torch.randn(
        num_pages,
        2,
        BLOCK_SIZE,
        num_kv_heads,
        head_dim,
        device=device,
        dtype=dtype,
    )


def _main_kv_cache_for_kernel(
    kv_cache_fused: torch.Tensor,
    layout: str = PRODUCTION_KV_CACHE_LAYOUT,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    key_cache, value_cache = kv_cache_fused.unbind(1)
    if layout == "ascend":
        return torch.stack((key_cache, value_cache), dim=0)
    raise ValueError(f"Unsupported kv cache layout for Ascend tests: {layout}")


def _reference_sparse_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    *,
    num_q_heads: int = NUM_Q_HEADS,
    num_kv_heads: int = NUM_KV_HEADS,
    sm_scale: float = SM_SCALE,
) -> torch.Tensor:
    out = torch.empty_like(q, dtype=torch.float32)
    gqa_group_size = num_q_heads // num_kv_heads
    q_start = 0
    for req_id, (q_len, seq_len, prefix_len) in enumerate(
        zip(q_lens.tolist(), seq_lens.tolist(), prefix_lens.tolist())
    ):
        q_end = q_start + q_len
        q_req = q[q_start:q_end]
        positions = torch.arange(seq_len, device=q.device)
        pages = block_table[req_id, positions // BLOCK_SIZE]
        rows = positions % BLOCK_SIZE
        k_req = kv_cache[pages, 0, rows]
        v_req = kv_cache[pages, 1, rows].float()

        q_pos = prefix_len + torch.arange(q_len, device=q.device)
        key_blocks = positions // BLOCK_SIZE
        causal_mask = positions.unsqueeze(0) <= q_pos.unsqueeze(1)

        for kv_head in range(num_kv_heads):
            selected = topk_idx[kv_head, q_start:q_end]
            selected_mask = (key_blocks[None, :, None] == selected[:, None, :]).any(-1)
            mask = causal_mask & selected_mask
            head_start = kv_head * gqa_group_size
            head_end = head_start + gqa_group_size

            q_heads = q_req[:, head_start:head_end].transpose(0, 1).float()
            k_head = k_req[:, kv_head].T.expand(gqa_group_size, -1, -1).float()
            scores = torch.bmm(q_heads, k_head)
            scores = scores.transpose(0, 1) * sm_scale
            probs = torch.softmax(scores.masked_fill(~mask[:, None, :], -float("inf")), -1)
            out[q_start:q_end, head_start:head_end] = torch.einsum("qhk,kd->qhd", probs, v_req[:, kv_head])
        q_start += q_len
    return out.to(q.dtype)


def _build_prefill_topk_idx(
    q_lens_t: torch.Tensor,
    prefix_lens: torch.Tensor,
    total_q: int,
    *,
    num_kv_heads: int = NUM_KV_HEADS,
    topk: int = TOPK,
) -> torch.Tensor:
    topk_idx = torch.full((num_kv_heads, total_q, topk), -1, device=DEVICE, dtype=torch.int32)
    q_start = 0
    for q_len, prefix_len in zip(q_lens_t.tolist(), prefix_lens.tolist()):
        for local_q in range(q_len):
            current_block = (prefix_len + local_q) // BLOCK_SIZE
            older_blocks = torch.randperm(current_block, device=DEVICE, dtype=torch.int32)
            selected = torch.cat(
                [
                    torch.tensor([current_block], device=DEVICE, dtype=torch.int32),
                    older_blocks[: topk - 1],
                ]
            )
            topk_idx[:, q_start + local_q, : selected.numel()] = selected
        q_start += q_len
    return topk_idx


def _build_decode_inputs(
    seq_lens_list: tuple[int, ...],
    decode_query_len: int = 1,
    num_padded_reqs: int = 0,
    *,
    num_q_heads: int = NUM_Q_HEADS,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = HEAD_DIM,
    topk: int = TOPK,
):
    active_batch = len(seq_lens_list)
    batch = active_batch + num_padded_reqs
    pages_per_req = [(s + BLOCK_SIZE - 1) // BLOCK_SIZE for s in seq_lens_list]
    max_blocks = max(pages_per_req)
    num_pages = sum(pages_per_req)
    physical_pages = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32)
    block_table = torch.zeros(batch, max_blocks, device=DEVICE, dtype=torch.int32)
    base_page = 0
    for req_id, num_req_pages in enumerate(pages_per_req):
        block_table[req_id, :num_req_pages] = physical_pages[base_page : base_page + num_req_pages]
        base_page += num_req_pages

    seq_lens = torch.tensor(
        (*seq_lens_list, *([0] * num_padded_reqs)),
        device=DEVICE,
        dtype=torch.int32,
    )
    q = torch.randn(batch * decode_query_len, num_q_heads, head_dim, device=DEVICE, dtype=DTYPE)

    topk_idx = torch.full(
        (num_kv_heads, batch * decode_query_len, topk),
        -1,
        device=DEVICE,
        dtype=torch.int32,
    )
    token_id = 0
    for seq_len in seq_lens_list:
        for local_q in range(decode_query_len):
            query_pos = seq_len - decode_query_len + local_q
            current_block = query_pos // BLOCK_SIZE
            older_blocks = torch.randperm(current_block, device=DEVICE, dtype=torch.int32)
            selected = torch.cat(
                [
                    torch.tensor([current_block], device=DEVICE, dtype=torch.int32),
                    older_blocks[: topk - 1],
                ]
            )
            topk_idx[:, token_id, : selected.numel()] = selected
            token_id += 1

    return q, block_table, seq_lens, topk_idx, num_pages


@pytest.mark.parametrize(
    ("q_lens", "kv_lens"),
    [
        ((129, 257), (129, 257)),
        ((65, 129, 257), (129, 257, 385)),
    ],
)
def test_prefill_sparse_attention_correctness(
    msa_m3_sparse_backend: SparseAttnBackend,
    q_lens: tuple[int, ...],
    kv_lens: tuple[int, ...],
) -> None:
    assert len(q_lens) == len(kv_lens)
    assert all(kv_len >= q_len for q_len, kv_len in zip(q_lens, kv_lens))

    torch.manual_seed(0)
    batch = len(q_lens)
    pages_per_req = [(kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE for kv_len in kv_lens]
    max_blocks = max(pages_per_req)
    num_pages = sum(pages_per_req)
    physical_pages = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32)
    block_table = torch.zeros(batch, max_blocks, device=DEVICE, dtype=torch.int32)
    base_page = 0
    for req_id, num_req_pages in enumerate(pages_per_req):
        block_table[req_id, :num_req_pages] = physical_pages[base_page : base_page + num_req_pages]
        base_page += num_req_pages

    q_lens_t = torch.tensor(q_lens, device=DEVICE, dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, device=DEVICE, dtype=torch.int32)
    prefix_lens = seq_lens - q_lens_t
    cu_seqlens = torch.zeros(batch + 1, device=DEVICE, dtype=torch.int32)
    cu_seqlens[1:] = q_lens_t.cumsum(0)
    total_q = sum(q_lens)
    max_seqlen_q = max(q_lens)

    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    kv_cache_fused = _allocate_main_kv_cache_fused(num_pages)
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)
    topk_idx = _build_prefill_topk_idx(q_lens_t, prefix_lens, total_q)

    actual = torch.empty_like(q)
    _run_prefill_sparse_attention(
        msa_m3_sparse_backend,
        q=q,
        kv_cache=kv_cache,
        kv_cache_fused=kv_cache_fused,
        topk_idx=topk_idx,
        block_table=block_table,
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        q_lens_t=q_lens_t,
        prefix_lens=prefix_lens,
        max_seqlen_q=max_seqlen_q,
        num_kv_heads=NUM_KV_HEADS,
        sm_scale=SM_SCALE,
        output=actual,
    )
    _synchronize()

    expected = _reference_sparse_attn(
        q,
        kv_cache_fused,
        topk_idx,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens,
    )
    _assert_sparse_close(actual, expected, backend=msa_m3_sparse_backend)


@pytest.mark.parametrize(
    ("tensor_parallel_size", "num_q_heads"),
    [
        (8, PRODUCTION_TP8_NUM_Q_HEADS),
        (16, PRODUCTION_TP16_NUM_Q_HEADS),
    ],
)
def test_prefill_sparse_attention_production_long_sequence(
    msa_m3_sparse_backend: SparseAttnBackend,
    tensor_parallel_size: int,
    num_q_heads: int,
) -> None:
    """Sparse prefill at online max context (10240 KV tokens, 80 blocks).

    The basic correctness tests cap kv_lens at 385; production-shape tests stop
    at 8224. This case matches ``--max-model-len 10240`` decode/prefill serve.
    """
    del tensor_parallel_size  # encoded via num_q_heads
    num_kv_heads = PRODUCTION_NUM_KV_HEADS_PER_RANK
    head_dim = HEAD_DIM
    sm_scale = head_dim**-0.5
    q_len = PRODUCTION_LONG_PREFILL_QUERY_LEN
    kv_len = PRODUCTION_MAX_SEQ_LEN

    torch.manual_seed(0)
    batch = 1
    max_blocks = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_pages = max_blocks
    block_table = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32).reshape(1, max_blocks)

    q_lens_t = torch.tensor((q_len,), device=DEVICE, dtype=torch.int32)
    seq_lens = torch.tensor((kv_len,), device=DEVICE, dtype=torch.int32)
    prefix_lens = seq_lens - q_lens_t
    cu_seqlens = torch.zeros(batch + 1, device=DEVICE, dtype=torch.int32)
    cu_seqlens[1] = q_len

    q = torch.randn(q_len, num_q_heads, head_dim, device=DEVICE, dtype=DTYPE)
    kv_cache_fused = _allocate_main_kv_cache_fused(num_pages, num_kv_heads=num_kv_heads, head_dim=head_dim)
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)
    topk_idx = _build_prefill_topk_idx(
        q_lens_t,
        prefix_lens,
        q_len,
        num_kv_heads=num_kv_heads,
        topk=PRODUCTION_SPARSE_TOPK,
    )

    actual = torch.empty_like(q)
    _run_prefill_sparse_attention(
        msa_m3_sparse_backend,
        q=q,
        kv_cache=kv_cache,
        kv_cache_fused=kv_cache_fused,
        topk_idx=topk_idx,
        block_table=block_table,
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        q_lens_t=q_lens_t,
        prefix_lens=prefix_lens,
        max_seqlen_q=q_len,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        output=actual,
    )
    _synchronize()

    expected = _reference_sparse_attn(
        q,
        kv_cache_fused,
        topk_idx,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
    )
    _assert_sparse_close(actual, expected, backend=msa_m3_sparse_backend)


@pytest.mark.parametrize(
    ("tensor_parallel_size", "num_q_heads"),
    [
        (8, PRODUCTION_TP8_NUM_Q_HEADS),
        (16, PRODUCTION_TP16_NUM_Q_HEADS),
    ],
)
@pytest.mark.parametrize("num_reqs", [1, 2])
def test_prefill_sparse_attention_production_shape(
    msa_m3_sparse_backend: SparseAttnBackend,
    tensor_parallel_size: int,
    num_q_heads: int,
    num_reqs: int,
) -> None:
    """Sparse prefill with per-rank heads matching TP=8 / TP=16 online serve."""
    del tensor_parallel_size  # encoded via num_q_heads
    num_kv_heads = PRODUCTION_NUM_KV_HEADS_PER_RANK
    head_dim = HEAD_DIM
    sm_scale = head_dim**-0.5

    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    if num_reqs == 1:
        q_lens = (64,)
        kv_lens = (4096 + 64,)
    else:
        q_lens = (64, 32)
        kv_lens = (4096 + 64, 8192 + 32)

    torch.manual_seed(0)
    batch = len(q_lens)
    pages_per_req = [(kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE for kv_len in kv_lens]
    max_blocks = max(pages_per_req)
    num_pages = sum(pages_per_req)
    physical_pages = torch.randperm(num_pages, device=DEVICE, dtype=torch.int32)
    block_table = torch.zeros(batch, max_blocks, device=DEVICE, dtype=torch.int32)
    base_page = 0
    for req_id, num_req_pages in enumerate(pages_per_req):
        block_table[req_id, :num_req_pages] = physical_pages[base_page : base_page + num_req_pages]
        base_page += num_req_pages

    q_lens_t = torch.tensor(q_lens, device=DEVICE, dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, device=DEVICE, dtype=torch.int32)
    prefix_lens = seq_lens - q_lens_t
    cu_seqlens = torch.zeros(batch + 1, device=DEVICE, dtype=torch.int32)
    cu_seqlens[1:] = q_lens_t.cumsum(0)
    total_q = sum(q_lens)
    max_seqlen_q = max(q_lens)

    q = torch.randn(total_q, num_q_heads, head_dim, device=DEVICE, dtype=DTYPE)
    kv_cache_fused = _allocate_main_kv_cache_fused(num_pages, num_kv_heads=num_kv_heads, head_dim=head_dim)
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)
    topk_idx = _build_prefill_topk_idx(
        q_lens_t,
        prefix_lens,
        total_q,
        num_kv_heads=num_kv_heads,
        topk=PRODUCTION_SPARSE_TOPK,
    )

    actual = torch.empty_like(q)
    _run_prefill_sparse_attention(
        msa_m3_sparse_backend,
        q=q,
        kv_cache=kv_cache,
        kv_cache_fused=kv_cache_fused,
        topk_idx=topk_idx,
        block_table=block_table,
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        q_lens_t=q_lens_t,
        prefix_lens=prefix_lens,
        max_seqlen_q=max_seqlen_q,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        output=actual,
    )
    _synchronize()

    expected = _reference_sparse_attn(
        q,
        kv_cache_fused,
        topk_idx,
        block_table,
        q_lens_t,
        seq_lens,
        prefix_lens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
    )
    _assert_sparse_close(actual, expected, backend=msa_m3_sparse_backend)


@pytest.mark.parametrize(
    "seq_lens_list,decode_query_len,num_padded_reqs",
    [
        ((130, 257), 1, 0),
        ((130, 257), 4, 2),
        ((129, 200, 384), 1, 2),
        ((129, 200, 384), 4, 0),
    ],
)
def test_decode_sparse_attention_correctness(
    msa_m3_sparse_backend: SparseAttnBackend,
    seq_lens_list: tuple[int, ...],
    decode_query_len: int,
    num_padded_reqs: int,
) -> None:
    torch.manual_seed(0)
    q, block_table, seq_lens, topk_idx, num_pages = _build_decode_inputs(
        seq_lens_list, decode_query_len, num_padded_reqs
    )
    kv_cache_fused = _allocate_main_kv_cache_fused(num_pages)
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)

    actual = torch.empty_like(q)
    active_batch = len(seq_lens_list)
    _run_decode_sparse_attention(
        msa_m3_sparse_backend,
        q=q,
        kv_cache=kv_cache,
        kv_cache_fused=kv_cache_fused,
        topk_idx=topk_idx,
        block_table=block_table,
        seq_lens=seq_lens,
        num_kv_heads=NUM_KV_HEADS,
        sm_scale=SM_SCALE,
        output=actual,
        decode_query_len=decode_query_len,
        active_batch=active_batch,
    )
    _synchronize()

    active_tokens = active_batch * decode_query_len
    q_lens_t = torch.full((active_batch,), decode_query_len, device=DEVICE, dtype=torch.int32)
    active_seq_lens = seq_lens[:active_batch]
    prefix_lens = active_seq_lens - q_lens_t
    expected = _reference_sparse_attn(
        q[:active_tokens],
        kv_cache_fused,
        topk_idx[:, :active_tokens],
        block_table[:active_batch],
        q_lens_t,
        active_seq_lens,
        prefix_lens,
    )
    _assert_sparse_close(actual[:active_tokens], expected, backend=msa_m3_sparse_backend)


@pytest.mark.parametrize(
    ("tensor_parallel_size", "num_q_heads"),
    [
        (8, PRODUCTION_TP8_NUM_Q_HEADS),
        (16, PRODUCTION_TP16_NUM_Q_HEADS),
    ],
)
@pytest.mark.parametrize("decode_query_len", [1, PRODUCTION_MTP_DECODE_QUERY_LEN])
@pytest.mark.parametrize("num_reqs", [1, 2])
def test_decode_sparse_attention_production_shape(
    msa_m3_sparse_backend: SparseAttnBackend,
    tensor_parallel_size: int,
    num_q_heads: int,
    decode_query_len: int,
    num_reqs: int,
) -> None:
    """Sparse decode with per-rank GQA matching TP=8 / TP=16 and optional MTP."""
    del tensor_parallel_size  # encoded via num_q_heads
    num_kv_heads = PRODUCTION_NUM_KV_HEADS_PER_RANK
    head_dim = HEAD_DIM
    sm_scale = head_dim**-0.5
    seq_lens_list = (10240,) if num_reqs == 1 else (10240, 8192)

    torch.manual_seed(0)
    q, block_table, seq_lens, topk_idx, num_pages = _build_decode_inputs(
        seq_lens_list,
        decode_query_len,
        num_padded_reqs=0,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        topk=PRODUCTION_SPARSE_TOPK,
    )
    kv_cache_fused = _allocate_main_kv_cache_fused(num_pages, num_kv_heads=num_kv_heads, head_dim=head_dim)
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)

    actual = torch.empty_like(q)
    active_batch = len(seq_lens_list)
    _run_decode_sparse_attention(
        msa_m3_sparse_backend,
        q=q,
        kv_cache=kv_cache,
        kv_cache_fused=kv_cache_fused,
        topk_idx=topk_idx,
        block_table=block_table,
        seq_lens=seq_lens,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        output=actual,
        decode_query_len=decode_query_len,
        active_batch=active_batch,
    )
    _synchronize()

    active_tokens = active_batch * decode_query_len
    q_lens_t = torch.full((active_batch,), decode_query_len, device=DEVICE, dtype=torch.int32)
    active_seq_lens = seq_lens[:active_batch]
    prefix_lens = active_seq_lens - q_lens_t
    expected = _reference_sparse_attn(
        q[:active_tokens],
        kv_cache_fused,
        topk_idx[:, :active_tokens],
        block_table[:active_batch],
        q_lens_t,
        active_seq_lens,
        prefix_lens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
    )
    _assert_sparse_close(actual[:active_tokens], expected, backend=msa_m3_sparse_backend)


# ---------------------------------------------------------------------------
# Decode sparse attention boundary / robustness (synthetic adversarial metadata)
# ---------------------------------------------------------------------------

_DECODE_BOUNDARY_BASE_SEED = 20260701
_DECODE_BOUNDARY_RANDOM_ROUNDS = max(
    0,
    int(os.environ.get("MINIMAX_M3_DECODE_BOUNDARY_ROUNDS", "4")),
)
_DECODE_BOUNDARY_REPEAT_LAUNCHES = max(
    1,
    int(os.environ.get("MINIMAX_M3_DECODE_BOUNDARY_REPEATS", "8")),
)
_DECODE_BOUNDARY_MEAN_ATOL = 2.5e-3
_DECODE_BOUNDARY_MAX_ATOL = 5.5e-2


@dataclass(frozen=True)
class _DecodeBoundaryGeometry:
    batch: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    max_blocks: int
    decode_query_len: int


def _decode_visibility_limits(
    seq_lens: Sequence[int],
    decode_query_len: int,
) -> list[int]:
    limits: list[int] = []
    for seq_len in seq_lens:
        for query_offset in range(decode_query_len):
            query_pos = seq_len - decode_query_len + query_offset
            limits.append(max(query_pos + 1, 0))
    return limits


def _visible_logical_block_count(limit: int, max_blocks: int) -> int:
    return min(max_blocks, (max(limit, 0) + BLOCK_SIZE - 1) // BLOCK_SIZE)


def _choose_adversarial_topk_blocks(
    *,
    visible_limit: int,
    max_blocks: int,
    max_topk: int,
    pattern: str,
    rng: random.Random,
) -> list[int]:
    """Packed unique top-k prefix; tail padded with -1 in the caller."""
    visible_count = _visible_logical_block_count(visible_limit, max_blocks)
    visible = list(range(visible_count))
    future = list(range(visible_count, max_blocks))
    all_blocks = list(range(max_blocks))
    selected: list[int] = []

    def append(block: int) -> None:
        if block not in selected and len(selected) < max_topk:
            selected.append(block)

    if pattern == "empty":
        return selected

    if pattern == "future_only":
        if future:
            rng.shuffle(future)
            for block in future[: max(1, min(len(future), rng.randint(1, 4)))]:
                append(block)
        return selected

    if pattern == "future_then_visible":
        if future:
            append(future[rng.randrange(len(future))])
        if visible:
            append(visible[rng.randrange(len(visible))])
        remainder = all_blocks[:]
        rng.shuffle(remainder)
        for block in remainder:
            if len(selected) >= min(max_topk, 5):
                break
            append(block)
        return selected

    if pattern != "random_mixed":
        raise ValueError(f"Unknown top-k pattern: {pattern}")

    candidates = all_blocks[:]
    rng.shuffle(candidates)
    if future and rng.randrange(3) == 0:
        append(future[rng.randrange(len(future))])
    desired = rng.randint(0, min(max_topk, max_blocks))
    for block in candidates:
        if len(selected) >= desired:
            break
        append(block)
    return selected


def _build_adversarial_decode_topk(
    *,
    num_kv_heads: int,
    total_q: int,
    max_blocks: int,
    visible_limits: Sequence[int],
    pattern: str,
    seed: int,
    topk: int = TOPK,
) -> torch.Tensor:
    assert len(visible_limits) == total_q
    cpu = torch.full((num_kv_heads, total_q, topk), -1, dtype=torch.int32)
    for kv_head in range(num_kv_heads):
        for token_id, limit in enumerate(visible_limits):
            rng = random.Random(seed + kv_head * 100_003 + token_id * 1_009)
            selected = _choose_adversarial_topk_blocks(
                visible_limit=limit,
                max_blocks=max_blocks,
                max_topk=topk,
                pattern=pattern,
                rng=rng,
            )
            if selected:
                cpu[kv_head, token_id, : len(selected)] = torch.tensor(
                    selected,
                    dtype=torch.int32,
                )
    return cpu.to(device=DEVICE)


def _make_shuffled_block_table(
    *,
    batch: int,
    max_blocks: int,
    seed: int,
) -> tuple[torch.Tensor, int]:
    num_pages = batch * max_blocks + 5
    rng = random.Random(seed)
    pages = list(range(num_pages))
    rng.shuffle(pages)
    rows = [pages[req * max_blocks : (req + 1) * max_blocks] for req in range(batch)]
    return torch.tensor(rows, device=DEVICE, dtype=torch.int32), num_pages


def _make_boundary_kv_cache_fused(
    num_pages: int,
    *,
    num_kv_heads: int,
    head_dim: int,
    seed: int,
    dtype: torch.dtype = DTYPE,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    kv = (
        torch.randn(
            (num_pages, 2, BLOCK_SIZE, num_kv_heads, head_dim),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.25
    )
    page_bias = torch.arange(num_pages, dtype=torch.float32).reshape(num_pages, 1, 1, 1) * 0.015625
    kv[:, 0] = kv[:, 0] + page_bias * 0.5
    kv[:, 1] = kv[:, 1] + page_bias
    return kv.to(device=DEVICE, dtype=dtype)


def _make_boundary_query(
    total_q: int,
    num_q_heads: int,
    head_dim: int,
    *,
    seed: int,
    dtype: torch.dtype = DTYPE,
    noncontiguous: bool,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    if not noncontiguous:
        return (
            torch.randn(
                (total_q, num_q_heads, head_dim),
                generator=generator,
                dtype=torch.float32,
            )
            * 0.25
        ).to(device=DEVICE, dtype=dtype)
    base = (
        torch.randn(
            (total_q, num_q_heads, head_dim * 2),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.25
    ).to(device=DEVICE, dtype=dtype)
    return base[..., ::2]


def _build_decode_boundary_inputs(
    *,
    seed: int,
    geometry: _DecodeBoundaryGeometry,
    seq_lens_list: tuple[int, ...],
    pattern: str,
    noncontiguous_q: bool = False,
    topk: int = TOPK,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    assert len(seq_lens_list) == geometry.batch
    dq = geometry.decode_query_len
    total_q = geometry.batch * dq
    assert geometry.num_q_heads % geometry.num_kv_heads == 0

    block_table, num_pages = _make_shuffled_block_table(
        batch=geometry.batch,
        max_blocks=geometry.max_blocks,
        seed=seed + 11,
    )
    kv_cache_fused = _make_boundary_kv_cache_fused(
        num_pages,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
        seed=seed + 29,
    )
    q = _make_boundary_query(
        total_q,
        geometry.num_q_heads,
        geometry.head_dim,
        seed=seed + 47,
        noncontiguous=noncontiguous_q,
    )
    limits = _decode_visibility_limits(seq_lens_list, dq)
    topk_idx = _build_adversarial_decode_topk(
        num_kv_heads=geometry.num_kv_heads,
        total_q=total_q,
        max_blocks=geometry.max_blocks,
        visible_limits=limits,
        pattern=pattern,
        seed=seed + 71,
        topk=topk,
    )
    seq_lens = torch.tensor(seq_lens_list, device=DEVICE, dtype=torch.int32)
    return q, kv_cache_fused, topk_idx, block_table, seq_lens, num_pages


def _selected_decode_positions(
    topk_row: torch.Tensor,
    *,
    visible_limit: int,
) -> torch.Tensor:
    positions: list[torch.Tensor] = []
    seen: set[int] = set()
    for raw in topk_row.detach().cpu().tolist():
        block = int(raw)
        if block < 0 or block in seen:
            continue
        seen.add(block)
        start = block * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, max(visible_limit, 0))
        if start < end:
            positions.append(torch.arange(start, end, device=DEVICE, dtype=torch.long))
    if not positions:
        return torch.empty((0,), device=DEVICE, dtype=torch.long)
    return torch.cat(positions)


def _reference_decode_sparse_boundary(
    q: torch.Tensor,
    kv_cache_fused: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    decode_query_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    sm_scale: float,
) -> torch.Tensor:
    total_q, _, _ = q.shape
    group_size = num_q_heads // num_kv_heads
    out = torch.zeros_like(q, dtype=torch.float32)
    seq_lens_list = [int(x) for x in seq_lens.detach().cpu().tolist()]
    limit_for_token = _decode_visibility_limits(seq_lens_list, decode_query_len)
    request_for_token = [token_id // decode_query_len for token_id in range(total_q)]

    for token_id in range(total_q):
        req_id = request_for_token[token_id]
        visible_limit = limit_for_token[token_id]
        for kv_head in range(num_kv_heads):
            positions = _selected_decode_positions(
                topk_idx[kv_head, token_id],
                visible_limit=visible_limit,
            )
            if positions.numel() == 0:
                continue
            logical_blocks = positions // BLOCK_SIZE
            page_rows = positions % BLOCK_SIZE
            pages = block_table[req_id, logical_blocks].long()
            k = kv_cache_fused[pages, 0, page_rows, kv_head].float()
            v = kv_cache_fused[pages, 1, page_rows, kv_head].float()
            begin = kv_head * group_size
            end = begin + group_size
            scores = torch.matmul(q[token_id, begin:end].float(), k.T) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            out[token_id, begin:end] = torch.matmul(probs, v)

    return out.to(dtype=q.dtype)


def _decode_boundary_case_hint(
    *,
    name: str,
    seed: int,
    geometry: _DecodeBoundaryGeometry,
    seq_lens_list: tuple[int, ...],
    pattern: str,
    topk_idx: torch.Tensor,
) -> str:
    return (
        f"decode_boundary:{name}; seed={seed}; pattern={pattern}; "
        f"seq_lens={list(seq_lens_list)}; dq={geometry.decode_query_len}; "
        f"q_heads={geometry.num_q_heads}; kv_heads={geometry.num_kv_heads}; "
        f"topk_preview={topk_idx[:, : min(topk_idx.shape[1], 4)].detach().cpu().tolist()}"
    )


def _assert_sparse_finite_and_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    hint: str,
) -> None:
    nonfinite = ~torch.isfinite(actual)
    if nonfinite.any():
        first = int(nonfinite.reshape(-1).nonzero()[0].item())
        raise AssertionError(
            f"{hint}; output has {int(nonfinite.sum().item())} non-finite elements; "
            f"first_flat={first}; actual={actual.reshape(-1)[first].float().item()}"
        )
    error = (actual.float() - expected.float()).abs()
    mean_error = error.mean().item()
    max_error = error.max().item()
    if mean_error >= _DECODE_BOUNDARY_MEAN_ATOL or max_error >= _DECODE_BOUNDARY_MAX_ATOL:
        worst = int(error.reshape(-1).argmax().item())
        raise AssertionError(
            f"{hint}; mean_error={mean_error:.6g} "
            f"(tol={_DECODE_BOUNDARY_MEAN_ATOL}); "
            f"max_error={max_error:.6g} (tol={_DECODE_BOUNDARY_MAX_ATOL}); "
            f"worst_flat={worst}; actual={actual.reshape(-1)[worst].float().item():.6g}; "
            f"expected={expected.reshape(-1)[worst].float().item():.6g}"
        )


def _decode_boundary_length(round_id: int, *, max_tokens: int, rng: random.Random) -> int:
    boundaries = [
        0,
        1,
        BLOCK_SIZE - 1,
        BLOCK_SIZE,
        BLOCK_SIZE + 1,
        2 * BLOCK_SIZE - 1,
        2 * BLOCK_SIZE,
        2 * BLOCK_SIZE + 1,
        3 * BLOCK_SIZE - 1,
        3 * BLOCK_SIZE + 3,
    ]
    value = boundaries[round_id % len(boundaries)]
    if round_id >= len(boundaries):
        value = rng.randint(0, max_tokens)
    return min(max(value, 0), max_tokens)


def _decode_boundary_fixed_plans() -> list[tuple[str, _DecodeBoundaryGeometry, tuple[int, ...], str, bool]]:
    return [
        (
            "boundary_future_then_visible",
            _DecodeBoundaryGeometry(2, 8, 1, 128, 5, decode_query_len=1),
            (BLOCK_SIZE, BLOCK_SIZE + 1),
            "future_then_visible",
            False,
        ),
        (
            "all_future_selected_blocks",
            _DecodeBoundaryGeometry(2, 8, 1, 64, 5, decode_query_len=1),
            (BLOCK_SIZE, 1),
            "future_only",
            False,
        ),
        (
            "all_topk_padding_and_zero_length_request",
            _DecodeBoundaryGeometry(3, 8, 2, 64, 5, decode_query_len=2),
            (0, BLOCK_SIZE, 2 * BLOCK_SIZE + 1),
            "empty",
            True,
        ),
        (
            "multi_token_cross_page_boundary",
            _DecodeBoundaryGeometry(2, 16, 2, 128, 6, decode_query_len=4),
            (BLOCK_SIZE + 2, 2 * BLOCK_SIZE + 1),
            "future_then_visible",
            False,
        ),
        (
            "long_context_shuffled_pages",
            _DecodeBoundaryGeometry(2, 16, 4, 64, 8, decode_query_len=1),
            (3 * BLOCK_SIZE + 3, 5 * BLOCK_SIZE + 7),
            "random_mixed",
            True,
        ),
    ]


def _random_decode_boundary_plan(
    round_id: int,
    seed: int,
) -> tuple[str, _DecodeBoundaryGeometry, tuple[int, ...], str, bool]:
    rng = random.Random(seed)
    geometries = [
        _DecodeBoundaryGeometry(1, 8, 1, 64, 5, decode_query_len=1),
        _DecodeBoundaryGeometry(2, 8, 2, 128, 6, decode_query_len=2),
        _DecodeBoundaryGeometry(3, 16, 2, 64, 7, decode_query_len=4),
        _DecodeBoundaryGeometry(2, 16, 4, 128, 8, decode_query_len=1),
    ]
    geometry = geometries[round_id % len(geometries)]
    max_tokens = geometry.max_blocks * BLOCK_SIZE
    seq_lens = tuple(
        _decode_boundary_length(round_id + req_id * 3, max_tokens=max_tokens, rng=rng)
        for req_id in range(geometry.batch)
    )
    patterns = ("future_then_visible", "future_only", "empty", "random_mixed")
    return (
        f"random_decode_{round_id}",
        geometry,
        seq_lens,
        patterns[round_id % len(patterns)],
        bool(round_id % 3 == 0),
    )


def _run_decode_boundary_case(
    *,
    name: str,
    seed: int,
    geometry: _DecodeBoundaryGeometry,
    seq_lens_list: tuple[int, ...],
    pattern: str,
    noncontiguous_q: bool,
) -> None:
    q, kv_cache_fused, topk_idx, block_table, seq_lens, _ = _build_decode_boundary_inputs(
        seed=seed,
        geometry=geometry,
        seq_lens_list=seq_lens_list,
        pattern=pattern,
        noncontiguous_q=noncontiguous_q,
    )
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)
    sm_scale = geometry.head_dim**-0.5
    hint = _decode_boundary_case_hint(
        name=name,
        seed=seed,
        geometry=geometry,
        seq_lens_list=seq_lens_list,
        pattern=pattern,
        topk_idx=topk_idx,
    )

    actual = torch.empty_like(q)
    minimax_m3_sparse_attn_decode_triton(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        geometry.num_kv_heads,
        sm_scale,
        actual,
        geometry.decode_query_len,
    )
    _synchronize()

    expected = _reference_decode_sparse_boundary(
        q,
        kv_cache_fused,
        topk_idx,
        block_table,
        seq_lens,
        decode_query_len=geometry.decode_query_len,
        num_q_heads=geometry.num_q_heads,
        num_kv_heads=geometry.num_kv_heads,
        sm_scale=sm_scale,
    )
    _assert_sparse_finite_and_close(actual, expected, hint=hint)


@pytest.mark.parametrize(
    ("case_index", "name", "geometry", "seq_lens_list", "pattern", "noncontiguous_q"),
    [(index, *plan) for index, plan in enumerate(_decode_boundary_fixed_plans())],
    ids=[plan[0] for plan in _decode_boundary_fixed_plans()],
)
def test_decode_sparse_attention_boundary_fixed_cases(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
    case_index: int,
    name: str,
    geometry: _DecodeBoundaryGeometry,
    seq_lens_list: tuple[int, ...],
    pattern: str,
    noncontiguous_q: bool,
) -> None:
    """Decode sparse attention with adversarial but address-valid top-k metadata.

    Covers future-before-visible ordering, all-future selections, empty top-k rows,
    zero-length requests, multi-token page boundaries, and shuffled page tables.
    The kernel must stay finite and match the dense oracle on visible tokens.
    """
    seed = _DECODE_BOUNDARY_BASE_SEED + 20_000 + case_index * 271
    _run_decode_boundary_case(
        name=name,
        seed=seed,
        geometry=geometry,
        seq_lens_list=seq_lens_list,
        pattern=pattern,
        noncontiguous_q=noncontiguous_q,
    )


def test_decode_sparse_attention_boundary_random_cases(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
) -> None:
    """Seeded random decode boundary cases around block-size edges."""
    plans = [
        _random_decode_boundary_plan(
            round_id,
            _DECODE_BOUNDARY_BASE_SEED + 10_000 + round_id * 97,
        )
        for round_id in range(_DECODE_BOUNDARY_RANDOM_ROUNDS)
    ]
    for index, (name, geometry, seq_lens_list, pattern, noncontiguous_q) in enumerate(plans):
        seed = _DECODE_BOUNDARY_BASE_SEED + 30_000 + index * 271
        _run_decode_boundary_case(
            name=name,
            seed=seed,
            geometry=geometry,
            seq_lens_list=seq_lens_list,
            pattern=pattern,
            noncontiguous_q=noncontiguous_q,
        )


def test_decode_sparse_attention_boundary_repeatable(
    msa_m3_sparse_backend_triton_only: SparseAttnBackend,
) -> None:
    """Repeated eager launches for the historical future-then-visible failure shape.

    Selected block 1 precedes valid block 0 while seq_len is exactly one page.
    Output must stay finite, match the oracle, and be identical across launches.
    """
    geometry = _DecodeBoundaryGeometry(1, 8, 1, 128, 5, decode_query_len=1)
    seq_lens_list = (BLOCK_SIZE,)
    pattern = "future_then_visible"
    seed = _DECODE_BOUNDARY_BASE_SEED + 50_000
    q, kv_cache_fused, topk_idx, block_table, seq_lens, _ = _build_decode_boundary_inputs(
        seed=seed,
        geometry=geometry,
        seq_lens_list=seq_lens_list,
        pattern=pattern,
        noncontiguous_q=False,
    )
    kv_cache = _main_kv_cache_for_kernel(kv_cache_fused)
    sm_scale = geometry.head_dim**-0.5
    hint = _decode_boundary_case_hint(
        name="repeat_boundary_future_then_valid",
        seed=seed,
        geometry=geometry,
        seq_lens_list=seq_lens_list,
        pattern=pattern,
        topk_idx=topk_idx,
    )
    expected = _reference_decode_sparse_boundary(
        q,
        kv_cache_fused,
        topk_idx,
        block_table,
        seq_lens,
        decode_query_len=geometry.decode_query_len,
        num_q_heads=geometry.num_q_heads,
        num_kv_heads=geometry.num_kv_heads,
        sm_scale=sm_scale,
    )

    first: torch.Tensor | None = None
    for launch_id in range(_DECODE_BOUNDARY_REPEAT_LAUNCHES):
        actual = torch.empty_like(q)
        minimax_m3_sparse_attn_decode_triton(
            q,
            kv_cache,
            topk_idx,
            block_table,
            seq_lens,
            geometry.num_kv_heads,
            sm_scale,
            actual,
            geometry.decode_query_len,
        )
        _synchronize()
        _assert_sparse_finite_and_close(
            actual,
            expected,
            hint=f"{hint}; launch={launch_id}",
        )
        if first is None:
            first = actual.clone()
            continue
        delta = (actual.float() - first.float()).abs().max().item()
        if delta != 0.0:
            raise AssertionError(
                f"{hint}; launch={launch_id}; output changed across eager launches; max_delta={delta:.6g}"
            )


_SEQ_LENS = (317, 472)
_BLOCK_SIZE = 128
_TABLE_WIDTH = 1040
_NUM_Q_HEADS = 16
_NUM_KV_HEADS = 1
_HEAD_DIM = 128
_TOPK = 16
_PAGE_COUNT = 16
_DTYPE = torch.bfloat16
_REFERENCE_ATOL = 1.7e-2
_PHYSICAL_PAGES = ((7, 3, 11), (9, 2, 14, 5))
_DUMMY_PAGES = (4, 12)
_SELECTED_ORDERS = (
    ((0, 1, 2), (0, 1, 2, 3)),
    ((2, 1, 0), (3, 2, 1, 0)),
    ((1, 2, 0), (1, 0, 3, 2)),
)


def _block_value(request: int, logical_block: int) -> float:
    return float((1 if request == 0 else -1) * (logical_block + 1))


def _dense_reference(q: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """独立 CPU FP32 dense GQA；q=1 时只包含各请求的有效 causal 前缀。"""
    expected = []
    for request, seq_len in enumerate(_SEQ_LENS):
        pages = torch.tensor(_PHYSICAL_PAGES[request], dtype=torch.int64, device="cpu")
        logical_k = key[pages].reshape(-1, _NUM_KV_HEADS, _HEAD_DIM)[:seq_len].float()
        logical_v = value[pages].reshape(-1, _NUM_KV_HEADS, _HEAD_DIM)[:seq_len].float()
        dense_k = logical_k.repeat_interleave(_NUM_Q_HEADS // _NUM_KV_HEADS, dim=1)
        dense_v = logical_v.repeat_interleave(_NUM_Q_HEADS // _NUM_KV_HEADS, dim=1)
        scores = torch.einsum("hd,lhd->hl", q[request].float(), dense_k) * _HEAD_DIM**-0.5
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
        expected.append(torch.einsum("hl,lhd->hd", probabilities, dense_v))
    return torch.stack(expected)


@pytest.mark.parametrize("selected", _SELECTED_ORDERS, ids=["ascending", "descending", "fixed-shuffle"])
@torch.inference_mode()
def test_decode_sparse_attention_invalid_kv_tail(
    msa_m3_sparse_backend: SparseAttnBackend,
    selected: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    # 每个请求拥有独立页和合法 dummy 页；长表的未用列也不会越界。
    request_pages = [set(pages) | {dummy} for pages, dummy in zip(_PHYSICAL_PAGES, _DUMMY_PAGES)]
    assert request_pages[0].isdisjoint(request_pages[1])
    q_cpu = torch.ones((len(_SEQ_LENS), _NUM_Q_HEADS, _HEAD_DIM), dtype=_DTYPE, device="cpu")
    key_cpu = torch.zeros((_PAGE_COUNT, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_DIM), dtype=_DTYPE, device="cpu")
    value_cpu = torch.zeros_like(key_cpu)
    table_cpu = torch.empty((len(_SEQ_LENS), _TABLE_WIDTH), dtype=torch.int32, device="cpu")
    topk_cpu = torch.full((_NUM_KV_HEADS, len(_SEQ_LENS), _TOPK), -1, dtype=torch.int32, device="cpu")
    for request, (pages, dummy) in enumerate(zip(_PHYSICAL_PAGES, _DUMMY_PAGES)):
        table_cpu[request].fill_(dummy)
        table_cpu[request, : len(pages)] = torch.tensor(pages, dtype=torch.int32, device="cpu")
        assert sorted(selected[request]) == list(range(len(pages)))
        topk_cpu[:, request, : len(pages)] = torch.tensor(selected[request], dtype=torch.int32, device="cpu")
        assert int((topk_cpu[:, request] >= 0).sum()) == len(pages)
        for logical_block, page in enumerate(pages):
            value_cpu[page].fill_(_block_value(request, logical_block))
        value_cpu[dummy].fill_(_block_value(request, 0))

    expected = _dense_reference(q_cpu, key_cpu, value_cpu)
    # 参考值也独立核对按有效 token 数加权的均值，防止漏合法块被常量 V 掩盖。
    for request, seq_len in enumerate(_SEQ_LENS):
        expected_mean = (
            sum(
                _block_value(request, logical_block) * min(_BLOCK_SIZE, seq_len - logical_block * _BLOCK_SIZE)
                for logical_block in range(len(_PHYSICAL_PAGES[request]))
            )
            / seq_len
        )
        torch.testing.assert_close(
            expected[request], torch.full_like(expected[request], expected_mean), rtol=0, atol=1e-5
        )

    q = q_cpu.to(DEVICE)
    key, value = key_cpu.to(DEVICE), value_cpu.to(DEVICE)
    # 与既有 helper 的接口一致；真实 wrapper 使用独立连续的 K/V。
    cache = torch.stack((key_cpu, value_cpu), dim=1).to(DEVICE)
    topk, table = topk_cpu.to(DEVICE), table_cpu.to(DEVICE)
    seq_lens = torch.tensor(_SEQ_LENS, dtype=torch.int32, device=DEVICE)
    output = torch.empty_like(q)

    def invoke(candidate: torch.Tensor) -> torch.Tensor:
        candidate_device = candidate.to(DEVICE)
        value.copy_(candidate_device)
        cache[:, 1].copy_(candidate_device)
        output.fill_(float("nan"))
        # 保留已有 fixture 的后端可用性检测，缺少实际算子时明确 skip。
        # 同一公共 helper 会调用当前分支实际实现，不替换为其他后端冒充通过。
        _run_decode_sparse_attention(
            msa_m3_sparse_backend,
            q=q,
            kv_cache=(key, value),
            kv_cache_fused=cache,
            topk_idx=topk,
            block_table=table,
            seq_lens=seq_lens,
            num_kv_heads=_NUM_KV_HEADS,
            sm_scale=_HEAD_DIM**-0.5,
            output=output,
            decode_query_len=1,
            active_batch=len(_SEQ_LENS),
        )
        _synchronize()
        return output.cpu().float().clone()

    baseline = invoke(value_cpu)
    repeated = invoke(value_cpu)
    runs = [("baseline", baseline), ("same-input-repeat", repeated)]
    for request, seq_len in enumerate(_SEQ_LENS):
        last_page = _PHYSICAL_PAGES[request][-1]
        valid_last_page_tokens = seq_len % _BLOCK_SIZE
        assert valid_last_page_tokens != 0
        donor = 1 - request
        donor_value = _block_value(donor, len(_PHYSICAL_PAGES[donor]) - 1)
        for sentinel in (0.0, 64.0, donor_value):
            modified = value_cpu.clone()
            modified[last_page, valid_last_page_tokens:].fill_(sentinel)
            # 在 CPU 上核实两请求的所有合法 V 都保持不变。
            for owner, owner_len in enumerate(_SEQ_LENS):
                pages = torch.tensor(_PHYSICAL_PAGES[owner], dtype=torch.int64, device="cpu")
                before = value_cpu[pages].reshape(-1, _NUM_KV_HEADS, _HEAD_DIM)[:owner_len]
                after = modified[pages].reshape(-1, _NUM_KV_HEADS, _HEAD_DIM)[:owner_len]
                assert torch.equal(after, before)
            runs.append((f"request-{request}-tail-{sentinel}", invoke(modified)))
    runs.append(("baseline-recovery", invoke(value_cpu)))

    # 先完成所有真实调用，再断言，原始故障版本也能完整观察尾块变更。
    for label, actual in runs:
        torch.testing.assert_close(actual, expected, rtol=0, atol=_REFERENCE_ATOL, msg=label)
        # 同一 selected 排列下只修改无效 V，不应改变任一请求的任何输出位。
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0, msg=f"Tail invariance: {label}")
