# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for single-query TND FIA speculative-verification layout, replay, and isolation."""

import copy
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, ManagerConfig
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

from vllm_ascend.attention import attention_v1
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
    FIAParamProvider,
)
from vllm_ascend.attention.fia_single_query import (
    _MAX_INDEX_CACHE_ENTRIES,
    MAX_TND_FIA_BATCH,
    is_all_single_query,
    prepare_fia_layout,
    prepare_graph_fia_layout,
    single_query_layout,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import (
    CrossAttentionSpec,
    FullAttentionSpec,
    RSWASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    bridge_attention_layout,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


def _make_vllm_config(
    *,
    num_speculative_tokens: int = 2,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    runner_type: str = "generate",
    enable_c8_quant: bool = False,
    cache_dtype: str = "auto",
    kv_cache_layout: str = "LBNHC",
    pcp_size: int = 1,
    dcp_size: int = 1,
    parallel_drafting: bool = False,
) -> SimpleNamespace:
    spec_cfg = (
        SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            parallel_drafting=parallel_drafting,
            speculator_config=SimpleNamespace(parallel_drafting=parallel_drafting),
            use_dspark=lambda: False,
        )
        if num_speculative_tokens > 0
        else None
    )
    quant_cfg = SimpleNamespace(enable_c8_quant=enable_c8_quant) if enable_c8_quant else None
    return SimpleNamespace(
        speculative_config=spec_cfg,
        quant_config=quant_cfg,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(block_size=16, cache_dtype=cache_dtype, kv_cache_layout=kv_cache_layout),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            pcp_shard_decode_requests=False,
        ),
        model_config=SimpleNamespace(
            max_model_len=4096,
            runner_type=runner_type,
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(sliding_window=None),
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        scheduler_config=SimpleNamespace(max_num_seqs=16, enable_chunked_prefill=True),
    )


def _make_common_metadata(
    *,
    query_ends: list[int],
    seq_lens: list[int],
    block_table: torch.Tensor,
    num_reqs: int,
    num_actual_tokens: int,
    num_input_tokens: int,
    max_query_len: int,
    is_prefilling: list[bool] | None,
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill,
    causal: bool = True,
    pcp_partitioned: bool = False,
) -> AscendCommonAttentionMetadata:
    q_loc = torch.tensor([0, *query_ends], dtype=torch.int32)
    seq_t = torch.tensor(seq_lens, dtype=torch.int32)
    prefill_t = torch.tensor(is_prefilling, dtype=torch.bool) if is_prefilling is not None else None
    return AscendCommonAttentionMetadata(
        query_start_loc=q_loc,
        query_start_loc_cpu=q_loc,
        seq_lens=seq_t,
        seq_lens_cpu=seq_t,
        _seq_lens_cpu=seq_t,
        num_computed_tokens_cpu=None,
        num_reqs=num_reqs,
        num_actual_tokens=num_actual_tokens,
        num_input_tokens=num_input_tokens,
        max_query_len=max_query_len,
        block_table_tensor=block_table,
        slot_mapping=torch.arange(max(num_actual_tokens, 1), dtype=torch.int32),
        positions=torch.arange(max(num_input_tokens, 1), dtype=torch.int64),
        max_seq_len=4096,
        attn_state=attn_state,
        is_prefilling=prefill_t,
        causal=causal,
        pcp_partitioned=pcp_partitioned,
    )


def _make_backend_impl(
    vllm_config: SimpleNamespace,
    *,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    enable_c8_quant: bool = False,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    is_draft_layer: bool = False,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
) -> AscendAttentionBackendImpl:
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.vllm_config = vllm_config
    num_kv_heads = key_cache.shape[1] if impl.use_bnsd_kv_cache else key_cache.shape[2]
    impl.num_heads = num_kv_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = key_cache.shape[3]
    impl.scale = impl.head_size**-0.5
    impl.sliding_window = sliding_window
    impl._non_causal_swa_attn_mask = None
    impl.alibi_slopes = None
    impl.sinks = sinks
    impl.attn_type = AttentionType.DECODER
    impl.kv_sharing_target_layer_name = None
    impl.is_kv_producer = False
    impl.is_pcp_decode_sharded = False
    impl.key_cache = key_cache
    impl.value_cache = value_cache
    impl.enable_c8_quant = enable_c8_quant
    impl.kv_cache_dtype = kv_cache_dtype
    impl._use_max_workspace_for_fia_graph = False
    impl._layer_name = "model.layers.3.self_attn.attn"
    impl._is_draft_layer = is_draft_layer
    impl._fia_index_cache = {}
    return impl


def _reference_paged_causal_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_ends: list[int],
    kv_lengths: list[int],
) -> torch.Tensor:
    """Exact FP64 multi-head paged causal attention reference [T, H, D]."""
    num_tokens, num_heads, head_dim = query.shape
    num_blocks, block_size = k_cache.shape[0], k_cache.shape[1]
    k_pages = k_cache.view(num_blocks, block_size, num_heads, head_dim)
    v_pages = v_cache.view(num_blocks, block_size, num_heads, head_dim)
    out = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.float64)
    start = 0
    for row, (end, kv_len) in enumerate(zip(query_ends, kv_lengths, strict=True)):
        width = end - start
        pages = block_table[row]
        flat_k = k_pages[pages].reshape(-1, num_heads, head_dim)[:kv_len].to(torch.float64)
        flat_v = v_pages[pages].reshape(-1, num_heads, head_dim)[:kv_len].to(torch.float64)
        for offset in range(width):
            visible = kv_len - width + 1 + offset
            q_tok = query[start + offset].to(torch.float64)
            for h in range(num_heads):
                scores = (q_tok[h] @ flat_k[:visible, h].T) * (head_dim**-0.5)
                probs = torch.softmax(scores, dim=-1)
                out[start + offset, h] = probs @ flat_v[:visible, h]
        start = end
    return out


def test_hardware_profile_enables_single_query_spec_verify_on_a5_only():
    assert get_hardware_profile(AscendDeviceType.A5).supports(HardwareCapability.SINGLE_QUERY_SPEC_VERIFY_FIA)
    assert not get_hardware_profile(AscendDeviceType.A3).supports(HardwareCapability.SINGLE_QUERY_SPEC_VERIFY_FIA)
    assert not get_hardware_profile(AscendDeviceType.A2).supports(HardwareCapability.SINGLE_QUERY_SPEC_VERIFY_FIA)
    assert not get_hardware_profile(AscendDeviceType._310P).supports(HardwareCapability.SINGLE_QUERY_SPEC_VERIFY_FIA)


def test_is_all_single_query_rejects_zero_width_or_multi_token_rows():
    assert is_all_single_query([1, 2, 3], 3)
    assert not is_all_single_query([0, 2], 2)
    assert not is_all_single_query([2, 3], 3)
    assert not is_all_single_query([], 0)


@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_single_query_layout_matches_causal_fp64_reference_across_widths(width: int):
    torch.manual_seed(0)
    num_heads, head_dim, block_size = 2, 32, 16
    block_table = torch.tensor([[2, 5, 1, 7], [0, 3, 6, 4]], dtype=torch.int32)
    # Row 0 has cached context (kv_len=37); row 1 is a brand-new short extend (kv_len == width).
    query_ends = [width, 2 * width]
    kv_lengths = [37, width]
    query = torch.randn(2 * width, num_heads, head_dim, dtype=torch.bfloat16)
    k_cache = torch.randn(8, block_size, num_heads, head_dim, dtype=torch.bfloat16)
    v_cache = torch.randn(8, block_size, num_heads, head_dim, dtype=torch.bfloat16)

    new_ends, new_kv_lens, rows = single_query_layout(query_ends, kv_lengths, max_expand_width=width)
    assert new_ends == list(range(1, 2 * width + 1))
    assert new_kv_lens == list(range(37 - width + 1, 38)) + list(range(1, width + 1))
    assert rows == [0] * width + [1] * width

    expanded_table = block_table[torch.tensor(rows, dtype=torch.long)]
    ref_multi = _reference_paged_causal_attention(query, k_cache, v_cache, block_table, query_ends, kv_lengths)
    ref_single = _reference_paged_causal_attention(query, k_cache, v_cache, expanded_table, new_ends, new_kv_lens)
    assert torch.equal(ref_multi, ref_single)


@pytest.mark.parametrize(
    "cudagraph_mode",
    [CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE],
)
def test_full_decode_graph_capture_and_short_extend_or_varlen_replays(cudagraph_mode: CUDAGraphMode):
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=cudagraph_mode)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    k_cache = torch.randn(16, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(16, 16, 2, 32, dtype=torch.bfloat16)
    impl = _make_backend_impl(cfg, key_cache=k_cache, value_cache=v_cache)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.3.self_attn.attn"], cfg, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)
        assert builder.enable_single_query_spec_verify is True

        # Capture pure decode dummy graph of 6 tokens (2 requests x 3 tokens).
        cap_table = torch.tensor([[4, 5, 0, 0], [6, 7, 0, 0]], dtype=torch.int32)
        cap_common = _make_common_metadata(
            query_ends=[3, 6],
            seq_lens=[3, 3],
            block_table=cap_table,
            num_reqs=2,
            num_actual_tokens=6,
            num_input_tokens=6,
            max_query_len=3,
            is_prefilling=[False, False],
            attn_state=AscendAttentionState.DecodeOnly,
        )
        cap_meta = builder.build_for_graph_capture(cap_common, AscendAttentionState.DecodeOnly)

        captured_tasks: list[tuple[dict, FIAParamProvider]] = []
        with (
            patch("vllm_ascend.attention.attention_v1.get_capture_resource", return_value=torch.empty(1)),
            patch(
                "vllm_ascend.attention.attention_v1.register_task",
                side_effect=lambda fn, kwargs, provider: captured_tasks.append((kwargs, provider)),
            ),
        ):
            impl.full_graph_fia(
                query=torch.randn(6, 2, 32, dtype=torch.bfloat16),
                key=k_cache,
                value=v_cache,
                attn_metadata=cap_meta,
                output=torch.empty(6, 2, 32, dtype=torch.bfloat16),
            )
        assert len(captured_tasks) == 1
        cap_kwargs, provider = captured_tasks[0]
        assert provider.single_query_fia is True
        assert cap_kwargs["atten_mask"] is None
        assert cap_kwargs["sparse_mode"] == 0
        assert cap_kwargs["actual_seq_lengths"] == [1, 2, 3, 4, 5, 6]

        replay_cases = [
            # 1) Short extend with qlen=1 and is_prefilling=True (unpadded tail to 6 graph tokens).
            (
                _make_common_metadata(
                    query_ends=[1],
                    seq_lens=[49],
                    block_table=torch.tensor([[9, 8, 7, 6]], dtype=torch.int32),
                    num_reqs=1,
                    num_actual_tokens=1,
                    num_input_tokens=6,
                    max_query_len=1,
                    is_prefilling=[True],
                    attn_state=AscendAttentionState.DecodeOnly,
                ),
                [49, 1, 1, 1, 1, 1],
                [[9, 8, 7, 6]] * 6,
            ),
            # 2) Short extend with qlen=K+1=3, zero-width padded request [3, 3], is_prefilling=True.
            (
                _make_common_metadata(
                    query_ends=[3, 3],
                    seq_lens=[120, 0],
                    block_table=torch.tensor([[3, 2, 1, 0], [0, 0, 0, 0]], dtype=torch.int32),
                    num_reqs=2,
                    num_actual_tokens=3,
                    num_input_tokens=6,
                    max_query_len=3,
                    is_prefilling=[True, False],
                    attn_state=AscendAttentionState.ChunkedPrefill,
                ),
                [118, 119, 120, 1, 1, 1],
                [[3, 2, 1, 0]] * 6,
            ),
            # 3) Mixed varlen decode-graph replay: [spec_verify qlen=3 (False), short_extend qlen=1 (True), pad->6].
            (
                _make_common_metadata(
                    query_ends=[3, 4, 6],
                    seq_lens=[200, 65, 1],
                    block_table=torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0]], dtype=torch.int32),
                    num_reqs=3,
                    num_actual_tokens=4,
                    num_input_tokens=6,
                    max_query_len=3,
                    is_prefilling=[False, True, False],
                    attn_state=AscendAttentionState.ChunkedPrefill,
                ),
                [198, 199, 200, 65, 1, 1],
                [[1, 2, 3, 4]] * 3 + [[5, 6, 7, 8]] + [[0, 0, 0, 0]] * 2,
            ),
            # 4) Pure qlen=1 decode replay across 2 requests padded to 6 tokens.
            (
                _make_common_metadata(
                    query_ends=[1, 2, 6],
                    seq_lens=[30, 40, 1],
                    block_table=torch.tensor([[11, 12, 0, 0], [13, 14, 0, 0], [0, 0, 0, 0]], dtype=torch.int32),
                    num_reqs=3,
                    num_actual_tokens=2,
                    num_input_tokens=6,
                    max_query_len=1,
                    is_prefilling=[False, False, False],
                    attn_state=AscendAttentionState.DecodeOnly,
                ),
                [30, 40, 1, 1, 1, 1],
                [[11, 12, 0, 0], [13, 14, 0, 0]] + [[0, 0, 0, 0]] * 4,
            ),
        ]

        for replay_common, expected_kv_lens, expected_rows in replay_cases:
            replay_meta = builder.build(0, replay_common)
            resolved = provider.resolve({"model.layers.3.self_attn.attn": replay_meta})
            assert resolved["actual_seq_lengths"] == [1, 2, 3, 4, 5, 6]
            assert resolved["actual_seq_lengths_kv"] == expected_kv_lens
            assert resolved["block_table"].tolist() == expected_rows
            assert resolved["atten_mask"] is None
            assert resolved["sparse_mode"] == 0

    with pytest.raises(AssertionError, match="FIA replay phase differs from capture"):
        provider.resolve({"model.layers.3.self_attn.attn": SimpleNamespace(fia_single_query_graph=None)})


@pytest.mark.parametrize(
    "attn_state",
    [AscendAttentionState.ChunkedPrefill, AscendAttentionState.PrefillCacheHit],
)
def test_mixed_spec_verify_short_extend_and_long_prefill_keeps_decode_slice_sparse_mode_0(
    attn_state: AscendAttentionState,
):
    torch.manual_seed(7)
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.NONE)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    k_cache = torch.randn(16, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(16, 16, 2, 32, dtype=torch.bfloat16)
    impl = _make_backend_impl(cfg, key_cache=k_cache, value_cache=v_cache)
    block_table = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.int32)
    query = torch.randn(15, 2, 32, dtype=torch.bfloat16)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.3.self_attn.attn"], cfg, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)

        # Req 0: spec_verify width=3 (False); Req 1: short_extend width=2 (True); Req 2: prefill width=10 (True).
        common = _make_common_metadata(
            query_ends=[3, 5, 15],
            seq_lens=[39, 18, 25],
            block_table=block_table,
            num_reqs=3,
            num_actual_tokens=15,
            num_input_tokens=15,
            max_query_len=10,
            is_prefilling=[False, True, True],
            attn_state=attn_state,
        )
        meta = builder.build(0, common)
        assert meta.num_decodes == 2
        assert meta.num_decode_tokens == 5
        assert meta.num_prefills == 1

        fia_calls: list[dict] = []

        def fake_fia(**kwargs):
            fia_calls.append(kwargs)
            ref = _reference_paged_causal_attention(
                kwargs["query"],
                k_cache,
                v_cache,
                kwargs["block_table"],
                list(kwargs["actual_seq_lengths"]),
                list(kwargs["actual_seq_lengths_kv"]),
            )
            return ref.to(kwargs["query"].dtype), None

        out = torch.empty_like(query)
        with patch("vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score", fake_fia):
            impl.forward_fused_infer_attention(query, k_cache, v_cache, meta, out, kv_cache=(k_cache, v_cache))

        assert len(fia_calls) == 2
        # Decode slice unfolds BOTH spec_verify and short_extend into single-query sparse_mode=0!
        assert fia_calls[0]["actual_seq_lengths"] == [1, 2, 3, 4, 5]
        assert fia_calls[0]["actual_seq_lengths_kv"] == [37, 38, 39, 17, 18]
        assert fia_calls[0]["atten_mask"] is None
        assert fia_calls[0]["sparse_mode"] == 0
        # Trailing long prefill stays unexpanded on sparse_mode=3!
        assert fia_calls[1]["actual_seq_lengths"] == [10]
        assert fia_calls[1]["actual_seq_lengths_kv"] == [25]
        assert fia_calls[1]["atten_mask"] is not None
        assert fia_calls[1]["sparse_mode"] == 3

        expected = _reference_paged_causal_attention(query, k_cache, v_cache, block_table, [3, 5, 15], [39, 18, 25]).to(
            torch.bfloat16
        )
        assert torch.equal(out, expected)

        # Also verify non-split eager batch [spec_verify width=3 (False), short_extend width=2 (True)] (num_prefills=0)
        # runs in a single FIA call with sparse_mode=0!
        decode_only_common = _make_common_metadata(
            query_ends=[3, 5],
            seq_lens=[39, 18],
            block_table=block_table[:2],
            num_reqs=2,
            num_actual_tokens=5,
            num_input_tokens=5,
            max_query_len=3,
            is_prefilling=[False, True],
            attn_state=attn_state,
        )
        decode_only_meta = builder.build(0, decode_only_common)
        assert decode_only_meta.num_decodes == 2
        assert decode_only_meta.num_prefills == 0
        fia_calls.clear()
        out_short = torch.empty_like(query[:5])
        with patch("vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score", fake_fia):
            impl.forward_fused_infer_attention(
                query[:5], k_cache, v_cache, decode_only_meta, out_short, kv_cache=(k_cache, v_cache)
            )
        assert len(fia_calls) == 1
        assert fia_calls[0]["actual_seq_lengths"] == [1, 2, 3, 4, 5]
        assert fia_calls[0]["actual_seq_lengths_kv"] == [37, 38, 39, 17, 18]
        assert fia_calls[0]["atten_mask"] is None
        assert fia_calls[0]["sparse_mode"] == 0
        assert torch.equal(out_short, expected[:5])


def test_target_vs_draft_and_c8_isolation_and_cache_invalidation():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    target_cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    target_spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    eagle_draft_spec = copy.copy(target_spec)
    object.__setattr__(eagle_draft_spec, "is_draft", True)
    swa_spec = SlidingWindowSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16, sliding_window=128)
    k_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        target_builder = AscendAttentionMetadataBuilder(
            target_spec, ["model.layers.3.self_attn.attn"], target_cfg, torch.device("cpu")
        )
        target_builder.attn_mask_builder = MagicMock()
        target_builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)
        assert target_builder.enable_single_query_spec_verify is True

        # 1) Draft builders (is_draft=True, runner_type='draft', mtp.* layers), C8, SWA, PCP, DCP, parallel_drafting:
        eagle_builder = AscendAttentionMetadataBuilder(
            eagle_draft_spec, ["draft.layers.0.self_attn.attn"], target_cfg, torch.device("cpu")
        )
        standalone_draft_builder = AscendAttentionMetadataBuilder(
            target_spec,
            ["model.layers.0.self_attn.attn"],
            _make_vllm_config(runner_type="draft"),
            torch.device("cpu"),
        )
        mtp_builder = AscendAttentionMetadataBuilder(
            target_spec, ["mtp.layers.0.self_attn.attn"], target_cfg, torch.device("cpu")
        )
        c8_builder = AscendAttentionMetadataBuilder(
            target_spec,
            ["model.layers.3.self_attn.attn"],
            _make_vllm_config(enable_c8_quant=True),
            torch.device("cpu"),
        )
        swa_builder = AscendAttentionMetadataBuilder(
            swa_spec, ["model.layers.0.self_attn.attn"], target_cfg, torch.device("cpu")
        )
        pard_builder = AscendAttentionMetadataBuilder(
            target_spec,
            ["model.layers.3.self_attn.attn"],
            _make_vllm_config(parallel_drafting=True),
            torch.device("cpu"),
        )
        for disabled_builder in (
            eagle_builder,
            standalone_draft_builder,
            mtp_builder,
            c8_builder,
            swa_builder,
            pard_builder,
        ):
            assert disabled_builder.enable_single_query_spec_verify is False

        # 1b) Mixed target + MTP / draft attention groups must keep target
        #     single-query FIA enabled regardless of layer order, while pure
        #     multi-layer draft groups stay disabled (order-independent even
        #     when static_forward_context is incomplete).
        mixed_ctx_cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        mixed_ctx_cfg.compilation_config.static_forward_context = {
            "draft.layers.0.self_attn.attn": SimpleNamespace(is_draft_layer=True),
            "model.layers.3.self_attn.attn": SimpleNamespace(is_draft_layer=False),
            "mtp.layers.0.self_attn.attn": SimpleNamespace(is_draft_layer=True),
        }
        mixed_target_first = AscendAttentionMetadataBuilder(
            target_spec,
            ["model.layers.3.self_attn.attn", "mtp.layers.0.self_attn.attn"],
            mixed_ctx_cfg,
            torch.device("cpu"),
        )
        mixed_mtp_first = AscendAttentionMetadataBuilder(
            eagle_draft_spec,
            ["mtp.layers.0.self_attn.attn", "model.layers.3.self_attn.attn"],
            mixed_ctx_cfg,
            torch.device("cpu"),
        )
        mixed_eagle_first = AscendAttentionMetadataBuilder(
            eagle_draft_spec,
            ["draft.layers.0.self_attn.attn", "model.layers.3.self_attn.attn"],
            mixed_ctx_cfg,
            torch.device("cpu"),
        )
        pure_multi_draft = AscendAttentionMetadataBuilder(
            eagle_draft_spec,
            ["mtp.layers.0.self_attn.attn", "draft.layers.0.self_attn.attn"],
            mixed_ctx_cfg,
            torch.device("cpu"),
        )
        # Missing/incomplete static_forward_context with spec_is_draft=True
        # conservatively disables pure draft groups regardless of layer order.
        partial_ctx_cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        partial_ctx_cfg.compilation_config.static_forward_context = {
            "mtp.layers.0.self_attn.attn": SimpleNamespace(is_draft_layer=True),
        }
        for incomplete_cfg in (target_cfg, partial_ctx_cfg):
            for ordered_layers in (
                ["mtp.layers.0.self_attn.attn", "draft.layers.0.self_attn.attn"],
                ["draft.layers.0.self_attn.attn", "mtp.layers.0.self_attn.attn"],
            ):
                builder = AscendAttentionMetadataBuilder(
                    eagle_draft_spec, ordered_layers, incomplete_cfg, torch.device("cpu")
                )
                assert builder.enable_single_query_spec_verify is False
        assert mixed_target_first.enable_single_query_spec_verify is True
        assert mixed_mtp_first.enable_single_query_spec_verify is True
        assert mixed_eagle_first.enable_single_query_spec_verify is True
        assert pure_multi_draft.enable_single_query_spec_verify is False

        # Shared metadata from a mixed MTP-first builder still unfolds target
        # layers while keeping MTP layers unexpanded via per-layer guards.
        mixed_mtp_first.attn_mask_builder = MagicMock()
        mixed_mtp_first.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)
        mixed_meta = mixed_mtp_first.build(
            0,
            _make_common_metadata(
                query_ends=[3, 6],
                seq_lens=[40, 50],
                block_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                num_reqs=2,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
        )
        assert mixed_meta.fia_max_expand_width == 3
        assert mixed_meta.fia_single_query_graph is not None
        mtp_named_impl = _make_backend_impl(target_cfg, key_cache=k_cache, value_cache=v_cache, is_draft_layer=False)
        mtp_named_impl._layer_name = "mtp.layers.0.self_attn.attn"
        target_named_impl = _make_backend_impl(target_cfg, key_cache=k_cache, value_cache=v_cache, is_draft_layer=False)
        target_named_impl._layer_name = "model.layers.3.self_attn.attn"
        mixed_seen: list[tuple[list[int], int]] = []
        with patch(
            "vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score",
            lambda **kwargs: (
                mixed_seen.append((list(kwargs["actual_seq_lengths"]), kwargs["sparse_mode"]))
                or (torch.zeros_like(kwargs["query"]), None)
            ),
        ):
            q_mix = torch.randn(6, 2, 32, dtype=torch.bfloat16)
            mtp_named_impl.forward_fused_infer_attention(
                q_mix, k_cache, v_cache, mixed_meta, torch.empty_like(q_mix), kv_cache=(k_cache, v_cache)
            )
            target_named_impl.forward_fused_infer_attention(
                q_mix, k_cache, v_cache, mixed_meta, torch.empty_like(q_mix), kv_cache=(k_cache, v_cache)
            )
        assert mixed_seen == [
            ([3, 6], 3),  # mtp.* layer stays unexpanded
            ([1, 2, 3, 4, 5, 6], 0),  # target layer unfolds
        ]

        # 2) Even if standalone EAGLE prefill or MTP draft or C8 receives a target AscendMetadata object directly
        #    in V2 eager (where _EXTRA_CTX.is_draft_model is False), runtime guards keep it unexpanded!
        block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        target_meta = target_builder.build(
            0,
            _make_common_metadata(
                query_ends=[3, 6],
                seq_lens=[40, 50],
                block_table=block_table,
                num_reqs=2,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
        )
        assert target_meta.fia_max_expand_width == 3
        assert target_meta.fia_single_query_graph is not None

        query = torch.randn(6, 2, 32, dtype=torch.bfloat16)
        target_impl = _make_backend_impl(target_cfg, key_cache=k_cache, value_cache=v_cache, is_draft_layer=False)
        draft_impl = _make_backend_impl(target_cfg, key_cache=k_cache, value_cache=v_cache, is_draft_layer=True)
        c8_impl = _make_backend_impl(
            target_cfg, key_cache=k_cache, value_cache=v_cache, enable_c8_quant=True, kv_cache_dtype=torch.int8
        )

        seen: list[tuple[list[int], int]] = []

        def record_fia(**kwargs):
            seen.append((list(kwargs["actual_seq_lengths"]), kwargs["sparse_mode"]))
            return torch.zeros_like(kwargs["query"]), None

        with patch("vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score", record_fia):
            draft_impl.forward_fused_infer_attention(
                query, k_cache, v_cache, target_meta, torch.empty_like(query), kv_cache=(k_cache, v_cache)
            )
            c8_impl.forward_fused_infer_attention(
                query, k_cache, v_cache, target_meta, torch.empty_like(query), kv_cache=(k_cache, v_cache)
            )
            target_impl.forward_fused_infer_attention(
                query, k_cache, v_cache, target_meta, torch.empty_like(query), kv_cache=(k_cache, v_cache)
            )

        assert seen == [
            ([3, 6], 3),  # draft_impl: unexpanded!
            ([3, 6], 3),  # c8_impl: unexpanded!
            ([1, 2, 3, 4, 5, 6], 0),  # target_impl: unfolded!
        ]

        # 3) Long prefill in FULL_DECODE_ONLY mode must NOT build fia_single_query_graph or unfold.
        long_prefill_meta = target_builder.build(
            0,
            _make_common_metadata(
                query_ends=[12],
                seq_lens=[12],
                block_table=torch.tensor([[1, 2]], dtype=torch.int32),
                num_reqs=1,
                num_actual_tokens=12,
                num_input_tokens=12,
                max_query_len=12,
                is_prefilling=[True],
                attn_state=AscendAttentionState.PrefillCacheHit,
            ),
        )
        assert long_prefill_meta.fia_single_query_graph is None
        q_ends, kv_lens, _ = prepare_fia_layout(
            long_prefill_meta, [12], [12], torch.tensor([[1, 2]], dtype=torch.int32)
        )
        assert (q_ends, kv_lens) == ([12], [12])

        # 4) In-place seq_lens_list mutation (e.g. draft step updates) never hits stale cached kv_lengths.
        _, kv_step1, table_step1 = prepare_fia_layout(target_meta, [3, 6], [40, 50], block_table)
        _, kv_step1_cached, table_step1_cached = prepare_fia_layout(target_meta, [3, 6], [40, 50], block_table)
        assert kv_step1 == [38, 39, 40, 48, 49, 50]
        assert table_step1_cached is table_step1
        _, kv_step2, _ = prepare_fia_layout(target_meta, [3, 6], [41, 51], block_table)
        assert kv_step2 == [39, 40, 41, 49, 50, 51]


def test_speculator_update_decode_attn_metadata_clears_single_query_fields():
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "GQA"
    speculator.use_dcp = False
    speculator._get_seq_lens_cpu = lambda n: torch.tensor([20, 30][:n], dtype=torch.int32)
    speculator._calc_next_seq_lens_cpu = lambda seq_lens_cpu, num_reqs, num_reqs_padded, step: seq_lens_cpu + step

    flat_meta = SimpleNamespace(
        seq_lens_cpu=torch.tensor([20, 30], dtype=torch.int32),
        seq_lens_list=[20, 30],
        actual_seq_lengths_q=[3, 6],
        fia_max_expand_width=3,
        fia_single_query=(("cached",), [1, 2, 3, 4, 5, 6], [18, 19, 20, 28, 29, 30], torch.zeros((6, 2))),
        fia_single_query_graph=([1, 2, 3, 4, 5, 6], [18, 19, 20, 28, 29, 30], torch.zeros((6, 2))),
    )
    nested_decode = SimpleNamespace(
        seq_lens_list=[20, 30],
        actual_seq_lengths_q=[3, 6],
        fia_max_expand_width=3,
        fia_single_query=(("nested",), [1, 2], [20, 30], torch.zeros((2, 2))),
        fia_single_query_graph=([1, 2], [20, 30], torch.zeros((2, 2))),
    )
    nested_parent = SimpleNamespace(
        seq_lens_cpu=torch.tensor([20, 30], dtype=torch.int32),
        decode=nested_decode,
        fia_max_expand_width=3,
        fia_single_query=(("parent",), [1, 2], [20, 30], torch.zeros((2, 2))),
        fia_single_query_graph=([1, 2], [20, 30], torch.zeros((2, 2))),
    )
    speculator._update_decode_attn_metadata(
        {"draft.layers.0.self_attn.attn": flat_meta, "draft.layers.1.self_attn.attn": nested_parent},
        step=1,
        num_reqs=2,
    )
    assert flat_meta.seq_lens_list == [21, 31]
    assert flat_meta.actual_seq_lengths_q == [1, 2]
    for cleared in (flat_meta, nested_parent, nested_decode):
        assert cleared.fia_max_expand_width == 0
        assert cleared.fia_single_query is None
        assert cleared.fia_single_query_graph is None


def test_speculator_fused_metadata_update_paths_clear_stale_single_query_fields():
    def _stale_pair():
        nested_decode = SimpleNamespace(
            fia_max_expand_width=3,
            fia_num_real_reqs=2,
            fia_single_query=(("nested",), [1, 2], [20, 30], torch.zeros((2, 2))),
            fia_single_query_graph=([1, 2], [20, 30], torch.zeros((2, 2))),
        )
        nested_parent = SimpleNamespace(
            attn_state=None,
            decode=nested_decode,
            fia_max_expand_width=3,
            fia_num_real_reqs=2,
            fia_single_query=(("parent",), [1, 2], [20, 30], torch.zeros((2, 2))),
            fia_single_query_graph=([1, 2], [20, 30], torch.zeros((2, 2))),
        )
        return nested_parent, nested_decode

    def _assert_cleared(*targets):
        for cleared in targets:
            assert cleared.fia_max_expand_width == 0
            assert cleared.fia_num_real_reqs is None
            assert cleared.fia_single_query is None
            assert cleared.fia_single_query_graph is None

    # 1) _build_attn_metadata with supports_decode_metadata_update=True clears on step > 0
    #    (before caching FULL draft_graph_replay_metadata) and preserves step == 0.
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.supports_decode_metadata_update = True
    speculator._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=MagicMock(return_value=None))
    speculator.model_state = object()
    speculator.input_batch = SimpleNamespace(is_prefilling_np=np.array([False, False]))
    speculator.input_buffers = SimpleNamespace(positions=torch.tensor([0, 1]))
    speculator.use_dcp = False
    speculator.draft_vllm_config = SimpleNamespace(parallel_config=object())
    speculator.draft_graph_replay_metadata = None
    speculator._update_decode_attn_metadata = MagicMock()

    parent_step0, decode_step0 = _stale_pair()
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_wrapper",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
            return_value=nullcontext(),
        ),
        patch.object(
            TargetDependentARSpeculator,
            "_build_attn_metadata",
            return_value={"draft": parent_step0},
        ),
    ):
        speculator._build_attn_metadata(
            2,
            SimpleNamespace(num_tokens=2, cg_mode=CUDAGraphMode.FULL),
            np.array([0, 1, 2], dtype=np.int32),
            torch.tensor([10, 20], dtype=torch.int32),
            step=0,
        )
    assert speculator.draft_graph_replay_metadata is None
    assert parent_step0.fia_max_expand_width == 3
    assert parent_step0.fia_num_real_reqs == 2
    assert parent_step0.fia_single_query is not None
    assert decode_step0.fia_single_query_graph is not None

    parent_step1, decode_step1 = _stale_pair()
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_wrapper",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
            return_value=nullcontext(),
        ),
        patch.object(
            TargetDependentARSpeculator,
            "_build_attn_metadata",
            return_value={"draft": parent_step1},
        ),
    ):
        speculator._build_attn_metadata(
            2,
            SimpleNamespace(num_tokens=2, cg_mode=CUDAGraphMode.FULL),
            np.array([0, 1, 2], dtype=np.int32),
            torch.tensor([10, 20], dtype=torch.int32),
            step=1,
        )
    speculator._update_decode_attn_metadata.assert_not_called()
    assert speculator.draft_graph_replay_metadata == {"draft": parent_step1}
    _assert_cleared(parent_step1, decode_step1)

    # 2) _update_draft_decode_metadata (fused multi-step decode hook) clears stale parent & nested decode fields.
    parent_fused, decode_fused = _stale_pair()
    with patch.object(TargetDependentARSpeculator, "_update_draft_decode_metadata") as parent_update:
        speculator._update_draft_decode_metadata({"draft": parent_fused}, num_reqs=2)
    parent_update.assert_called_once_with({"draft": parent_fused}, 2)
    _assert_cleared(parent_fused, decode_fused)

    # 3) _decode clears stale FIA fields BEFORE delegating to super()._decode (for both fused and non-fused modes).
    speculator._lmhead_pad_size_context = lambda **kwargs: nullcontext()
    for supports_update in (True, False):
        speculator.supports_decode_metadata_update = supports_update
        parent_dec, decode_dec = _stale_pair()
        seen_cleared_before_parent = False

        def _check_cleared_at_parent_entry(*args, **kwargs):
            nonlocal seen_cleared_before_parent
            meta = args[2]["draft"]
            _assert_cleared(meta, meta.decode)
            seen_cleared_before_parent = True

        with patch.object(
            TargetDependentARSpeculator, "_decode", side_effect=_check_cleared_at_parent_entry
        ) as parent_decode:
            speculator._decode(
                num_reqs=2,
                num_tokens_padded=2,
                attn_metadata={"draft": parent_dec},
                slot_mappings=None,
                num_tokens_across_dp=None,
            )
        parent_decode.assert_called_once()
        assert seen_cleared_before_parent is True
        speculator._update_decode_attn_metadata.assert_not_called()
        _assert_cleared(parent_dec, decode_dec)


@pytest.mark.parametrize(
    ("device_type", "runner_type", "num_speculative_tokens"),
    [
        (AscendDeviceType.A2, "pooling", 0),
        (AscendDeviceType.A3, "pooling", 0),
        (AscendDeviceType.A5, "pooling", 0),
        (AscendDeviceType.A5, "pooling", 2),
        (AscendDeviceType.A3, "generate", 2),
        (AscendDeviceType.A5, "generate", 0),
    ],
)
def test_one_token_causal_pooling_with_spec_verify_disabled_keeps_mask_and_sparse_mode_3(
    device_type: AscendDeviceType,
    runner_type: str,
    num_speculative_tokens: int,
):
    profile = get_hardware_profile(device_type)
    cfg = _make_vllm_config(
        num_speculative_tokens=num_speculative_tokens,
        cudagraph_mode=CUDAGraphMode.NONE,
        runner_type=runner_type,
    )
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    k_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    impl = _make_backend_impl(cfg, key_cache=k_cache, value_cache=v_cache)
    mask = torch.ones((16, 16), dtype=torch.bool)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=profile),
        patch("vllm_ascend.attention.attention_v1.envs_vllm.VLLM_BATCH_INVARIANT", False),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = mask
        assert builder.enable_single_query_spec_verify is False

        # One-token cached causal batch (V2 pooling state builder selects PrefillCacheHit).
        common = _make_common_metadata(
            query_ends=[1],
            seq_lens=[17],
            block_table=torch.tensor([[2, 3]], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=1,
            num_input_tokens=1,
            max_query_len=1,
            is_prefilling=[True],
            attn_state=AscendAttentionState.PrefillCacheHit,
            causal=True,
        )
        meta = builder.build(0, common)
        assert meta.fia_max_expand_width == 0

        fia_calls: list[dict] = []

        def record_fia(**kwargs):
            fia_calls.append(kwargs)
            return torch.zeros_like(kwargs["query"]), None

        query = torch.randn(1, 2, 32, dtype=torch.bfloat16)
        with patch("vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score", record_fia):
            impl.forward_fused_infer_attention(
                query, k_cache, v_cache, meta, torch.empty_like(query), kv_cache=(k_cache, v_cache)
            )

        assert len(fia_calls) == 1
        assert fia_calls[0]["actual_seq_lengths"] == [1]
        assert fia_calls[0]["actual_seq_lengths_kv"] == [17]
        assert fia_calls[0]["atten_mask"] is mask
        assert fia_calls[0]["sparse_mode"] == 3


def test_device_index_cache_reuses_indices_tensor_across_steps():
    block_table = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    index_cache: dict = {}
    meta = SimpleNamespace(
        num_actual_tokens=6,
        fia_max_expand_width=3,
        fia_single_query=None,
    )

    # Step 1 populates index_cache; step 2 (with incremented kv_lengths) reuses the exact indices tensor.
    _, kv1, _ = prepare_fia_layout(meta, [3, 6], [40, 50], block_table, index_cache)
    assert kv1 == [38, 39, 40, 48, 49, 50]
    assert len(index_cache) == 1
    cached_indices, cached_stream = next(iter(index_cache.values()))
    assert cached_stream is None

    _, kv2, _ = prepare_fia_layout(meta, [3, 6], [41, 51], block_table, index_cache)
    assert kv2 == [39, 40, 41, 49, 50, 51]
    assert len(index_cache) == 1
    assert next(iter(index_cache.values()))[0] is cached_indices

    graph_out = prepare_graph_fia_layout([3, 6], [42, 52], block_table, 6, 6, index_cache)
    assert graph_out is not None
    graph_ends, graph_kv, _ = graph_out
    assert graph_ends == [1, 2, 3, 4, 5, 6]
    assert graph_kv == [40, 41, 42, 50, 51, 52]
    assert next(iter(index_cache.values()))[0] is cached_indices


def test_tnd_batch_4096_boundary_eager_and_graph():
    # 1024 requests x 4 tokens = 4096 unfolded TND entries (at limit -> unfolds).
    q_ends_4096 = [4 * (i + 1) for i in range(1024)]
    kv_lens_4096 = [32 + i for i in range(1024)]
    table_1025 = torch.arange(2050, dtype=torch.int32).view(1025, 2)

    meta_4096 = SimpleNamespace(
        num_actual_tokens=4096,
        fia_max_expand_width=4,
        fia_single_query=None,
    )
    ends_ok, kv_ok, tbl_ok = prepare_fia_layout(meta_4096, q_ends_4096, kv_lens_4096, table_1025[:1024])
    assert len(ends_ok) == MAX_TND_FIA_BATCH
    assert is_all_single_query(ends_ok, 4096)
    assert tbl_ok is not None and tbl_ok.shape == (4096, 2)

    # Adding 1 more single-token request -> 4097 unfolded entries (> 4096 -> falls back to unexpanded 1025 rows).
    q_ends_4097 = [*q_ends_4096, 4097]
    kv_lens_4097 = [*kv_lens_4096, 20]
    meta_4097 = SimpleNamespace(
        num_actual_tokens=4097,
        fia_max_expand_width=4,
        fia_single_query=None,
    )
    ends_fb, kv_fb, tbl_fb = prepare_fia_layout(meta_4097, q_ends_4097, kv_lens_4097, table_1025)
    assert ends_fb == q_ends_4097
    assert kv_fb == kv_lens_4097
    assert tbl_fb is table_1025
    assert not is_all_single_query(ends_fb, 4097)

    # Graph layout: 4096 succeeds, 4097 returns None so full_graph_fia stays on masked sparse_mode=3.
    graph_ok = prepare_graph_fia_layout(q_ends_4096, kv_lens_4096, table_1025[:1024], 4096, 4096)
    assert graph_ok is not None and len(graph_ok[0]) == 4096
    assert prepare_graph_fia_layout(q_ends_4097, kv_lens_4097, table_1025, 4097, 4097) is None


def test_pcp_dcp_batch_invariant_cross_page_and_full_graph_mode_guards():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    a3_profile = get_hardware_profile(AscendDeviceType.A3)
    a2_profile = get_hardware_profile(AscendDeviceType.A2)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch("vllm_ascend.attention.attention_v1.envs_vllm.VLLM_BATCH_INVARIANT", False),
    ):
        pcp_builder = AscendAttentionMetadataBuilder(
            spec, ["model.layers.0.self_attn.attn"], _make_vllm_config(pcp_size=2), torch.device("cpu")
        )
        dcp_builder = AscendAttentionMetadataBuilder(
            spec, ["model.layers.0.self_attn.attn"], _make_vllm_config(dcp_size=2), torch.device("cpu")
        )
        full_only_builder = AscendAttentionMetadataBuilder(
            spec,
            ["model.layers.0.self_attn.attn"],
            _make_vllm_config(cudagraph_mode=CUDAGraphMode.FULL),
            torch.device("cpu"),
        )
        assert pcp_builder.enable_single_query_spec_verify is False
        assert dcp_builder.enable_single_query_spec_verify is False
        assert full_only_builder.enable_single_query_spec_verify is False

    # A2 and A3 enable single-query spec verify when VLLM_BATCH_INVARIANT=1.
    for profile in (a2_profile, a3_profile):
        with (
            patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=profile),
            patch("vllm_ascend.attention.attention_v1.envs_vllm.VLLM_BATCH_INVARIANT", True),
        ):
            inv_builder = AscendAttentionMetadataBuilder(
                spec, ["model.layers.0.self_attn.attn"], _make_vllm_config(), torch.device("cpu")
            )
            assert inv_builder.enable_single_query_spec_verify is True

    # FULL_AND_PIECEWISE with full_graph_mode=False skips prepare_graph_fia_layout; cross-page KV lengths
    # (31, 32, 33 across block_size=16 boundary 32) and multi-request 1-token PrefillCacheHit match reference.
    k_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    cfg_fp = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    impl = _make_backend_impl(cfg_fp, key_cache=k_cache, value_cache=v_cache)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch("vllm_ascend.attention.attention_v1.envs_vllm.VLLM_BATCH_INVARIANT", False),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.0.self_attn.attn"], cfg_fp, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)

        cross_page_table = torch.tensor([[1, 3, 5], [2, 4, 6]], dtype=torch.int32)
        common_cross = _make_common_metadata(
            query_ends=[3, 4],
            seq_lens=[33, 18],
            block_table=cross_page_table,
            num_reqs=2,
            num_actual_tokens=4,
            num_input_tokens=4,
            max_query_len=3,
            is_prefilling=[False, False],
            attn_state=AscendAttentionState.ChunkedPrefill,
        )
        meta_piecewise = builder.build(0, common_cross, full_graph_mode=False)
        assert meta_piecewise.fia_single_query_graph is None
        meta_full = builder.build(0, common_cross, full_graph_mode=True)
        assert meta_full.fia_single_query_graph is not None

        q_cross = torch.randn(4, 2, 32, dtype=torch.bfloat16)
        with patch(
            "vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score",
            side_effect=lambda **kw: (
                _reference_paged_causal_attention(
                    kw["query"],
                    k_cache,
                    v_cache,
                    kw["block_table"],
                    kw["actual_seq_lengths"],
                    kw["actual_seq_lengths_kv"],
                )
                .to(torch.bfloat16)
                .view(-1),
                None,
            ),
        ) as mock_fia:
            out_cross = impl.forward_fused_infer_attention(
                q_cross, k_cache, v_cache, meta_piecewise, torch.empty_like(q_cross), kv_cache=(k_cache, v_cache)
            )
        assert mock_fia.call_args.kwargs["actual_seq_lengths"] == [1, 2, 3, 4]
        assert mock_fia.call_args.kwargs["actual_seq_lengths_kv"] == [31, 32, 33, 18]
        assert mock_fia.call_args.kwargs["sparse_mode"] == 0
        ref_cross = _reference_paged_causal_attention(q_cross, k_cache, v_cache, cross_page_table, [3, 4], [33, 18]).to(
            torch.bfloat16
        )
        assert torch.equal(out_cross, ref_cross)

        # Multi-request all-1-token PrefillCacheHit under target spec-verify enabled skips mask safely with 1 query/row.
        common_1tok = _make_common_metadata(
            query_ends=[1, 2],
            seq_lens=[17, 33],
            block_table=cross_page_table,
            num_reqs=2,
            num_actual_tokens=2,
            num_input_tokens=2,
            max_query_len=1,
            is_prefilling=[False, False],
            attn_state=AscendAttentionState.PrefillCacheHit,
        )
        meta_1tok = builder.build(0, common_1tok, full_graph_mode=False)
        q_1tok = torch.randn(2, 2, 32, dtype=torch.bfloat16)
        seen_1tok: list[dict] = []
        with patch(
            "vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score",
            side_effect=lambda **kw: (seen_1tok.append(kw), (torch.zeros_like(kw["query"]), None))[1],
        ):
            impl.forward_fused_infer_attention(
                q_1tok, k_cache, v_cache, meta_1tok, torch.empty_like(q_1tok), kv_cache=(k_cache, v_cache)
            )
        assert seen_1tok[0]["actual_seq_lengths"] == [1, 2]
        assert seen_1tok[0]["actual_seq_lengths_kv"] == [17, 33]
        assert seen_1tok[0]["atten_mask"] is None
        assert seen_1tok[0]["sparse_mode"] == 0


def test_device_index_cache_stream_isolation_and_eviction_records_stream():
    block_table = torch.arange(600, dtype=torch.int32).view(300, 2)
    index_cache: dict = {}

    stream_a = SimpleNamespace(npu_stream=101)
    stream_b = SimpleNamespace(npu_stream=202)
    recorded_streams: list[Any] = []

    class _TrackedIndices:
        def __init__(self, tensor: torch.Tensor):
            self.tensor = tensor

        def record_stream(self, stream: Any) -> None:
            recorded_streams.append(stream)

    # Populate 256 distinct non-identity row patterns on stream_a, then trigger 257th insert on stream_b.
    with patch(
        "vllm_ascend.attention.fia_single_query._current_device_stream",
        return_value=(stream_a, 101),
    ):
        for i in range(_MAX_INDEX_CACHE_ENTRIES):
            num_tokens = i + 2
            q_ends = [*range(1, i + 1), i + 2]
            kv_lens = [10] * (i + 1)
            meta = SimpleNamespace(num_actual_tokens=num_tokens, fia_max_expand_width=3, fia_single_query=None)
            prepare_fia_layout(meta, q_ends, kv_lens, block_table, index_cache)
            if i == 0:
                first_key = next(iter(index_cache.keys()))
                first_indices, first_stream = index_cache[first_key]
                index_cache[first_key] = (_TrackedIndices(first_indices), first_stream)

    assert len(index_cache) == _MAX_INDEX_CACHE_ENTRIES
    # Same rows on stream_b misses stream_a's key, evicts entry 0, and calls record_stream(stream_a).
    with patch(
        "vllm_ascend.attention.fia_single_query._current_device_stream",
        return_value=(stream_b, 202),
    ):
        meta_b = SimpleNamespace(num_actual_tokens=2, fia_max_expand_width=3, fia_single_query=None)
        prepare_fia_layout(meta_b, [2], [10], block_table, index_cache)

    assert len(index_cache) == _MAX_INDEX_CACHE_ENTRIES
    assert recorded_streams == [stream_a]


def test_real_vllm_config_without_use_v2_model_runner_enables_on_a5_and_k0_control():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)

    with (
        patch("vllm.config.vllm.current_platform.check_and_update_config", return_value=None),
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch("vllm_ascend.attention.attention_v1.envs_vllm.VLLM_BATCH_INVARIANT", False),
    ):
        real_cfg = VllmConfig()
        assert not hasattr(real_cfg, "use_v2_model_runner")
        real_cfg.model_config = SimpleNamespace(
            max_model_len=4096,
            runner_type="generate",
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(sliding_window=None),
        )
        real_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        real_cfg.speculative_config = SimpleNamespace(
            num_speculative_tokens=2,
            parallel_drafting=False,
            speculator_config=SimpleNamespace(parallel_drafting=False),
            use_dspark=lambda: False,
        )
        enabled_builder = AscendAttentionMetadataBuilder(
            spec, ["model.layers.0.self_attn.attn"], real_cfg, torch.device("cpu")
        )
        assert enabled_builder.enable_single_query_spec_verify is True

        # K=0 control (no speculative config) keeps feature off even on A5.
        k0_cfg = VllmConfig()
        k0_cfg.model_config = real_cfg.model_config
        k0_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        k0_cfg.speculative_config = None
        k0_builder = AscendAttentionMetadataBuilder(
            spec, ["model.layers.0.self_attn.attn"], k0_cfg, torch.device("cpu")
        )
        assert k0_builder.enable_single_query_spec_verify is False


def test_pcp_partitioned_batch_never_unfolds_and_preserves_pcp_finalization():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, pcp_size=1)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    k_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    impl = _make_backend_impl(cfg, key_cache=k_cache, value_cache=v_cache)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)
        assert builder.enable_single_query_spec_verify is True

        pcp_common = _make_common_metadata(
            query_ends=[3, 6],
            seq_lens=[40, 50],
            block_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            num_reqs=2,
            num_actual_tokens=6,
            num_input_tokens=6,
            max_query_len=3,
            is_prefilling=[False, False],
            attn_state=AscendAttentionState.ChunkedPrefill,
            pcp_partitioned=True,
        )
        pcp_meta = builder.build(0, pcp_common)
        assert pcp_meta.pcp_partitioned is True
        assert pcp_meta.pcp_local_num_input_tokens == 6
        assert pcp_meta.fia_max_expand_width == 0
        assert pcp_meta.fia_single_query_graph is None
        assert impl._allow_single_query_fia(pcp_meta) is False


def test_full_attention_spec_compat_bridged_and_native_vs_excluded_specs():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)

    compat_full = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    base_attn = AttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    bridged_full = bridge_attention_layout(
        KVCacheLayerConfig(
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            spec=base_attn,
        )
    )
    bridged_swa = bridge_attention_layout(
        KVCacheLayerConfig(
            manager_config=ManagerConfig(SlidingWindowManager, SlidingWindowManager.Params(sliding_window=128)),
            spec=base_attn,
        )
    )
    swa_spec = SlidingWindowSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16, sliding_window=128)
    cross_spec = CrossAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    rswa_spec = RSWASpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16, rswa_window=128)
    composite_spec = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"model.layers.0.self_attn.attn": compat_full}
    )
    assert not hasattr(composite_spec, "dtype")

    # Exercise the real unpatched _FULL_ATTENTION_SPEC_TYPES automatic discovery.
    assert FullAttentionSpec in attention_v1._FULL_ATTENTION_SPEC_TYPES
    accepted_real: list[Any] = [compat_full, bridged_full]
    real_native_cls = getattr(attention_v1._vllm_kvi, "FullAttentionSpec", None)
    if isinstance(real_native_cls, type):
        assert real_native_cls in attention_v1._FULL_ATTENTION_SPEC_TYPES
        accepted_real.append(real_native_cls(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16))

    with patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile):
        for accepted_spec in accepted_real:
            b = AscendAttentionMetadataBuilder(
                accepted_spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu")
            )
            assert b.enable_single_query_spec_verify is True

        for rejected_spec in (base_attn, bridged_swa, swa_spec, cross_spec, rswa_spec, composite_spec):
            b = AscendAttentionMetadataBuilder(
                rejected_spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu")
            )
            assert b.enable_single_query_spec_verify is False

    # Verify the discovery helper picks up a native FullAttentionSpec when present on kvi.
    class _FakeNativeFullAttentionSpec(AttentionSpec):
        pass

    assert attention_v1._resolve_full_attention_spec_types(
        SimpleNamespace(FullAttentionSpec=_FakeNativeFullAttentionSpec)
    ) == (FullAttentionSpec, _FakeNativeFullAttentionSpec)
    assert attention_v1._resolve_full_attention_spec_types(SimpleNamespace()) == (FullAttentionSpec,)


def test_builder_subclass_does_not_enable_single_query_spec_verify():
    class _CustomSubBuilder(AscendAttentionMetadataBuilder):
        pass

    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch("vllm_ascend.attention.attention_v1.envs_vllm.VLLM_BATCH_INVARIANT", True),
    ):
        sub_builder = _CustomSubBuilder(spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu"))
        sub_builder.attn_mask_builder = MagicMock()
        sub_builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)
        assert sub_builder.enable_single_query_spec_verify is False
        meta = sub_builder.build(
            0,
            _make_common_metadata(
                query_ends=[3, 6],
                seq_lens=[40, 50],
                block_table=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                num_reqs=2,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
        )
        assert meta.fia_max_expand_width == 0
        assert meta.fia_single_query_graph is None


def test_adaptive_verification_partial_zero_budget_and_padded_dummy_requests():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)

    with patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)

        # 1) Partial adaptive budget: 2 real reqs admit 2 tokens each (last_loc=4), padded dummy req
        #    spans [4, 6) with seq_lens_np[2]=0 while num_actual_tokens stays at pre-compaction 6.
        bt_partial = torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.int32)
        meta_partial = builder.build(
            0,
            _make_common_metadata(
                query_ends=[2, 4, 6],
                seq_lens=[12, 22, 0],
                block_table=bt_partial,
                num_reqs=3,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
            full_graph_mode=True,
        )
        assert meta_partial.fia_single_query_graph is not None
        q_ends, kv_lens, tbl = meta_partial.fia_single_query_graph
        assert q_ends == [1, 2, 3, 4, 5, 6]
        assert kv_lens == [11, 12, 21, 22, 1, 1]
        assert tbl.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4], [0, 0], [0, 0]]

        # 2) Zero adaptive budget: 2 real reqs drop to 1 token each (last_loc=2), padded dummy req
        #    spans [2, 6) with seq_lens_np[2]=0 while num_actual_tokens=6.
        meta_zero = builder.build(
            0,
            _make_common_metadata(
                query_ends=[1, 2, 6],
                seq_lens=[12, 22, 0],
                block_table=bt_partial,
                num_reqs=3,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
            full_graph_mode=True,
        )
        assert meta_zero.fia_single_query_graph is not None
        q_ends_z, kv_lens_z, tbl_z = meta_zero.fia_single_query_graph
        assert q_ends_z == [1, 2, 3, 4, 5, 6]
        assert kv_lens_z == [12, 22, 1, 1, 1, 1]
        assert tbl_z.tolist() == [[1, 2], [3, 4], [0, 0], [0, 0], [0, 0], [0, 0]]

        # 3) Multi-request padded dummy requests: num_reqs=2 padded to num_reqs_padded=4 and 12 tokens
        #    (row 2 straddles num_actual_tokens=6 with seq_len=0, row 3 lies beyond num_actual_tokens).
        bt_multi = torch.tensor([[1, 2], [3, 4], [0, 0], [0, 0]], dtype=torch.int32)
        meta_multi = builder.build(
            0,
            _make_common_metadata(
                query_ends=[2, 4, 8, 12],
                seq_lens=[12, 22, 0, 0],
                block_table=bt_multi,
                num_reqs=4,
                num_actual_tokens=6,
                num_input_tokens=12,
                max_query_len=3,
                is_prefilling=[False, False, False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
            full_graph_mode=True,
        )
        assert meta_multi.fia_single_query_graph is not None
        q_ends_m, kv_lens_m, tbl_m = meta_multi.fia_single_query_graph
        assert q_ends_m == list(range(1, 13))
        assert kv_lens_m == [11, 12, 21, 22, 1, 1, 1, 1, 1, 1, 1, 1]
        assert tbl_m.tolist() == [[1, 2]] * 2 + [[3, 4]] * 2 + [[0, 0]] * 8

        # 4) All max_num_reqs=2 slots full when adaptive verification appends a synthetic boundary:
        #    seq_lens only has 2 entries [12, 22] and builder pads row 2 with seq_len=1 and zero blocks.
        bt_full_slots = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        meta_full_slots = builder.build(
            0,
            _make_common_metadata(
                query_ends=[2, 4, 6],
                seq_lens=[12, 22],
                block_table=bt_full_slots,
                num_reqs=3,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
            full_graph_mode=True,
        )
        assert meta_full_slots.seq_lens_list == [12, 22, 1]
        assert meta_full_slots.fia_num_real_reqs == 2
        assert meta_full_slots.fia_single_query_graph is not None
        q_ends_f, kv_lens_f, tbl_f = meta_full_slots.fia_single_query_graph
        assert q_ends_f == [1, 2, 3, 4, 5, 6]
        assert kv_lens_f == [11, 12, 21, 22, 1, 1]
        assert tbl_f.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4], [0, 0], [0, 0]]

        # Same builder metadata on the eager/piecewise path leaves synthetic row 2 unexpanded safely.
        e_full_ends, e_full_kv, e_full_tbl = prepare_fia_layout(
            meta_full_slots,
            meta_full_slots.actual_seq_lengths_q,
            meta_full_slots.seq_lens_list,
            meta_full_slots.block_tables,
        )
        assert e_full_ends == [1, 2, 3, 4, 6]
        assert e_full_kv == [11, 12, 21, 22, 1]
        assert e_full_tbl is not None and e_full_tbl.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4], [0, 0]]
        assert not is_all_single_query(e_full_ends, 6)

    # Eager layout helper also avoids crashing on a kv_length=0 dummy row while keeping it unexpanded.
    e_ends, e_kv, e_rows = single_query_layout([2, 4, 6], [12, 22, 0], max_expand_width=3)
    assert e_ends == [1, 2, 3, 4, 6]
    assert e_kv == [11, 12, 21, 22, 0]
    assert e_rows == [0, 0, 1, 1, 2]
    assert not is_all_single_query(e_ends, 6)

    # Genuine live metadata corruption (real row with kv_length=1 < width=2) still raises AssertionError.
    with pytest.raises(AssertionError):
        prepare_graph_fia_layout([2], [1], torch.tensor([[1, 2]], dtype=torch.int32), 2, 2, num_real_reqs=1)
    with pytest.raises(AssertionError):
        single_query_layout([2], [1], max_expand_width=3, num_real_reqs=1)


def test_bnsd_kv_cache_property_readonly_and_single_query_unfolding():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    cfg = _make_vllm_config(
        num_speculative_tokens=2,
        cudagraph_mode=CUDAGraphMode.NONE,
        kv_cache_layout="HND",
    )
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    # BNSD / HND layout: [num_blocks, num_kv_heads, block_size, head_size].
    k_cache_bnsd = torch.randn(8, 2, 16, 32, dtype=torch.bfloat16)
    v_cache_bnsd = torch.randn(8, 2, 16, 32, dtype=torch.bfloat16)
    impl = _make_backend_impl(cfg, key_cache=k_cache_bnsd, value_cache=v_cache_bnsd)

    assert impl.use_bnsd_kv_cache is True
    with pytest.raises(AttributeError):
        impl.use_bnsd_kv_cache = False  # type: ignore[misc]

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(
                capturing=False,
                is_draft_model=False,
                additional_kwargs={"capturing": False, "is_draft_model": False},
            ),
        ),
    ):
        builder = AscendAttentionMetadataBuilder(spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu"))
        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_attention_mask.return_value = torch.ones((16, 16), dtype=torch.bool)
        block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        meta = builder.build(
            0,
            _make_common_metadata(
                query_ends=[3, 6],
                seq_lens=[40, 50],
                block_table=block_table,
                num_reqs=2,
                num_actual_tokens=6,
                num_input_tokens=6,
                max_query_len=3,
                is_prefilling=[False, False],
                attn_state=AscendAttentionState.ChunkedPrefill,
            ),
        )
        seen: list[dict[str, Any]] = []
        query = torch.randn(6, 2, 32, dtype=torch.bfloat16)
        with patch(
            "vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score",
            side_effect=lambda **kw: (seen.append(kw), (torch.zeros_like(kw["query"]), None))[1],
        ):
            impl.forward_fused_infer_attention(
                query, k_cache_bnsd, v_cache_bnsd, meta, torch.empty_like(query), kv_cache=(k_cache_bnsd, v_cache_bnsd)
            )
        assert len(seen) == 1
        assert seen[0]["key"].shape == (8, 2, 16, 32)
        assert seen[0]["block_size"] == 16
        assert seen[0]["actual_seq_lengths"] == [1, 2, 3, 4, 5, 6]
        assert seen[0]["actual_seq_lengths_kv"] == [38, 39, 40, 48, 49, 50]
        assert seen[0]["block_table"].tolist() == [[1, 2]] * 3 + [[3, 4]] * 3
        assert seen[0]["atten_mask"] is None
        assert seen[0]["sparse_mode"] == 0


def test_sinks_and_qfa_int8_are_excluded_from_single_query_fia():
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    cfg = _make_vllm_config(num_speculative_tokens=2, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    k_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    v_cache = torch.randn(8, 16, 2, 32, dtype=torch.bfloat16)
    impl_with_sinks = _make_backend_impl(
        cfg, key_cache=k_cache, value_cache=v_cache, sinks=torch.zeros(2, dtype=torch.bfloat16)
    )

    with (
        patch("vllm_ascend.attention.attention_v1.get_current_hardware_profile", return_value=a5_profile),
        patch("vllm_ascend.attention.attention_v1.is_qfa_int8_kv_quant", return_value=True),
    ):
        qfa_builder = AscendAttentionMetadataBuilder(spec, ["model.layers.0.self_attn.attn"], cfg, torch.device("cpu"))
        assert qfa_builder.enable_single_query_spec_verify is False

    with patch(
        "vllm_ascend.ascend_forward_context.get_forward_context",
        return_value=SimpleNamespace(
            capturing=False,
            is_draft_model=False,
            additional_kwargs={"capturing": False, "is_draft_model": False},
        ),
    ):
        assert (
            impl_with_sinks._allow_single_query_fia(SimpleNamespace(causal=True, model_runner_type="generate")) is False
        )
