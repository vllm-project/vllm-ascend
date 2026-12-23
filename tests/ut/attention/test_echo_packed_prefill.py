# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Echo colocated FP8 main cache registration and writeback."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import echo_decode
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as offload
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

PAGE = 128
BLOCKS = 3
LAYER = "model.layers.0.self_attn.attn"


def test_registered_packed_cache_preserves_capacity_and_writes_one_descriptor_per_slot():
    spec = AscendMLAAttentionSpec(
        block_size=PAGE,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_sparse_sfa_c8=True,
        store_on_host=True,
    )
    config = SimpleNamespace(
        use_echo_decode=True,
        use_fp8_kv_cache=True,
        use_direct_decode_slots=True,
        a5_host_pool_scope="rank_local",
        keep_device_kv_cache=True,
    )
    size = BLOCKS * spec.page_size_bytes
    backend = SimpleNamespace(get_kv_cache_shape=lambda *args: args)
    hot_k = torch.empty((1, 2 * PAGE, 1, 512), dtype=torch.bfloat16)
    hot_v = torch.empty((1, 2 * PAGE, 1, 64), dtype=torch.bfloat16)
    device_alloc = Mock(side_effect=lambda length, alignment: torch.empty(length, dtype=torch.int8))
    with (
        patch.object(
            offload,
            "empty_aligned_int8_cpu_tensors",
            return_value=[torch.empty(size, dtype=torch.int8), torch.empty(0, dtype=torch.int8)],
        ),
        patch.object(offload, "allocate_kv_offload_topk_buffer_pair", return_value=(hot_k, hot_v)),
    ):
        raw = offload.allocate_kv_cache_tensors_for_sparse_kv_offload(size, 0, PAGE, 0, True, device_alloc)
        cache = offload.reshape_kv_cache_tensors_for_sparse_kv_offload(raw, spec, backend, 0, None, config)
    device_alloc.assert_called_once_with(size, PAGE)
    assert cache[0].shape == cache[2].shape == (BLOCKS, PAGE, 1, C8_ROW_BYTES)
    assert cache[0].data_ptr() == raw[0].data_ptr()
    assert cache[2].data_ptr() == raw[2].data_ptr()
    assert cache[1] is None and cache[3].numel() == 0

    manager = offload.SparseKVOffloadManager.__new__(offload.SparseKVOffloadManager)
    manager.kv_cache_config = SimpleNamespace(
        num_blocks=BLOCKS, kv_cache_groups=[SimpleNamespace(layer_names=[LAYER], kv_cache_spec=spec)]
    )
    manager.sparse_kv_offload_config = config
    manager.use_echo_decode = manager.rank_local_host_pool = True
    manager.use_fused_overlap = manager.use_fused_copy_sfa = False
    manager.tp_rank = 0
    manager.decode_width = manager.max_num_tokens = 4
    manager.num_target_layers = manager.max_num_reqs = manager.max_num_topk_rows = 1
    manager.topk = manager.topk_buffer_size = manager.block_size = PAGE
    manager._device_pool_address = Mock(side_effect=lambda address, **kw: address + PAGE)
    with patch.object(echo_decode, "EchoDecode"), patch.object(echo_decode, "set_active_echo_decode"):
        manager.register_kv_caches({LAYER: cache})
    assert manager.token_size_bytes_k == C8_ROW_BYTES and manager.token_size_bytes_v == 0
    assert manager.dvas_v_bases == manager.dvas_k_bases == [cache[2].data_ptr() + PAGE]
    echo_decode.EchoDecode._validate_cache_layout(manager, BLOCKS)

    manager._submit_kv_writeback = Mock()
    slots = torch.tensor([PAGE + 1, -1, BLOCKS * PAGE, 0], dtype=torch.int32)
    manager.offload_new_kv(LAYER, slots, cache[2], None, cache[0], None, None, None, has_prefill=True)
    manager._submit_kv_writeback.assert_called_once_with(cache[0].device)
    assert manager.d2h_size_npu.tolist() == [4]
    assert manager.d2h_lengths_npu[:4].tolist() == [C8_ROW_BYTES, 0, 0, C8_ROW_BYTES]
    assert manager.d2h_dst_ptrs_npu[0] == manager.dvas_k_bases[0] + (PAGE + 1) * C8_ROW_BYTES
    assert manager.d2h_src_ptrs_npu[0] == cache[0].data_ptr() + (PAGE + 1) * C8_ROW_BYTES


@pytest.mark.parametrize("has_indexer", [True, False])
def test_packed_main_keeps_indexer_planes_separate(has_indexer):
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.has_indexer = has_indexer
    impl.qk_rope_head_dim = 64
    impl.enable_sparse_sfa_c8 = True
    planes = (object(), object())
    impl.indexer = SimpleNamespace(k_cache=SimpleNamespace(kv_cache=planes), num_cache_tensors=len(planes))
    main = object()
    cache = (main, None, object(), object(), object(), object())
    assert impl._compose_sfa_kv_cache(cache) == ((main, *planes) if has_indexer else (main,))


@pytest.mark.parametrize("decode", [True, False])
def test_packed_writeback_follows_device_store_and_skips_direct_decode(decode):
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl._is_decode_only = Mock(return_value=decode)
    impl._offload_layer_name = Mock(return_value=LAYER)
    impl._cpu_cache_pair = Mock(return_value=(object(), None))
    actions = []
    manager = Mock()
    manager.offload_new_kv.side_effect = lambda **kwargs: actions.append("writeback")
    with (
        patch.object(AscendSFAImpl, "_store_packed_kv_cache", side_effect=lambda *args: actions.append("store")),
        patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager", return_value=manager),
    ):
        impl._store_packed_kv_cache(None, None, None, (object(),), torch.arange(2), object())
    assert actions == ([] if decode else ["store", "writeback"])


@pytest.mark.parametrize(
    "layer, ordered, skip_topk", [(39, True, False), (0, True, False), (39, False, False), (39, True, True)]
)
def test_mtp_reuses_ordered_prefill_indices_without_modifying_decode_or_padding(layer, ordered, skip_topk):
    tag = 1 << 30
    native = torch.tensor([[tag + 1, 3, 6, 9], [3, 6, 9, 1], [7, 8, 1, 2]], dtype=torch.int32)
    cache = native.clone()
    impl = SimpleNamespace(skip_topk=skip_topk, use_index_cache=True, topk_indices_buffer=cache)
    manager = SimpleNamespace(
        mtp_layer_id=39,
        _get_offload_layer_id=Mock(return_value=layer),
        echo_decode=SimpleNamespace(ordered_input=ordered),
    )
    AscendSFAKVOffloadImpl._order_mtp_prefill_cache(impl, manager, LAYER, 1, 2)
    expected = native.clone()
    if layer == manager.mtp_layer_id and ordered and not skip_topk:
        expected[1] = torch.tensor([tag + 1, 3, 6, 9])
    torch.testing.assert_close(cache, expected)


@pytest.mark.parametrize("decodes,prefills,expected", [(1, 0, True), (1, 1, False), (0, 1, False), (0, 0, False)])
def test_v2_chunked_prefill_uses_decode_slots_only_for_pure_verification(decodes, prefills, expected):
    metadata = SimpleNamespace(
        attn_state=AscendAttentionState.ChunkedPrefill,
        num_decodes=decodes,
        num_prefills=prefills,
    )
    assert AscendSFAKVOffloadImpl._is_decode_only(metadata) is expected
