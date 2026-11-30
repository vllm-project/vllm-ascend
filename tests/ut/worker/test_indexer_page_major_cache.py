# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.core.indexer_cache_config import (
    IndexerCacheConfig,
    indexer_page_transfer_view,
    indexer_pool_model_name,
    validate_page_major_indexer_spec,
)
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.device import device_op
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.sparse_column_layout import (
    SparseColumnRole,
    discover_layer_sparse_columns,
)
from vllm_ascend.worker.v2 import attn_utils


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(("block_size", "kernel_tokens"), [(128, 64), (128, 128)])
def test_runtime_indexer_components_are_zero_copy_and_opt_in(monkeypatch, enabled, block_size, kernel_tokens):
    name = "model.layers.0.self_attn.indexer.k_cache"
    spec = AscendSFAIndexerCacheSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    nb = 3
    # Exercise a nonzero shared-slot offset, with both prefix and suffix guards.
    offset = 512
    span = nb * spec.page_size_bytes
    backing = torch.full((offset + span + 512,), -7, dtype=torch.int8)
    descriptor = SimpleNamespace(layers=[name], offset=offset, layer_stride=0, block_stride=spec.page_size_bytes)
    config = SimpleNamespace(kv_cache_tensors=[descriptor], num_blocks_of=lambda _: nb)
    group = SimpleNamespace(
        kv_cache_group_id=0,
        kernel_block_size=kernel_tokens,
        kv_cache_spec=spec,
        backend=AscendSFAIndexerBackend,
        layer_names=[name],
    )
    monkeypatch.setattr(attn_utils, "indexer_page_major_enabled", lambda: enabled)
    caches = attn_utils.create_kv_cache_runtime_views(config, backing, [group], [kernel_tokens], {})
    key, scale = caches[name]
    pages = nb * (block_size // kernel_tokens)
    assert key.shape == (pages, kernel_tokens, 1, 128)
    assert scale.shape == (pages, kernel_tokens, 1, 1)
    assert key.data_ptr() == backing.data_ptr() + offset
    assert key.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr() == backing.data_ptr()
    if enabled:
        page_bytes = kernel_tokens * 130
        assert key.stride(0) == page_bytes
        assert scale.stride(0) == page_bytes // 2
        assert scale.data_ptr() - key.data_ptr() == kernel_tokens * 128
        raw = indexer_page_transfer_view(caches[name])
        assert raw.shape == (pages, kernel_tokens, 130)
        assert raw.data_ptr() == key.data_ptr() and raw.is_contiguous()
        key.fill_(11)
        scale.fill_(0.5)
        physical = raw.view(pages, page_bytes)
        assert torch.all(physical[:, : kernel_tokens * 128] == 11)
        torch.testing.assert_close(
            physical[:, kernel_tokens * 128 :].view(torch.float16),
            torch.full((pages, kernel_tokens), 0.5, dtype=torch.float16),
        )
        # A whole-page Host-DDR round trip restores both components together.
        snapshot = raw[1].clone()
        key[1].zero_()
        scale[1].zero_()
        raw[1].copy_(snapshot)
        assert torch.all(key[1] == 11) and torch.all(scale[1] == 0.5)
        if kernel_tokens == 128:
            pool_worker = object.__new__(LayerwiseKVPoolWorker)
            pool_worker.num_blocks = nb
            expected_seg_bytes = (block_size // kernel_tokens) * 16640
            assert pool_worker._get_cache_transfer_segments(raw) == [
                (raw.data_ptr(), expected_seg_bytes, expected_seg_bytes)
            ]
    else:
        assert key.is_contiguous() and scale.is_contiguous()
        assert scale.data_ptr() - key.data_ptr() == key.numel()
        with pytest.raises(ValueError, match="adjacent whole-page"):
            indexer_page_transfer_view(caches[name])
    assert torch.all(backing[:offset] == -7) and torch.all(backing[offset + span :] == -7)

    # Also verify _reshape_kv_cache_v2 preserves the exact same page-major/split contract.
    if enabled:
        raw_layer = torch.zeros(span, dtype=torch.int8)
    else:
        k_bytes = pages * kernel_tokens * 128
        raw_layer = (torch.zeros(k_bytes, dtype=torch.int8), torch.zeros(span - k_bytes, dtype=torch.int8))
    kcfg = SimpleNamespace(
        num_blocks=nb,
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(attn_utils, "build_qwen4_kv_cache_layout", lambda *_a, **_kw: None)
    reshaped = attn_utils._reshape_kv_cache_v2(
        attn_groups=[group],
        kv_cache_raw_tensors={name: raw_layer},
        cache_dtype="int8",
        kernel_block_sizes=[kernel_tokens],
        shared_kv_cache_layers={},
        kv_cache_config=kcfg,
    )
    rk, rs = reshaped[name]
    assert rk.shape == (pages, kernel_tokens, 1, 128)
    assert rs.shape == (pages, kernel_tokens, 1, 1)
    if enabled:
        assert rk.stride(0) == kernel_tokens * 130
        assert rs.data_ptr() - rk.data_ptr() == kernel_tokens * 128
    else:
        assert rk.is_contiguous() and rs.is_contiguous()
        assert rs.data_ptr() == raw_layer[1].data_ptr()


def test_transfer_alias_requires_fp16_scale_and_shared_storage():
    tokens, pages, page_bytes = 128, 3, 16640
    raw = torch.zeros(pages * page_bytes, dtype=torch.int8)
    key, scale = attn_utils.create_cache_component_views(
        raw,
        [(pages, tokens, 1, 128), (pages, tokens, 1, 1)],
        [torch.int8, torch.float16],
        page_bytes,
    )
    alias = indexer_page_transfer_view((key, scale))
    assert alias.shape == (pages, 128, 130)
    assert alias.dtype == torch.uint8
    assert alias.stride(0) == 16640
    assert alias.nbytes == raw.nbytes
    with pytest.raises(ValueError, match="geometry"):
        indexer_page_transfer_view((key, scale.clone()))
    fp32_raw = torch.zeros(pages * tokens * 132, dtype=torch.int8)
    fp32_key, fp32_scale = attn_utils.create_cache_component_views(
        fp32_raw,
        [(pages, tokens, 1, 128), (pages, tokens, 1, 1)],
        [torch.int8, torch.float32],
        tokens * 132,
    )
    with pytest.raises(ValueError, match="geometry"):
        indexer_page_transfer_view((fp32_key, fp32_scale))


def test_packed_indexer_has_one_sparse_transfer_column():
    name = "model.layers.0.self_attn.indexer.k_cache"
    nb, sched_tokens, page_rows, page_bytes, expected_scale = 3, 128, 128, 16640, 1
    pages = nb * expected_scale
    block_bytes = expected_scale * page_bytes
    raw = torch.zeros(pages, page_rows, 130, dtype=torch.uint8)
    spec = AscendSFAIndexerCacheSpec(
        block_size=sched_tokens,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    builder = SimpleNamespace(
        get_layer_column_geometry=lambda _: (
            np.array([raw.data_ptr()]),
            np.array([block_bytes]),
            np.array([block_bytes]),
            np.array([0]),
            8192,
        )
    )
    worker = SimpleNamespace(
        use_layerwise_transfer=True,
        use_block_key_layerwise=False,
        load_async=False,
        use_kvpp=False,
        pp_size=1,
        dcp_size=1,
        pcp_size=1,
        num_blocks=nb,
        cacheable_group_ids={0},
        kv_caches={name: (raw,)},
        grouped_block_size=[sched_tokens],
        _global_to_local_layer={0: 0},
        _as_cache_tuple=lambda x: x,
        _extract_physical_layer_index=lambda _: 0,
        _groups_for_layerwise_transfer=lambda _: [(0, 0)],
        kv_recv_thread=SimpleNamespace(group_builders=None, layer_batch_builder=builder),
    )
    config = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)])
    (entry,) = discover_layer_sparse_columns(worker, config)
    assert entry.role == SparseColumnRole.SPARSE_INDEXER
    assert entry.col_indices == (0,) and entry.src_offsets == (8192,)
    assert entry.row_bytes == (130,) and entry.page_bytes == (page_bytes,)
    assert entry.block_scale == expected_scale and entry.page_rows == page_rows
    assert entry.sched_block_tokens == sched_tokens
    assert entry.caches[0].data_ptr() == raw.data_ptr()


def test_page_major_store_keeps_real_strides_and_padded_slots(monkeypatch):
    raw = torch.zeros(3 * 16640, dtype=torch.int8)
    caches = attn_utils.create_cache_component_views(
        raw,
        [(3, 128, 1, 128), (3, 128, 1, 1)],
        [torch.int8, torch.float16],
        16640,
    )
    impl = object.__new__(AscendSFAIndexerBackend)
    impl.k_cache = SimpleNamespace(kv_cache=caches)
    slots = torch.tensor([0, 129, -1])
    key = torch.ones(3, 128, dtype=torch.int8)
    scales = torch.ones(3, 1, dtype=torch.float16)
    store = Mock()
    monkeypatch.setattr(indexer_module, "indexer_page_major_enabled", lambda: True)
    monkeypatch.setattr(indexer_module, "HAS_TRITON", True)
    monkeypatch.setattr(indexer_module, "store_indexer_key_scale", store)
    impl.write_cache(key, scales, slots)
    assert store.call_args.args[3] is caches[0] and store.call_args.args[4] is caches[1]
    assert store.call_args.args[2].data_ptr() == slots.data_ptr()
    assert store.call_args.kwargs == {"block_size": 128, "key_block_stride": 16640, "scale_block_stride": 8320}


@pytest.mark.parametrize("enabled", [False, True])
def test_a3_selector_uses_original_cache_views_and_legacy_dispatch(monkeypatch, enabled):
    raw = torch.zeros(3 * 16640, dtype=torch.int8)
    caches = tuple(
        attn_utils.create_cache_component_views(
            raw,
            [(3, 128, 1, 128), (3, 128, 1, 1)],
            [torch.int8, torch.float16],
            16640,
        )
    )
    output = torch.zeros(2, 1, 32, dtype=torch.int32)
    metadata_op, select = Mock(return_value=torch.zeros(1)), Mock(return_value=(output, torch.empty(0)))
    legacy = Mock(return_value=output)
    monkeypatch.setattr(device_op, "indexer_page_major_enabled", lambda: enabled)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", metadata_op, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2", select, raising=False)
    monkeypatch.setattr(device_op.torch_npu, "npu_quant_lightning_indexer", legacy, raising=False)
    result = device_op.BaseDeviceAdaptor.indexer_select_post_process(
        torch.zeros(2, 64, 128, dtype=torch.int8),
        torch.ones(2, 64, dtype=torch.float16),
        (2, 64, 128),
        torch.ones(2, 64),
        caches,
        0,
        1,
        SimpleNamespace(block_table=torch.tensor([[0, 1]])),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([129], dtype=torch.int32),
        True,
        False,
        True,
        topk=32,
    )
    assert result is output
    call = select.call_args if enabled else legacy.call_args
    assert call.kwargs["key"] is caches[0]
    assert call.kwargs["key_dequant_scale"].data_ptr() == caches[1].data_ptr()
    if enabled:
        legacy.assert_not_called()
        assert call.kwargs["quant_mode"] == 2 and call.kwargs["enable_dcp"] is False
        assert call.kwargs["key"].stride(0) == 16640
        assert call.kwargs["key_dequant_scale"].stride(0) == 8320
        assert metadata_op.call_args.kwargs["cmp_ratio"] == 1
    else:
        select.assert_not_called()
        metadata_op.assert_not_called()


def test_layout_config_strict_bool_and_separate_pool_namespace():
    for bad in (1, "true", [], None):
        with pytest.raises((TypeError, ValueError)):
            IndexerCacheConfig(page_major=bad)
    cfg = SimpleNamespace(model_config=SimpleNamespace(model="/models/glm"), additional_config={})
    assert indexer_pool_model_name(cfg) == "glm"
    cfg.additional_config = {"indexer_cache_config": {"page_major": True}}
    assert indexer_pool_model_name(cfg) == "glm@indexer-page-major-v1"
    assert IndexerCacheConfig.from_vllm_config(MagicMock()).page_major is False
    assert indexer_pool_model_name(MagicMock(model_config=SimpleNamespace(model="/m/glm"))) == "glm"


def test_two_shared_slots_keep_physical_page_layout(monkeypatch):
    names = [f"model.layers.{i}.self_attn.indexer.k_cache" for i in range(4)]
    spec = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    slot_bytes = 3 * spec.page_size_bytes
    backing = torch.zeros(2 * slot_bytes, dtype=torch.int8)
    descriptors = [
        SimpleNamespace(
            layers=[names[slot], names[slot + 2]],
            offset=slot * slot_bytes,
            layer_stride=0,
            block_stride=spec.page_size_bytes,
        )
        for slot in range(2)
    ]
    config = SimpleNamespace(kv_cache_tensors=descriptors, num_blocks_of=lambda _: 3)
    group = SimpleNamespace(
        kv_cache_group_id=0,
        kernel_block_size=128,
        kv_cache_spec=spec,
        backend=AscendSFAIndexerBackend,
        layer_names=names,
    )
    monkeypatch.setattr(attn_utils, "indexer_page_major_enabled", lambda: True)
    caches = attn_utils.create_kv_cache_runtime_views(config, backing, [group], [128], {})
    aliases = [indexer_page_transfer_view(caches[name]) for name in names]
    assert aliases[0].data_ptr() == aliases[2].data_ptr() == backing.data_ptr()
    assert aliases[1].data_ptr() == aliases[3].data_ptr() == backing.data_ptr() + slot_bytes
    caches[names[0]][0].fill_(21)
    caches[names[0]][1].fill_(0.25)
    assert torch.all(caches[names[2]][0] == 21) and torch.all(caches[names[2]][1] == 0.25)
    assert torch.all(aliases[1] == 0)


def test_one_sdma_descriptor_covers_both_indexer_sections():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import LayerBatchBuilder

    page_bytes = 16640
    builder = object.__new__(LayerBatchBuilder)
    builder._layer_cache_entry_offsets_np = np.array([0, 1])
    builder._kv_caches_base_addr_np = np.array([1_000_000], dtype=np.int64)
    builder._block_len_np = np.array([page_bytes], dtype=np.int64)
    builder._block_stride_np = np.array([page_bytes], dtype=np.int64)
    builder.layer_byte_offset = 8192
    builder.page_size_bytes = page_bytes
    addresses, sizes, gvas = builder._build_transfer_arrays(
        np.array([2], dtype=np.int64),
        np.array([2_000_000], dtype=np.int64),
        0,
    )
    assert addresses.tolist() == [1_000_000 + 2 * page_bytes]
    assert sizes.tolist() == [page_bytes]
    assert gvas.tolist() == [2_000_000 + 8192]


def test_packed_registration_retains_compute_identity_after_transfer_alias():
    name = "model.layers.0.self_attn.indexer.k_cache"
    raw = torch.zeros(3 * 16640, dtype=torch.int8)
    caches = tuple(
        attn_utils.create_cache_component_views(
            raw,
            [(3, 128, 1, 128), (3, 128, 1, 1)],
            [torch.int8, torch.float16],
            16640,
        )
    )
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_recoverssm = False
    worker.selected_kv_runtime = None
    worker._dspark_draft_layer_names = set()
    worker._set_num_blocks = lambda _: None
    worker._register_dspark_prefix_cache = lambda _: None

    def register_transfer(target, *_):
        worker.kv_caches = {entry: (indexer_page_transfer_view(views),) for entry, views in target.items()}

    worker._register_kv_caches = register_transfer
    incoming = {name: caches}
    worker.register_kv_caches(incoming)
    assert len(worker.kv_caches[name]) == 1
    assert worker._registered_compute_caches is not incoming
    assert worker._registered_compute_caches[name] is caches
    worker.selected_kv_runtime = SimpleNamespace(_closed=False)
    # Repeated registration and fresh Python views of unchanged storage are safe.
    worker.register_kv_caches(incoming)
    equivalent = tuple(view.as_strided(view.shape, view.stride()) for view in caches)
    worker.register_kv_caches({name: equivalent})
    registered = worker.kv_caches
    with pytest.raises(RuntimeError, match="replacing cache"):
        worker.register_kv_caches({name: tuple(view.clone() for view in caches)})
    with pytest.raises(RuntimeError, match="changing registered cache layers"):
        worker.register_kv_caches({})
    assert worker.kv_caches is registered
    assert worker.kv_caches[name][0].data_ptr() == caches[0].data_ptr()


def test_a3_selector_makes_noncontiguous_query_and_weights_contiguous(monkeypatch):
    raw = torch.zeros(3 * 16640, dtype=torch.int8)
    caches = tuple(
        attn_utils.create_cache_component_views(
            raw,
            [(3, 128, 1, 128), (3, 128, 1, 1)],
            [torch.int8, torch.float16],
            16640,
        )
    )
    output = torch.zeros(2, 1, 32, dtype=torch.int32)
    metadata_op, select = Mock(return_value=torch.zeros(1)), Mock(return_value=(output, torch.empty(0)))
    monkeypatch.setattr(device_op, "indexer_page_major_enabled", lambda: True)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", metadata_op, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2", select, raising=False)
    kw = torch.arange(2 * 192, dtype=torch.float16).reshape(2, 192)
    weights = kw[:, 128:]
    assert weights.stride() == (192, 1) and not weights.is_contiguous()
    q_li = torch.ones(2, 64, 256, dtype=torch.int8)[:, :, :128]
    q_li_scale = torch.ones(2, 128, dtype=torch.float16)[:, :64]
    assert not q_li.is_contiguous() and not q_li_scale.is_contiguous()
    result = device_op.BaseDeviceAdaptor.indexer_select_post_process(
        q_li,
        q_li_scale,
        (2, 64, 128),
        weights,
        caches,
        0,
        1,
        SimpleNamespace(block_table=torch.tensor([[0, 1]])),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([129], dtype=torch.int32),
        True,
        False,
        True,
        topk=32,
    )
    assert result is output
    kwargs = select.call_args.kwargs
    assert kwargs["query"].is_contiguous()
    assert kwargs["weights"].is_contiguous() and kwargs["weights"].dtype == torch.float16
    assert kwargs["query_dequant_scale"].is_contiguous()
    torch.testing.assert_close(kwargs["weights"], weights.contiguous())


def test_standalone_page_major_deployment_validation_and_trailing_slash_namespace(monkeypatch):
    def _make_vllm_cfg(
        *,
        page_major,
        model="/models/glm/",
        block_size=128,
        user_specified=True,
        max_num_seqs=512,
        max_num_batched_tokens=131072,
        use_layerwise=True,
    ):
        additional = {"indexer_cache_config": {"page_major": True}} if page_major else {}
        return SimpleNamespace(
            additional_config=additional,
            attention_config=SimpleNamespace(indexer_kv_dtype="int8", hisparse_config=None),
            cache_config=SimpleNamespace(block_size=block_size, user_specified_block_size=user_specified),
            model_config=SimpleNamespace(
                model=model,
                enforce_eager=True,
                enable_sleep_mode=False,
                hf_text_config=SimpleNamespace(model_type="glm_moe_dsa"),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_dbo=False,
            ),
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
            ),
            kv_transfer_config=SimpleNamespace(
                kv_connector="AscendStoreConnector",
                kv_role="kv_producer",
                kv_connector_extra_config={"backend": "memcache", "use_layerwise": use_layerwise, "load_async": False},
            ),
            speculative_config=None,
        )

    import vllm.triton_utils as triton_utils

    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(torch.npu, "is_available", lambda: False, raising=False)
    ascend_cfg = SimpleNamespace(
        enable_kv_nz=False,
        kvpp_config=SimpleNamespace(size=1),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        xlite_graph_config=SimpleNamespace(enabled=False),
        selected_kv_config=SimpleNamespace(enabled=False),
    )
    # Decoupled from SelectedKVConfig UB bounds (65536 / 256); BS128-only when user_specified=True.
    cfg_ok = _make_vllm_cfg(page_major=True, block_size=128, max_num_seqs=512, max_num_batched_tokens=131072)
    IndexerCacheConfig(page_major=True).validate_deployment(cfg_ok, ascend_cfg)
    cfg_default_bs = _make_vllm_cfg(page_major=True, block_size=16, user_specified=False)
    IndexerCacheConfig(page_major=True).validate_deployment(cfg_default_bs, ascend_cfg)
    for bad_bs in (256, 64):
        cfg_bad_bs = _make_vllm_cfg(page_major=True, block_size=bad_bs, user_specified=True)
        with pytest.raises(ValueError, match="requires block_size=128"):
            IndexerCacheConfig(page_major=True).validate_deployment(cfg_bad_bs, ascend_cfg)
    cfg_bulk = _make_vllm_cfg(page_major=True, block_size=128, use_layerwise=False)
    with pytest.raises(ValueError, match="use_layerwise=True"):
        IndexerCacheConfig(page_major=True).validate_deployment(cfg_bulk, ascend_cfg)
    cfg_tp_ok = _make_vllm_cfg(page_major=True, block_size=128)
    cfg_tp_ok.parallel_config.tensor_parallel_size = 1
    cfg_tp_ok.kv_transfer_config.kv_connector_extra_config.update(prefill_tp_size=1, decode_tp_size=1)
    IndexerCacheConfig(page_major=True).validate_deployment(cfg_tp_ok, ascend_cfg)
    for bad_extra in (
        {"decode_tp_size": 2},
        {"prefill_tp_size": 2},
        {"tp_mismatch": True},
        {"decode_dcp_size": 2},
        {"prefill_pcp_size": 2},
    ):
        cfg_bad_dist = _make_vllm_cfg(page_major=True, block_size=128)
        cfg_bad_dist.parallel_config.tensor_parallel_size = 1
        cfg_bad_dist.kv_transfer_config.kv_connector_extra_config.update(bad_extra)
        with pytest.raises(ValueError, match="TP/CP mismatch"):
            IndexerCacheConfig(page_major=True).validate_deployment(cfg_bad_dist, ascend_cfg)

    for page_major in (False, True):
        cfg = _make_vllm_cfg(page_major=page_major, model="/models/glm/")
        expected_name = "glm@indexer-page-major-v1" if page_major else ""
        assert indexer_pool_model_name(cfg) == expected_name

        sched = object.__new__(LayerwiseKVPoolScheduler)
        sched.model_name = indexer_pool_model_name(cfg)

        worker = object.__new__(LayerwiseKVPoolWorker)
        worker.vllm_config = cfg
        pool_worker_mod = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"
        monkeypatch.setattr(f"{pool_worker_mod}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{pool_worker_mod}.get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(
            f"{pool_worker_mod}.get_pcp_group",
            lambda: SimpleNamespace(world_size=1, rank_in_group=0),
        )
        monkeypatch.setattr(f"{pool_worker_mod}.get_decode_context_model_parallel_world_size", lambda: 1)
        worker._init_parallelism_info(
            SimpleNamespace(
                model="/models/glm/",
                hf_text_config=SimpleNamespace(),
                get_layers_start_end_indices=lambda _: (0, 1),
                get_total_num_hidden_layers=lambda: 1,
                get_num_layers=lambda _: 1,
            ),
            SimpleNamespace(pipeline_parallel_size=1),
        )
        assert sched.model_name == worker.model_name == expected_name


@pytest.mark.parametrize(
    "bad_spec",
    [
        AscendSFAIndexerCacheSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
        ),
        AscendSFAIndexerCacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
        ),
        AscendSFAIndexerCacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            scale_dim=0,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=False,
        ),
    ],
)
def test_page_major_rejects_non_128_fp32_scale_and_unquantized_specs(monkeypatch, bad_spec):
    name = "model.layers.0.self_attn.indexer.k_cache"
    with pytest.raises(ValueError, match="block_size=128 and INT8/FP16"):
        validate_page_major_indexer_spec(bad_spec)
    monkeypatch.setattr(attn_utils, "indexer_page_major_enabled", lambda: True)
    group = SimpleNamespace(
        kv_cache_group_id=0,
        kernel_block_size=128,
        kv_cache_spec=bad_spec,
        backend=AscendSFAIndexerBackend,
        layer_names=[name],
    )
    raw = torch.zeros(2 * bad_spec.page_size_bytes, dtype=torch.int8)
    desc = SimpleNamespace(layers=[name], offset=0, layer_stride=0, block_stride=bad_spec.page_size_bytes)
    cfg = SimpleNamespace(kv_cache_tensors=[desc], num_blocks_of=lambda _: 2)
    with pytest.raises(ValueError, match="block_size=128 and INT8/FP16"):
        attn_utils.create_kv_cache_runtime_views(cfg, raw, [group], [128], {})
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(attn_utils, "build_qwen4_kv_cache_layout", lambda *_a, **_kw: None)
    kcfg = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=bad_spec)],
    )
    with pytest.raises(ValueError, match="block_size=128 and INT8/FP16"):
        attn_utils._reshape_kv_cache_v2(
            attn_groups=[group],
            kv_cache_raw_tensors={name: raw},
            cache_dtype="int8",
            kernel_block_sizes=[128],
            shared_kv_cache_layers={},
            kv_cache_config=kcfg,
        )
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_layerwise = True
    worker.load_async = False
    worker.backend_name = "memcache"
    worker.kv_cache_config = kcfg
    monkeypatch.setattr(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.indexer_page_major_enabled",
        lambda: True,
    )
    with pytest.raises(ValueError, match="block_size=128 and INT8/FP16"):
        worker._register_kv_caches({name: raw})


def test_store_indexer_key_scale_skips_empty_slots(monkeypatch):
    from vllm_ascend.ops.triton import sfa_indexer_store

    kernel = MagicMock()
    monkeypatch.setattr(sfa_indexer_store, "_store_indexer_key_scale", kernel)
    empty = torch.empty(0, dtype=torch.int8)
    sfa_indexer_store.store_indexer_key_scale(
        empty.view(0, 128),
        empty.view(0).to(torch.float16),
        empty.to(torch.int64),
        empty,
        empty,
    )
    assert not kernel.mock_calls
