# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch_npu
from vllm.config import KVTransferConfig
from vllm.v1.core.kv_cache_planning import _max_memory_usage_bytes_from_groups, _pool_bytes_per_block
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from tests.ut.core.test_hisparse_admission import _cache_configs
from tests.ut.core.test_kv_cache_config_builder import builder_inputs
from tests.ut.models.test_glm54_cache_config import make_builder
from tests.ut.models.test_glm54_model import attention_update as cpu_attention_update
from tests.ut.models.test_glm54_model import config
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse.binding import _bind_packed_window_views, align_hisparse_indexer_specs
from vllm_ascend.hisparse.layout import get_hisparse_layout
from vllm_ascend.models.glm54 import hisparse as sparse
from vllm_ascend.models.glm54 import loop
from vllm_ascend.models.glm54.attention import Glm54HiSparseImpl
from vllm_ascend.models.glm54.cache_config import Glm54WindowLayerConfig
from vllm_ascend.models.glm54.config import GlmLoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.hisparse import two_bank_mla_hisparse


@pytest.mark.parametrize("reuse", [False, True], ids=["ordinary", "loop"])
def test_hisparse_prolog_releases_native_projections(reuse, monkeypatch):
    from vllm_ascend.attention import sfa_v1
    from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod

    monkeypatch.setattr(sfa_v1.torch_npu, "npu_format_cast", lambda tensor, fmt: tensor)
    monkeypatch.setattr(torch.npu, "empty_cache", lambda: None)
    cls = Glm54HiSparseImpl if reuse else AscendHiSparseImpl
    impl = cls.__new__(cls)
    if reuse:
        impl.has_kv_reuse_cache = True
    impl.is_kv_consumer = impl.enable_sparse_sfa_c8 = impl.use_rope = True
    impl.rl_weight_update_enabled = False
    impl.c8_cache_dtype = torch.int8
    impl._quant_type = AscendW8A8DynamicLinearMethod
    impl.q_lora_rank = 4
    impl.qk_rope_head_dim = 64
    # Exercise projection release independently of the installed FlashInfer kernels.
    monkeypatch.setattr(impl, "_resolve_glm_prefill_prolog", lambda: None)
    impl.fused_qkv_a_proj = NS(weight=torch.ones(8, 8, dtype=torch.int8), weight_scale=torch.ones(8))
    impl.q_proj = NS(weight=torch.ones(4, 8, dtype=torch.int8), weight_scale=torch.ones(8))

    impl._process_weights_for_fused_prolog_v3()

    assert impl.fused_qkv_a_proj.weight.shape == (0,)
    assert impl.q_proj.weight.shape == (0,)


@pytest.mark.parametrize("mapped", [False, True])
def test_decode_selection_is_local_to_reusing_glm54_layers(monkeypatch, mapped):
    cache, indices = torch.empty(1), torch.zeros(1, dtype=torch.int32)
    lengths = (torch.tensor([1]), torch.tensor([128]))
    overlap = (Mock(), Mock()) if mapped else None
    attention = Mock()
    monkeypatch.setattr(AscendHiSparseImpl, "_c8_physical_attention", attention)
    impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl._attention_physical(None, None, cache, indices, lengths=lengths)
    assert impl._loop_decode_kv is None
    impl.has_kv_reuse_cache = True
    kwargs = dict(indices_are_mapped=mapped, lengths=lengths, overlap_inputs=overlap)
    assert impl._attention_physical(None, None, cache, indices, **kwargs) is attention.return_value
    attention.assert_called_with(None, None, cache, indices, **kwargs)
    # Staged prefill in the same batch must not replace the decode selection.
    impl._attention_physical(None, None, torch.empty(2), indices + 1)
    assert impl._loop_decode_kv == (cache, indices, mapped)
    monkeypatch.setattr(AscendHiSparseImpl, "forward", lambda self, *args: self._loop_decode_kv)
    assert impl.forward("main", None, None, None) is None


def test_hisparse_anchor_retains_loop_topk():
    impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
    impl.use_index_cache = False
    impl.retain_loop_topk()
    assert impl.use_index_cache


def test_nested_config_exposes_text_topk_for_core_hisparse():
    value = GlmLoopConfig(text_config={"index_topk": 2048}, index_topk=128)
    assert value.index_topk == value.text_config.index_topk == 2048
    restored = GlmLoopConfig(**value.to_dict())
    assert restored.index_topk == restored.text_config.index_topk == 2048
    assert GlmLoopConfig().index_topk == 2048


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("stride", [1, 3])
def test_window_alias_preserves_offset_and_neighbor_bytes(dtype, stride):
    block, width, pages, offset = 128, 656, 3, 256
    page = block * width
    raw = torch.full((offset + pages * stride * page,), 37, dtype=torch.uint8)
    original = raw.clone()
    cache = raw.view(dtype).as_strided((pages, 1, block, width), (stride * page, page, width, 1), offset)
    spec = AscendMLAAttentionSpec(
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=block,
        num_kv_heads=1,
        head_size=width,
        dtype=dtype,
        cache_sparse_sfa_c8=True,
    )
    layer = NS(impl=loop.HiSparseLoopAttentionImpl(NS(impl=NS()), 128))
    caches = {"window": cache, "other": cache}
    _bind_packed_window_views(
        NS(
            kv_cache_groups=[
                NS(
                    host_resident=False,
                    manager_cls=SlidingWindowManager,
                    layer_names=["window", "other"],
                    kv_cache_specs={"window": spec, "other": spec},
                )
            ]
        ),
        caches,
        {"window": layer, "other": NS(impl=NS())},
    )
    assert caches["other"] is cache
    (alias,) = caches["window"]
    assert alias.data_ptr() == cache.data_ptr()
    assert layer.impl.block_stride == layer.hisparse_block_stride == stride
    alias.view(torch.uint8)[stride, 7, 0].fill_(9)
    original[offset + stride * page + 7 * width : offset + stride * page + 8 * width] = 9
    torch.testing.assert_close(raw, original, atol=0, rtol=0)


@pytest.mark.parametrize("padding", [0, 384])
def test_hisparse_mxfp8_indexer_writes_four_scale_bytes_per_key(monkeypatch, padding):
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
    from vllm_ascend.hisparse.binding import _quantized_indexer_views
    from vllm_ascend.models.glm54.attention import Glm54HiSparseIndexerBackend
    from vllm_ascend.ops.triton import sfa_indexer_store

    source = AscendSFAIndexerCacheSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
    )
    monkeypatch.setattr(AscendSFAIndexerBackend, "_build_cache_spec", lambda self, spec, cfg: spec)
    backend = Glm54HiSparseIndexerBackend.__new__(Glm54HiSparseIndexerBackend)
    backend.head_dim = 128
    backend.enable_sparse_li_c8 = False
    cfg = NS(attention_config=NS(indexer_kv_dtype="mxfp8"))
    spec = backend._build_cache_spec(source, cfg)
    spec = align_hisparse_indexer_specs({"indexer": spec})["indexer"]
    assert spec.cache_sparse_li_c8 and spec.state_content_size_bytes == 132

    # Leave a guard before the first page and between pages to catch incorrect offsets or strides.
    pitch = 128 * 132 + padding
    slab = torch.full((128 + 2 * pitch,), 83, dtype=torch.uint8)
    cache = slab[128:].view(spec.dtype).as_strided((2, 1, 128, 132), (pitch, 128 * 132, 132, 1))
    key, scale = _quantized_indexer_views(cache, spec)
    assert scale.shape == (2, 128, 1, 4) and scale.dtype == torch.float8_e8m0fnu
    backend.k_cache = NS(kv_cache=(key, scale))

    def store(values, words, slots, keys, scales, *, block_size, key_block_stride, scale_block_stride):
        assert words.dtype == scales.dtype == torch.int32
        assert key_block_stride == pitch and scale_block_stride * 4 == pitch
        for row, slot in enumerate(slots.tolist()):
            page, token = divmod(slot, block_size)
            keys[page, token, 0].copy_(values[row])
            scales[page, token, 0, 0] = words[row]

    monkeypatch.setattr(sfa_indexer_store, "store_indexer_key_scale", store)
    values = torch.arange(256, dtype=torch.uint8).reshape(2, 128)
    exponents = torch.tensor([[0, 1, 254, 255], [129, 141, 5, 6]], dtype=torch.uint8)
    slots = torch.tensor([127, 128])
    expected = slab.clone()
    for row, (page, token) in enumerate(((0, 127), (1, 0))):
        start = 128 + page * pitch
        k = start + token * 128
        s = start + 128 * 128 + token * 4
        expected[k : k + 128] = values[row]
        expected[s : s + 4] = exponents[row]

    scales = exponents.view(torch.float8_e8m0fnu).reshape(2, 2, 2)
    backend.write_cache(values.view(torch.float8_e4m3fn), scales, slots)
    assert torch.equal(slab, expected)
    with pytest.raises(ValueError, match="MXFP8"):
        backend.write_cache(values.view(torch.float8_e4m3fn), scales[:, 0], slots)


def test_hisparse_preserves_glm54_indexer_math(monkeypatch):
    from vllm_ascend.attention import indexer
    from vllm_ascend.ops.mla import IndexerWrapper

    value = config()
    value.attention_config = NS(hisparse_config=NS())
    value.parallel_config = NS(prefill_context_parallel_size=1, pcp_shard_decode_requests=False)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: value)
    monkeypatch.setattr(indexer, "get_current_vllm_config", lambda: value)
    monkeypatch.setattr(indexer, "enable_sfa_dcp_sharded_indexer", lambda: False)
    monkeypatch.setattr(
        indexer,
        "get_ascend_config",
        lambda: Mock(is_sparse_li_c8_layer=lambda _: False, is_sparse_li_c4_layer=lambda _: False),
    )
    monkeypatch.setattr(indexer.AscendSFAIndexerBackend, "_build_cache_spec", lambda *_: None)
    monkeypatch.setattr(indexer, "AscendSFAIndexerCache", lambda source, *args, **kwargs: source)
    value.quant_config = None
    value.attention_config.indexer_kv_dtype = "auto"
    source = Mock(config=NS(index_rope_dim=64), head_dim=128)
    source.k_cache.get_attn_backend.return_value = indexer.AscendHiSparseIndexerBackend
    sfa, backend = value.model_config.hf_config.get_ascend_mla_backends()
    assert sfa.is_mla()
    assert sfa.get_impl_cls() is Glm54HiSparseImpl
    impl = IndexerWrapper(source, 64, backend).impl
    assert isinstance(impl, indexer.AscendHiSparseIndexerBackend)
    assert (impl.is_rope_neox_style, impl.use_torch_npu_lightning_indexer) == (False, True)


@pytest.mark.parametrize("padded", [False, True])
def test_mixed_second_pass_reuses_decode_selection_and_restages_only_prefill(monkeypatch, padded):
    monkeypatch.setattr(torch_npu, "npu_attention_update", cpu_attention_update, raising=False)
    q = torch.zeros(3, 2, 512, dtype=torch.bfloat16)
    qr = torch.zeros(3, 2, 64, dtype=torch.bfloat16)

    def stats(query, value):
        return torch.full_like(query, value), torch.zeros(1, query.shape[0], 2), torch.ones(1, query.shape[0], 2)

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", Mock(return_value=stats(q, 4)))
    host = torch.zeros(2, 128, 656, dtype=torch.int8)
    hot = host.clone()
    staged = host.clone()
    # A padding sentinel of -1 becomes -2 after removing the decode request.
    req_ids = torch.tensor([0, -2 if padded else 0], dtype=torch.int32)
    group = NS(
        physical_kv_cache=Mock(return_value=hot),
        stage_prefill_rows=Mock(return_value=(staged, torch.tensor([[1, 0]]), req_ids)),
    )
    cache = NS(runtime=NS(host_cache=host), swap_in=Mock(side_effect=AssertionError("second swap")))
    physical_calls = []

    def physical(query, rope, bank, indices, **kwargs):
        physical_calls.append((bank, indices.clone(), kwargs))
        return stats(query, 2 if bank is hot else 6)

    impl = NS(hisparse_cache=cache, index_group=group, index_group_index=1, _c8_physical_attention=physical)
    impl._stage_prefill_pages = Glm54HiSparseImpl._stage_prefill_pages.__get__(impl)
    impl._stage_prefill_topk = Glm54HiSparseImpl._stage_prefill_topk.__get__(impl)
    metadata = NS(
        num_decode_tokens=1,
        num_prefills=1,
        block_size=128,
        prefill=NS(host_staging_plan=NS(block_size=128)),
        prefill_valid_token_mask=torch.tensor([[True], [True], [False]]) if padded else None,
    )
    saved = torch.tensor([[4, 8, -1]], dtype=torch.int32)
    selected = torch.tensor([[1, 2, -1], [0, 128, -1], [0, 129, -1]], dtype=torch.int32)
    result = two_bank_mla_hisparse(
        q,
        qr,
        (),
        (host,),
        selected,
        None,
        torch.tensor([0, 1, 3]),
        torch.tensor([9, 130]),
        3,
        1,
        torch.tensor([[0, 1], [1, 0]]),
        quant_block_size=128,
        sfa_impl=impl,
        metadata=metadata,
        physical_selection=(hot, saved, True),
    )
    local = DeviceOperator.execute_sparse_flash_attention_process.call_args.args[4]
    assert local[:, 0, :3].tolist() == [[6, 7, 8], [126, 127, 128], [127, 128, 129]]
    assert (local[:, 0, 3:] == -1).all()
    torch.testing.assert_close(result[0], torch.full_like(result[0], 3))
    torch.testing.assert_close(result[1:], torch.full_like(result[1:], 5))
    torch.testing.assert_close(physical_calls[0][1], saved)
    assert physical_calls[0][2]["indices_are_mapped"] is True
    assert all(call[2]["return_lse"] for call in physical_calls)
    last = [-1, -1, -1] if padded else [128, 1, -1]
    torch.testing.assert_close(physical_calls[1][1], torch.tensor([[128, 0, -1], last], dtype=torch.int32))
    cache.swap_in.assert_not_called()
    group.stage_prefill_rows.assert_called_once()
    args = group.stage_prefill_rows.call_args.args
    assert args[0] == 1 and args[2] is metadata
    assert args[1].data_ptr() == host.data_ptr()


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("indexer", [False, True])
def test_hisparse_first_build_defers_mrope(monkeypatch, dtype, indexer):
    from tests.ut.attention.test_indexer import _make_common_metadata
    from vllm_ascend.attention import sfa_hisparse, sfa_v1
    from vllm_ascend.ops import rotary_embedding

    value = config()
    text = value.model_config.hf_config
    text.rope_parameters = {"mrope_section": [8, 12, 12]}
    value.model_config.hf_text_config = text
    value.model_config.get_head_size = lambda: 576
    value.model_config.max_model_len = 512
    value.parallel_config.pcp_shard_decode_requests = False
    value.attention_config = NS(hisparse_config=NS())
    value.scheduler_config = NS(max_num_seqs=4, max_num_batched_tokens=16)
    value.compilation_config.static_forward_context = {"layer": NS(qk_rope_head_dim=64)}
    value.compilation_config.max_cudagraph_capture_size = 0
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: value)
    monkeypatch.setattr(sfa_v1, "get_current_vllm_config", lambda: value)
    monkeypatch.setattr(sfa_v1, "AttentionMaskBuilder", MagicMock())
    monkeypatch.setattr(sfa_hisparse, "_TRITON_SCATTER_MIN_REPRESENTATIVES", Mock())
    monkeypatch.setattr(sfa_hisparse, "compute_token_to_req_indices", Mock(return_value=torch.tensor([0, 0, 1, 1])))
    monkeypatch.setattr(sfa_hisparse, "build_hisparse_prefill_staging_plan", Mock())
    monkeypatch.setattr("vllm_ascend.attention.indexer.get_ascend_config", MagicMock())
    monkeypatch.setattr(DeviceOperator, "get_indexer_metadata_config", lambda *_: None)
    for name in ("_cos_cache", "_sin_cache", "_cos_sin_flat"):
        monkeypatch.setattr(rotary_embedding, name, None)
    for name in ("_cos_mla", "_sin_mla"):
        monkeypatch.setattr(rotary_embedding, name, torch.empty(16, 1, 1, 64))
    backend = text.get_ascend_mla_backends()[int(indexer)]
    spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=128 if indexer else 656, dtype=dtype)
    builder = backend.get_builder_cls()(spec, ["layer"], value, torch.device("cpu"))
    result = builder.build(0, _make_common_metadata())
    assert not builder.use_rope
    assert result.cos.shape[0] == 4


def test_local_hisparse_connector_before_core_infers_config():
    value = config()
    value.cache_config.cache_dtype = "int8"
    value.attention_config = NS(hisparse_config=None)
    value.cache_config.enable_prefix_caching = True
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 8}
    )
    validate_glm54_config(value)
    value.kv_transfer_config.kv_role = "kv_producer"
    with pytest.raises(ValueError):
        validate_glm54_config(value)


@pytest.mark.parametrize("connector", ["OffloadingConnector", "MooncakeStoreConnector"])
def test_hisparse_manual_connectors_do_not_trigger_auto_budget_check(connector):
    value = config()
    value.cache_config.cache_dtype = "int8"
    value.cache_config.enable_prefix_caching = True
    value.attention_config = NS(hisparse_config=NS(auto_total_host_mem_gib=None))
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"},
                {"kv_connector": connector, "kv_role": "kv_both"},
            ]
        },
    )
    validate_glm54_config(value)


def test_hisparse_auto_budget_only_offloads_indexer_with_prefix_caching():
    value = config()
    value.cache_config.cache_dtype = "fp8"
    value.attention_config = NS(hisparse_config=NS(auto_total_host_mem_gib=8))
    value.cache_config.enable_prefix_caching = False
    validate_glm54_config(value)
    value.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="auto_total_host_mem_gib"):
        validate_glm54_config(value)


def test_hisparse_configuration_retains_transfer_boundary():
    value = config()
    value.cache_config.cache_dtype = "fp8"
    value.attention_config = NS(hisparse_config=NS())
    value.kv_transfer_config = KVTransferConfig(kv_connector="HiSparseConnector", kv_role="kv_both")
    validate_glm54_config(value)
    value.kv_transfer_config.kv_connector = "MultiConnector"
    with pytest.raises(ValueError, match="local HiSparse"):
        validate_glm54_config(value)


def test_hisparse_window_config_keeps_whole_page_alignment():
    source_impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
    source_impl.c8_cache_dtype = torch.int8
    source_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.int8,
        cache_dtype_str="int8",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cache_sparse_sfa_c8=True,
        block_stride_alignment=16 * 656,
    )
    source = NS(impl=source_impl, layer_name="main", get_kv_cache_spec=lambda _: source_spec)
    layer = loop.LoopKVCache.__new__(loop.LoopKVCache)
    torch.nn.Module.__init__(layer)
    layer.impl = loop.HiSparseLoopAttentionImpl(source, 128)
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 64
    window = layer.get_kv_cache_config(NS(parallel_config=NS(decode_context_parallel_size=1)))
    assert window.spec.get_block_stride_alignment() == 128 * 656
    assert window.spec.uses_packed_sfa_main_cache
    assert not window.spec.dcp_sharded


def test_hisparse_planner_keeps_source_hot_and_window_owners():
    value, original = _cache_configs(pool_connector=None, block_size=128)
    value.model_config.hf_config.model_type = "glm_loop_text"
    specs = {}
    for group in original.kv_cache_groups:
        if group.host_resident or group.role == "hisparse_indexer":
            specs.update(group.kv_cache_specs)
    specs["window"] = AscendMLAAttentionSpec(
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.int8,
        cache_sparse_sfa_c8=True,
        block_stride_alignment=128 * 656,
    )
    builder = make_builder(value)
    layers = builder_inputs(specs)
    for name, spec in specs.items():
        if name.endswith("window"):
            layers[name] = SlidingWindowManager.layer_config(spec, sliding_window=128)
    groups = builder.get_kv_cache_groups(value, layers)
    expected = {name for group in original.kv_cache_groups for name in group.layer_names} | {"window"}
    assert expected == {name for group in groups for name in group.layer_names}
    window = next(group for group in groups if "window" in group.layer_names)
    assert not window.host_resident
    assert window.kv_cache_specs["window"].uses_packed_sfa_main_cache
    result = builder.get_kv_cache_config_from_groups(value, groups, num_blocks=14)
    assert any(t.host_resident for t in result.kv_cache_tensors)
    window_tensor = next(t for t in result.kv_cache_tensors if "window" in t.layers)
    assert not window_tensor.host_resident
    assert window_tensor.block_stride % (128 * 656) == 0


@pytest.mark.parametrize(
    "dtype,manager_size,stride_pages,other_blocks",
    [(torch.int8, 1920, 65, 12), (torch.float8_e4m3fn, 896, 33, 16)],
)
def test_window_device_budget_against_independent_hisparse_plan(dtype, manager_size, stride_pages, other_blocks):
    value, _ = _cache_configs(pool_connector=None, block_size=128)
    value.model_config.hf_config.model_type = "glm_loop_text"
    value.model_config.max_model_len = 1 << 20
    value.kv_transfer_config.kv_connector_extra_config["host_pool_gib"] = 64
    value.cache_config.kv_cache_layout = value.cache_config.get_resolved_kv_cache_layout()
    value.scheduler_config.max_num_batched_tokens = 256
    value.parallel_config.prefill_context_parallel_size = 1
    value.speculative_config = None
    leaders = {0, 1, *range(2, 78, 4)}
    specs = {
        f"layers.{layer}.main": MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=656,
            dtype=dtype,
            is_index_group_leader=layer in leaders,
            cache_role=SparseCacheRole.SPARSE,
        )
        for layer in range(78)
    }
    specs.update(
        {
            f"layers.{layer}.indexer": AscendSFAIndexerCacheSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=dtype,
                scale_dim=1,
                scale_dtype=torch.float16 if dtype == torch.int8 else torch.float32,
                cache_sparse_li_c8=True,
                cache_role=SparseCacheRole.INDEXER,
            )
            for layer in sorted(leaders)
        }
    )
    specs.update(
        {
            f"layers.{layer}.window": AscendMLAAttentionSpec(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_size=128,
                num_kv_heads=1,
                head_size=656,
                dtype=dtype,
                cache_sparse_sfa_c8=True,
                block_stride_alignment=128 * 656,
            )
            for layer in range(26, 54)
        }
    )
    builder = make_builder(value)

    def plan(inputs):
        aligned = align_hisparse_indexer_specs(inputs, packed_row_bytes=656)
        layers = builder_inputs(aligned)
        for name, spec in inputs.items():
            if name.endswith(".window"):
                layers[name] = Glm54WindowLayerConfig(
                    spec=spec,
                    manager_config=SlidingWindowManager.config(sliding_window=128),
                    source_layer_name=name.removesuffix(".window") + ".main",
                )
        layout = get_hisparse_layout(aligned.values(), layers)
        final = layout.finalize_specs(value, aligned)
        return builder.get_kv_cache_groups(
            value, {name: replace(layer, spec=final[name]) for name, layer in layers.items()}
        )

    others = plan({name: spec for name, spec in specs.items() if not name.endswith(".window")})
    groups = plan(specs)
    windows = [group for group in groups if group.manager_cls is SlidingWindowManager]
    names = [name for group in windows for name in group.layer_names]
    assert len(names) == len(set(names)) == 28
    assert set(names) == {name for name in specs if name.endswith(".window")}
    assert all(
        not group.host_resident and all(spec.uses_packed_sfa_main_cache for spec in group.kv_cache_specs.values())
        for group in windows
    )
    # Isolate alignment overhead within the same grouping. Removing an already
    # planned window cannot measure the cost of changing the grouping itself.
    same_grouping = [group for group in groups if group.manager_cls is not SlidingWindowManager]
    stride = _pool_bytes_per_block(value, groups)
    assert stride <= 2 * _pool_bytes_per_block(value, same_grouping)

    # Without windows this fixture keeps native Indexer pages. With windows,
    # the pool stride grows but each Indexer block covers more tokens.
    base_stride = _pool_bytes_per_block(value, others)
    base_bytes = _max_memory_usage_bytes_from_groups(builder, value, others)
    window_bytes = _max_memory_usage_bytes_from_groups(builder, value, groups)
    indexer = next(group for group in groups if "layers.0.indexer" in group.layer_names)
    assert base_stride == 356_864
    assert base_bytes == base_stride * (value.model_config.max_model_len // 128 + 80)
    assert indexer.block_size == manager_size
    assert stride == stride_pages * 128 * 656
    indexer_blocks = (value.model_config.max_model_len + manager_size - 1) // manager_size
    assert window_bytes == stride * (indexer_blocks + other_blocks)
    assert window_bytes < 28 * 128 * 656 * (value.model_config.max_model_len // 128 + 16)
    cache = builder.get_kv_cache_config_from_groups(value, groups, num_blocks=14)
    tensors = [tensor for tensor in cache.kv_cache_tensors if set(tensor.layers) & set(names)]
    assert sum(len(tensor.layers) for tensor in tensors) == 28
    assert all(not tensor.host_resident and tensor.block_stride % (128 * 656) == 0 for tensor in tensors)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("preprocess", [PreprocessType.NATIVE, PreprocessType.PROLOG_V3])
def test_window_forward_uses_scaled_local_slots_and_saved_selection(monkeypatch, dtype, preprocess):
    q = torch.ones(2, 1, 512, dtype=torch.bfloat16)
    rope = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    indices = torch.tensor([[1], [0]], dtype=torch.int32)
    impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
    impl.preprocess_type = preprocess
    impl.c8_cache_dtype, impl.scale, impl.sfa_qsfa_tile_size = dtype, 0.0625, 128
    impl.hisparse_cache = Mock()
    for name in (
        "fused_qkv_a_proj",
        "_q_proj_and_k_up_proj",
        "rope_single",
        "_v_up_proj",
        "_finalize_o_proj",
        "_get_indexcache_topk_indices",
        "_prefetch_o_proj_in_preprocess",
        "_prefetch_o_proj_before_attention",
    ):
        setattr(impl, name, Mock())
    impl.q_lora_rank, impl.kv_lora_rank, impl.qk_rope_head_dim = 512, 512, 64
    impl.fused_qkv_a_proj.return_value = (torch.cat((q, q, rope), dim=-1).squeeze(1),)
    impl.q_a_layernorm = torch.nn.Identity()
    impl._q_proj_and_k_up_proj.return_value = (q, rope)
    impl.rope_single.return_value = rope
    impl._v_up_proj.side_effect = lambda result: result.squeeze(1)
    impl._finalize_o_proj.side_effect = lambda value, out: out.copy_(value)
    impl._get_indexcache_topk_indices.return_value = indices.unsqueeze(1)
    layer = loop.HiSparseLoopAttentionImpl(NS(impl=impl, layer_name="source", kv_cache=()), 128)
    layer.block_stride = 3
    metadata = NS(
        cos=rope,
        sin=rope,
        query_start_loc=torch.tensor([0, 1, 2]),
        seq_lens=torch.tensor([2, 1]),
        block_table=None,
        num_decode_tokens=2,
        num_decodes=2,
        pcp_partitioned=False,
    )
    context = NS(attn_metadata={"source": metadata}, additional_kwargs={})
    monkeypatch.setattr(loop, "get_forward_context", lambda: context)
    local = NS(
        num_actual_tokens=2,
        cum_query_lens=torch.tensor([1, 2]),
        slot_mapping=torch.tensor([129, -1]),
        block_table=torch.tensor([[1], [0]]),
    )
    cache = (torch.zeros(4, 128, 1, 656, dtype=dtype),)
    parts = (rope, torch.zeros(2, 512, dtype=dtype), torch.ones(2, 4))
    prolog = Mock(return_value=(None, q, rope, None))
    monkeypatch.setattr(AscendSFAImpl, "_sfa_preprocess_prolog_v3", prolog)
    monkeypatch.setattr(AscendSFAImpl, "_exec_kv_local", Mock(return_value=parts))
    store = Mock()
    monkeypatch.setattr(AscendSFAImpl, "_store_packed_kv_cache", store)
    scatter = Mock()
    monkeypatch.setattr(cache_ops, "scatter_packed_kv", scatter)
    attention = Mock(return_value=q)
    impl._loop_decode_kv = (cache[0].squeeze(2), indices, True)
    if dtype == torch.int8:
        monkeypatch.setattr(sparse, "two_bank_mla_hisparse", attention)
    else:
        monkeypatch.setattr(sparse, "two_bank_mla", attention)
    output = torch.empty(3, 512, dtype=q.dtype)
    layer.forward("window", q.squeeze(1), cache, local, output)
    if preprocess == PreprocessType.PROLOG_V3:
        prolog.assert_called_once()
        args, kwargs = prolog.call_args
        owner, _, target, _, _, slots = args
        assert owner is impl and target is cache
        assert kwargs["attn_metadata"] is local and kwargs["use_indexer"] is False
        impl.fused_qkv_a_proj.assert_not_called()
        store.assert_not_called()
        scatter.assert_not_called()
    else:
        prolog.assert_not_called()
        assert scatter.call_args.args[2].data_ptr() == cache[0].data_ptr()
        slots = scatter.call_args.args[3]
    if dtype == torch.int8:
        assert attention.call_args.kwargs["physical_selection"][1] is indices
        torch.testing.assert_close(attention.call_args.kwargs["local_block_table"], local.block_table * 3)
    else:
        assert impl._loop_decode_kv[1] is indices
    torch.testing.assert_close(slots, torch.tensor([385, -1]))
    torch.testing.assert_close(output[:2], q.squeeze(1))
    assert not output[2].any()
    impl.hisparse_cache.swap_in.assert_not_called()
    impl.hisparse_cache.resolve_residency.assert_not_called()
