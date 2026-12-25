# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch_npu
from vllm.config import KVTransferConfig
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from tests.ut.core.test_hisparse_admission import _cache_configs
from tests.ut.core.test_kv_cache_config_builder import builder_inputs
from tests.ut.models.test_glm54_cache_config import make_builder
from tests.ut.models.test_glm54_model import attention_update as cpu_attention_update
from tests.ut.models.test_glm54_model import config
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.binding import _bind_glm54_window_views
from vllm_ascend.models.glm54 import hisparse as sparse
from vllm_ascend.models.glm54.config import GlmLoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.hisparse import two_bank_mla_hisparse


def test_hisparse_anchor_retains_loop_topk():
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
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
    layer = NS(impl=NS())
    caches = {"window": cache}
    _bind_glm54_window_views(
        NS(
            kv_cache_groups=[
                NS(
                    host_resident=False,
                    manager_cls=SlidingWindowManager,
                    layer_names=["window"],
                    kv_cache_specs={"window": spec},
                )
            ]
        ),
        caches,
        {"window": layer},
    )
    (alias,) = caches["window"]
    assert alias.data_ptr() == cache.data_ptr()
    assert layer.impl.block_stride == layer.hisparse_block_stride == stride
    alias.view(torch.uint8)[stride, 7, 0].fill_(9)
    original[offset + stride * page + 7 * width : offset + stride * page + 8 * width] = 9
    torch.testing.assert_close(raw, original, atol=0, rtol=0)


def test_hisparse_selects_platform_backends(monkeypatch):
    value = config()
    value.attention_config = NS(hisparse_config=NS())
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: value)
    assert value.model_config.hf_config.get_ascend_mla_backends() == (None, None)


def test_mixed_second_pass_reuses_decode_selection_and_restages_only_prefill(monkeypatch):
    monkeypatch.setattr(torch_npu, "npu_attention_update", cpu_attention_update, raising=False)
    q = torch.zeros(3, 2, 512, dtype=torch.bfloat16)
    qr = torch.zeros(3, 2, 64, dtype=torch.bfloat16)

    def stats(query, value):
        return torch.full_like(query, value), torch.zeros(1, query.shape[0], 2), torch.ones(1, query.shape[0], 2)

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", Mock(return_value=stats(q, 4)))
    host = torch.zeros(2, 128, 656, dtype=torch.int8)
    hot = host.clone()
    staged = host.clone()
    group = NS(
        physical_kv_cache=Mock(return_value=hot),
        stage_prefill_rows=Mock(return_value=(staged, torch.tensor([[1, 0]]), torch.tensor([0, 0]))),
    )
    cache = NS(runtime=NS(host_cache=host), swap_in=Mock(side_effect=AssertionError("second swap")))
    physical_calls = []

    def physical(query, rope, bank, indices, **kwargs):
        physical_calls.append((bank, indices.clone(), kwargs))
        return stats(query, 2 if bank is hot else 6)

    impl = NS(hisparse_cache=cache, index_group=group, index_group_index=1, _c8_physical_attention=physical)
    impl._stage_prefill_topk = AscendHiSparseImpl._stage_prefill_topk.__get__(impl)
    metadata = NS(
        num_decode_tokens=1,
        num_prefills=1,
        block_size=128,
        prefill=NS(host_staging_plan=NS(block_size=128)),
        prefill_valid_token_mask=None,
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
        physical_selection=(saved, True),
    )
    torch.testing.assert_close(result[0], torch.full_like(result[0], 3))
    torch.testing.assert_close(result[1:], torch.full_like(result[1:], 5))
    torch.testing.assert_close(physical_calls[0][1], saved)
    assert physical_calls[0][2]["indices_are_mapped"] is True
    assert all(call[2]["return_lse"] for call in physical_calls)
    torch.testing.assert_close(physical_calls[1][1], torch.tensor([[128, 0, -1], [128, 1, -1]], dtype=torch.int32))
    cache.swap_in.assert_not_called()
    group.stage_prefill_rows.assert_called_once()
    args = group.stage_prefill_rows.call_args.args
    assert args[0] == 1 and args[2] is metadata
    assert args[1].data_ptr() == host.data_ptr()


def test_hisparse_configuration_retains_transfer_boundary():
    value = config()
    value.cache_config.cache_dtype = "fp8"
    value.attention_config = NS(hisparse_config=NS())
    value.kv_transfer_config = KVTransferConfig(kv_connector="HiSparseConnector", kv_role="kv_both")
    validate_glm54_config(value)
    value.kv_transfer_config.kv_connector = "MultiConnector"
    with pytest.raises(ValueError, match="local HiSparse"):
        validate_glm54_config(value)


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


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_window_layers_do_not_inflate_shared_hisparse_pages(dtype):
    value, _ = _cache_configs(pool_connector=None, block_size=128)
    value.model_config.hf_config.model_type = "glm_loop_text"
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
            f"layers.{layer}.indexer": MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=130,
                dtype=torch.int8,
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
    layers = builder_inputs(specs)
    for name, spec in specs.items():
        if name.endswith("window"):
            layers[name] = SlidingWindowManager.layer_config(spec, sliding_window=128)
    groups = builder.get_kv_cache_groups(value, layers)
    windows = [group for group in groups if group.manager_cls is SlidingWindowManager]
    others = [group for group in groups if group.manager_cls is not SlidingWindowManager]
    names = [name for group in windows for name in group.layer_names]
    assert len(names) == len(set(names)) == 28
    assert set(names) == {name for name in specs if name.endswith(".window")}
    assert all(
        not group.host_resident and all(spec.uses_packed_sfa_main_cache for spec in group.kv_cache_specs.values())
        for group in windows
    )
    # Window pages may add alignment, but must not multiply the page width
    # of the full-length Indexer or the existing Resident/Hot groups.
    assert _pool_bytes_per_block(value, groups) <= 2 * _pool_bytes_per_block(value, others)
    cache = builder.get_kv_cache_config_from_groups(value, groups, num_blocks=14)
    tensors = [tensor for tensor in cache.kv_cache_tensors if set(tensor.layers) & set(names)]
    assert sum(len(tensor.layers) for tensor in tensors) == 28
    assert all(not tensor.host_resident and tensor.block_stride % (128 * 656) == 0 for tensor in tensors)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_window_forward_uses_scaled_local_slots_and_saved_selection(monkeypatch, dtype):
    q = torch.ones(2, 1, 512, dtype=torch.bfloat16)
    rope = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    indices = torch.tensor([[1], [0]], dtype=torch.int32)
    impl = Mock(c8_cache_dtype=dtype, scale=0.0625, sfa_qsfa_tile_size=128)
    impl.q_lora_rank, impl.kv_lora_rank, impl.qk_rope_head_dim = 512, 512, 64
    impl.fused_qkv_a_proj.return_value = (torch.cat((q, q, rope), dim=-1).squeeze(1),)
    impl.q_a_layernorm = torch.nn.Identity()
    impl._project_native_qkv = AscendHiSparseImpl._project_native_qkv.__get__(impl)
    impl._q_proj_and_k_up_proj.return_value = (q, rope)
    impl.rope_single.return_value = rope
    impl._v_up_proj.side_effect = lambda result: result.squeeze(1)
    impl._finalize_o_proj.side_effect = lambda value, out: out.copy_(value)
    impl._get_indexcache_topk_indices.return_value = indices.unsqueeze(1)
    layer = sparse.HiSparseLoopAttentionImpl(NS(impl=impl, layer_name="source", kv_cache=()), 128)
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
    monkeypatch.setattr(sparse, "get_forward_context", lambda: context)
    local = NS(
        num_actual_tokens=2,
        cum_query_lens=torch.tensor([1, 2]),
        slot_mapping=torch.tensor([129, -1]),
        block_table=torch.tensor([[1], [0]]),
    )
    cache = (torch.zeros(4, 128, 1, 656, dtype=dtype),)
    parts = (rope, torch.zeros(2, 512, dtype=dtype), torch.ones(2, 4))
    monkeypatch.setattr(sparse.AscendSFAImpl, "_exec_kv_local", Mock(return_value=parts))
    store = Mock()
    monkeypatch.setattr(sparse.AscendSFAImpl, "_store_packed_kv_cache", store)
    scatter = Mock()
    monkeypatch.setattr(sparse.cache_ops, "scatter_packed_kv", scatter)
    attention = Mock(return_value=q)
    if dtype == torch.int8:
        impl.on_hisparse_decode_selected(indices, True)
        monkeypatch.setattr(sparse, "two_bank_mla_hisparse", attention)
    else:
        impl._loop_decode_kv = (cache[0].squeeze(2), indices)
        impl.hisparse_cache.runtime.cache_ops.attention_capacity = 512
        monkeypatch.setattr(sparse, "two_bank_mla", attention)
    output = torch.empty(3, 512, dtype=q.dtype)
    layer.forward("window", q.squeeze(1), cache, local, output)
    if dtype == torch.int8:
        assert store.call_args.args[4] is cache
        slots = store.call_args.args[5]
        assert attention.call_args.kwargs["physical_selection"][0] is indices
        torch.testing.assert_close(attention.call_args.kwargs["local_block_table"], local.block_table * 3)
    else:
        assert scatter.call_args.args[2].data_ptr() == cache[0].data_ptr()
        slots = scatter.call_args.args[3]
        assert impl._loop_decode_kv[1] is indices
    torch.testing.assert_close(slots, torch.tensor([385, -1]))
    torch.testing.assert_close(output[:2], q.squeeze(1))
    assert not output[2].any()
    impl.hisparse_cache.swap_in.assert_not_called()
    impl.hisparse_cache.resolve_residency.assert_not_called()
