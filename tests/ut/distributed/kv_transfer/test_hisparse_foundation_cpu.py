# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU boundary checks using the installed Core and Ascend implementations."""

import math
import mmap
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.binding import resolve_hisparse_specs
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_config, get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention import sfa_hisparse
from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparseImpl,
    AscendHiSparseMetadataBuilder,
    finish_hisparse_kv_update,
    resident_decode_page_table,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, register_ascend_kv_cache_specs
from vllm_ascend.hisparse import cache_ops as hisparse_ops
from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.backend import AscendHiSparseBackend  # noqa: E402
from vllm_ascend.hisparse.binding import (
    _bind_indexer_views,
    align_hisparse_indexer_specs,
)
from vllm_ascend.hisparse.c8 import (
    C8_ROW_BYTES,
    c8_storage_view,
    compact_c8_indices,
    map_c8_physical_indices,
    pack_c8_components,
)
from vllm_ascend.ops.triton import sfa_indexer_store
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1 import kv_cache_spec_registry
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec
else:
    from vllm.v1.kv_cache_interface import HiSparseHotPageSpec as HiSparseHotSpec
    from vllm.v1.kv_cache_interface import HiSparsePageSpec as HiSparseResidentSpec


def test_resident_decode_pages_reorder_requests_and_mask_padding():
    block_ids = torch.tensor([[2, 7, 0], [5, 4, 0], [12, 13, -1]], dtype=torch.int32)
    states = torch.tensor([2, -1, 0], dtype=torch.int32)
    pages = resident_decode_page_table(block_ids, states, 9)

    assert pages.tolist() == [[108, 117, 0], [0, 0, 0], [18, 63, 0]]
    assert block_ids.tolist() == [[2, 7, 0], [5, 4, 0], [12, 13, -1]]


@pytest.mark.parametrize(
    ("widths", "resident", "defer"),
    [([6, 6], True, True), ([1, 1], True, False), ([5, 7], True, False), ([6, 6], False, False)],
)
def test_deferred_mirror_only_on_uniform_resident_q6(widths, resident, defer):
    from vllm_ascend.hisparse.host_mirror import HostMirrorConnector

    num_tokens = sum(widths)
    connector = Mock()
    worker = NS(_group_leaders=[("target", NS(draft_layer=False))])
    wrapper = HostMirrorConnector(connector, worker, None, None, defer_resident_decode_row_mirror=True)
    scheduler_output = NS(has_sync_kv_loads=True, kv_connector_metadata=NS(all_context_pages_resident=resident))
    input_batch = NS(
        has_prefill=False,
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
        num_scheduled_tokens=np.array(widths),
    )
    metadata = {"target": NS(num_decode_tokens=num_tokens, num_actual_tokens=num_tokens)}

    wrapper.begin_execution(True)
    wrapper.pre_forward(scheduler_output, input_batch, attn_metadata=metadata)

    extra = {"defer_decode_row_mirror": True} if defer else {}
    connector.pre_forward.assert_called_once_with(scheduler_output, input_batch, attn_metadata=metadata, **extra)


@pytest.mark.parametrize(
    ("model_type", "pool_size", "hisparse_enabled", "indexer_dtype", "pcp", "a5", "expected"),
    [
        ("glm5_next_text", 4, True, "fp8", 1, True, True),
        ("other_pooled_model", 4, True, "fp8", 1, True, True),
        ("glm5_next_text", None, True, "fp8", 1, True, False),
        ("kimi_k31", None, True, "fp8", 1, True, False),
        ("glm5_next_text", 4, False, "fp8", 1, True, False),
        ("glm5_next_text", 8, True, "fp8", 1, True, False),
        ("glm5_next_text", 4, True, "int8", 1, True, False),
        ("glm5_next_text", 4, True, "fp8", 2, True, False),
        ("glm5_next_text", 4, True, "fp8", 1, False, False),
    ],
)
def test_pooled_hisparse_scope(monkeypatch, model_type, pool_size, hisparse_enabled, indexer_dtype, pcp, a5, expected):
    from vllm_ascend import hisparse
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily

    family = DeviceAdaptorFamily.FP8_OPTIMIZED if a5 else None
    monkeypatch.setattr(hisparse, "get_current_hardware_profile", lambda: NS(device_adaptor_family=family))
    config = NS(
        model_config=NS(hf_text_config=NS(model_type=model_type, index_kpool=pool_size, qk_rope_head_dim=0)),
        attention_config=NS(hisparse_config=NS() if hisparse_enabled else None, indexer_kv_dtype=indexer_dtype),
        cache_config=NS(cache_dtype="fp8"),
        parallel_config=NS(
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
        ),
    )
    assert hisparse.supports_pooled_hisparse(config) is expected


@pytest.mark.parametrize(
    ("native_int8", "model_type", "indexer_dtype", "expected"),
    [
        (True, "glm5_next_text", "auto", True),
        (True, "glm5_next_text", "bf16", True),
        (True, "glm5_next_text", "int8", False),
        (True, "other_pooled_model", "bf16", False),
        (False, "glm5_next_text", "bf16", False),
    ],
)
def test_a3_pooled_hisparse_scope(monkeypatch, native_int8, model_type, indexer_dtype, expected):
    from vllm_ascend import hisparse
    from vllm_ascend.device.hardware_profile import HardwareCapability

    config = NS(
        model_config=NS(hf_text_config=NS(model_type=model_type, index_kpool=4, qk_rope_head_dim=0)),
        attention_config=NS(hisparse_config=NS(), indexer_kv_dtype=indexer_dtype),
        cache_config=NS(cache_dtype="int8"),
        parallel_config=NS(
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    profile = NS(supports=lambda cap: native_int8 and cap is HardwareCapability.NATIVE_INT8_SPARSE)
    monkeypatch.setattr(hisparse, "get_current_hardware_profile", lambda: profile)
    assert hisparse.supports_pooled_hisparse(config) is expected


@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.int8], ids=["a5-fp8", "a3-int8"])
@pytest.mark.parametrize(
    ("resident", "padded", "capture"),
    [(True, False, False), (False, False, False), (True, True, False), (True, False, True)],
    ids=["resident-mixed", "cold-mixed", "padded-mixed", "resident-q6-capture"],
)
def test_resident_attention_preserves_native_paged_metadata(monkeypatch, cache_dtype, resident, padded, capture):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime

    from vllm_ascend import hisparse
    from vllm_ascend.attention import sfa_hisparse
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.hisparse.flash_compat import install_flash_layer_view_bounds

    int8 = cache_dtype == torch.int8
    first_req_tokens = 6
    num_decode, num_live = (12, 12) if capture else (6, 15)
    query = torch.arange(num_live, dtype=torch.bfloat16).view(num_live, 1, 1)
    logical_topk = torch.full((num_live, 1, 2176), -1, dtype=torch.int32)
    logical_topk[:, 0, 0] = torch.arange(num_live)
    logical_topk[:, 0, 2050] = 9
    query_ends = torch.tensor([first_req_tokens, num_live], dtype=torch.int32)
    key_lengths = torch.tensor([130, 255], dtype=torch.int32)
    resident_table = torch.tensor([[1, 3, 0], [4, 3 if resident else 0, 2]], dtype=torch.int32)
    source_table = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    metadata = NS(
        num_reqs=2,
        num_decodes=2 if capture else 1,
        num_prefills=0 if capture else 1,
        num_decode_tokens=num_decode,
        num_actual_tokens=num_live,
        num_input_tokens=num_live + int(padded),
        block_size=128,
        hisparse_for_capture=capture,
        req_id_per_token=torch.tensor([0] * first_req_tokens + [1] * (num_live - first_req_tokens), dtype=torch.int32),
        query_start_loc=torch.cat((query_ends.new_zeros(1), query_ends)),
        prefill_valid_token_mask=(torch.arange(num_live + int(padded)) < query_ends[-1])[:, None],
    )
    raw = torch.empty(5 * 9 * 128 * 528, dtype=torch.int8)
    layer_runtime = object.__new__(HiSparseRuntime)
    layer_runtime.kv_dtype = cache_dtype
    layer_runtime.row_width = 528
    handle = HiSparseCacheHandle(layer_runtime)
    install_flash_layer_view_bounds(handle)
    handle.bind_cache(
        raw,
        byte_offset=0,
        block_stride=9 * 128 * 528,
        num_blocks=5,
        block_size=128,
        block_table=resident_table,
        slot_mapping=torch.empty(0, dtype=torch.int64),
    )
    view = handle.view
    calls = []
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.c8_cache_dtype = cache_dtype
    impl.qk_rope_head_dim = 0
    impl.vllm_config = NS(
        attention_config=NS(hisparse_config=NS(), indexer_kv_dtype="auto" if int8 else "fp8"),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        cache_config=NS(cache_dtype="int8" if int8 else "fp8"),
        model_config=NS(
            hf_text_config=NS(model_type="glm5_next_text", index_topk=2048, index_kpool=4, qk_rope_head_dim=0)
        ),
        parallel_config=NS(
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    impl.index_group_index = 0
    impl.index_group = NS(
        set_logical_topk_ready=lambda _: calls.append("ready"),
        physical_kv_cache=lambda _: view.cache,
    )

    def resolve(rows, *, block_table, logical_topk_indices, block_size, num_valid_rows):
        calls.append("resolve")
        assert block_table is source_table and block_size == 128
        assert rows.tolist() == [0] * num_decode
        assert num_valid_rows.tolist() == [num_live]
        torch.testing.assert_close(logical_topk_indices, logical_topk[:num_decode, 0])
        return logical_topk_indices

    impl.hisparse_cache = NS(
        view=view,
        block_table=resident_table,
        runtime=NS(
            request_state_indices=torch.tensor([1, 0], dtype=torch.int32),
            cache_ops=NS(attention_lengths=(torch.arange(num_live), torch.ones(1)), attention_capacity=1),
        ),
        all_context_pages_resident=resident,
        dummy_batch=False,
        draft_layer=False,
        source_block_table=source_table,
        swap_in=resolve,
    )
    monkeypatch.setattr(
        hisparse,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3 if int8 else AscendDeviceType.A5),
    )
    monkeypatch.setattr(sfa_hisparse, "get_forward_context", lambda: NS(cudagraph_runtime_mode=CUDAGraphMode.NONE))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)

    def paged(_self, q, q_rope, kv, indices, meta, ends, lengths, *, block_table):
        calls.append("paged")
        assert q is query and q_rope is None and meta is metadata
        assert ends is query_ends and lengths is key_lengths
        assert kv[0].data_ptr() == raw.data_ptr()
        assert kv[0].shape == (37, 128, 1, 528)
        assert block_table.tolist() == [[36, 27, 18], [9, 27, 0]]
        assert indices.shape == (num_live, 1, 2051) and indices.is_contiguous()
        torch.testing.assert_close(indices, logical_topk[:, :, :2051])
        return query + 1

    def physical(q, *args, **kwargs):
        calls.append("physical")
        torch.testing.assert_close(q, query[:num_decode])
        return q - 1

    def prefill(q, q_rope, indices, meta, ends, lengths):
        calls.append("prefill")
        assert q_rope is None and meta is metadata
        assert ends is query_ends and lengths is key_lengths
        torch.testing.assert_close(q, query[num_decode:])
        torch.testing.assert_close(indices, logical_topk[num_decode:, 0])
        return q - 2

    monkeypatch.setattr(sfa_hisparse.AscendSFAImpl, "_execute_sparse_flash_attention_process", paged)
    monkeypatch.setattr(impl, "_attention_physical", physical)
    monkeypatch.setattr(impl, "_try_c8_resident_prefill", prefill)
    actual = impl._execute_sparse_flash_attention_process(
        query, None, (view.cache,), logical_topk, metadata, query_ends, key_lengths
    )

    if resident and not padded:
        assert calls == ["ready", "paged"]
        torch.testing.assert_close(actual, query + 1)
    else:
        assert calls == ["ready", "resolve", "physical", "prefill"]
        torch.testing.assert_close(actual, torch.cat((query[:num_decode] - 1, query[num_decode:] - 2)))


@pytest.mark.parametrize(
    ("device", "rows", "num_states", "expected"),
    [
        ("a3_flash", 64, 32, "batched"),
        ("a3_flash", 65, 32, "sorted"),
        ("a3_flash", 32768, 32, "sorted"),
        ("a3_flash", 32769, 32, "direct"),
        ("a3", 65, 512, "direct"),
        ("a2", 128, 32, "direct"),
        ("a5", 128, 32, "direct"),
        ("a5", 8064, 32, "sorted"),
    ],
)
def test_written_slot_invalidation_dispatch(monkeypatch, device, rows, num_states, expected):
    a5 = device == "a5"
    monkeypatch.setattr(hisparse_ops, "is_950", lambda: a5)
    monkeypatch.setattr(hisparse_ops, "_check_tensor", Mock())
    monkeypatch.setattr(hisparse_ops, "triton", NS(cdiv=lambda size, tile: (size + tile - 1) // tile))
    monkeypatch.setattr(
        hisparse_ops,
        "torch",
        NS(int32=torch.int32, int64=torch.int64, empty=Mock(), empty_like=Mock(), sort=Mock()),
    )
    batched, sorted_search, direct = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(hisparse_ops, "invalidate_written_slots_batched", batched)
    monkeypatch.setattr(hisparse_ops, "invalidate_written_slots_sorted", sorted_search)
    monkeypatch.setattr(hisparse_ops, "invalidate_kernel", direct)
    monkeypatch.setattr(hisparse_ops, "pack_written_slot_keys", MagicMock())
    group_table = NS(device=NS(type="npu"), numel=lambda: 6)
    writes = NS(numel=lambda: rows, shape=(rows,))

    ops = hisparse_ops.HiSparseNPUOps(None, prefer_sorted_invalidation=device == "a3_flash")
    ops.hisparse_invalidate_written_slots(group_table, NS(numel=lambda: 1), writes, writes, num_states, 32768)

    kernels = {"batched": batched, "sorted": sorted_search, "direct": direct}
    assert [name for name, kernel in kernels.items() if kernel.__getitem__.called] == [expected]
    if expected == "sorted":
        assert sorted_search.__getitem__.return_value.call_args.kwargs["UNROLL_SEARCH"] == a5


def test_hisparse_scoring_table_is_shared_only_within_one_forward_and_stream(monkeypatch):
    from vllm_ascend.attention import indexer_kpool

    context = NS(additional_kwargs={})
    stream = NS(npu_stream=1)
    monkeypatch.setattr(indexer_kpool, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    table = torch.tensor([[2, 4], [7, 9]], dtype=torch.int32)
    expand = indexer_kpool._hisparse_kpool_scoring_table

    first = expand(table, 3)
    assert first.tolist() == [[6, 7, 8, 12, 13, 14], [21, 22, 23, 27, 28, 29]]
    assert expand(table.view_as(table), 3) is first
    shard = expand(table[1:], 3)
    assert shard.tolist() == [[21, 22, 23, 27, 28, 29]]
    stream.npu_stream = 2
    assert expand(table, 3) is not first

    context.additional_kwargs = {}
    table.copy_(torch.tensor([[8, 3], [5, 0]], dtype=torch.int32))
    assert expand(table, 3).tolist() == [[24, 25, 26, 9, 10, 11], [15, 16, 17, 0, 1, 2]]


@pytest.fixture(params=[False, True], ids=["standalone", "profiled"])
def prepare_workspaces(request):
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from vllm_ascend.hisparse.backend import prepare_hisparse_workspaces

    reset_workspace_manager()
    try:
        if request.param:
            init_workspace_manager(torch.device("cpu"))

        @torch.inference_mode()
        def prepare(runtimes):
            layers = {str(i): NS(hisparse_cache=NS(runtime=runtime)) for i, runtime in enumerate(runtimes)}
            layers.update(ordinary_layer=NS(), unbound_layer=NS(hisparse_cache=None))
            prepare_hisparse_workspaces(layers)

        yield prepare if request.param else None
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize("cache_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_c8_prolog_requires_matching_fp8_weight_scheme(mxfp8, cache_dtype):
    from vllm_ascend.attention.utils import PreprocessType
    from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod

    method = AscendW8A8MXFP8DynamicLinearMethod if mxfp8 else AscendW8A8DynamicLinearMethod
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.pcp_enabled = True
    impl.c8_cache_dtype = cache_dtype
    impl.fused_qkv_a_proj = NS(quant_method=NS(quant_method=method.__new__(method)))
    impl.is_kv_consumer, impl.has_indexer = False, False
    impl.dcp_group = None
    impl.qk_rope_head_dim = 64
    impl.q_a_layernorm = impl.kv_a_layernorm = NS()
    impl.q_proj = NS(_chunk_size=0)
    impl.enable_sparse_sfa_turboquant = False
    expected = PreprocessType.PROLOG_V3 if mxfp8 == (cache_dtype == torch.float8_e4m3fn) else None
    assert impl._fused_preprocess_type() is expected


@pytest.mark.parametrize("hisparse", [False, True], ids=["sfa", "hisparse"])
def test_indexer_backend_choice_survives_model_construction_context(hisparse, monkeypatch):
    from vllm.config import CacheConfig, VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
    from vllm.config.attention import HiSparseConfig
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    from vllm_ascend.attention import indexer as indexer_module
    from vllm_ascend.attention.indexer import (
        AscendHiSparseIndexerMetadataBuilder,
        AscendSFAIndexerBackend,
        AscendSFAIndexerMetadataBuilder,
    )
    from vllm_ascend.ops.mla import IndexerWrapper
    from vllm_ascend.patch.worker import patch_attn_utils  # noqa: F401

    config = VllmConfig(cache_config=CacheConfig(block_size=128))
    config.attention_config.hisparse_config = HiSparseConfig() if hisparse else None
    hf_config = NS(model_type="deepseek_v32", index_topk=2048)
    config.model_config = NS(dtype=torch.bfloat16, hf_config=hf_config, hf_text_config=hf_config)
    monkeypatch.setattr(
        indexer_module,
        "get_ascend_config",
        lambda: NS(is_sparse_li_c4_layer=lambda _: False, is_sparse_li_c8_layer=lambda _: False),
    )
    expected = AscendHiSparseIndexerBackend if hisparse else AscendSFAIndexerBackend
    expected_builder = AscendHiSparseIndexerMetadataBuilder if hisparse else AscendSFAIndexerMetadataBuilder
    prefix = "model.layers.0.self_attn.indexer.k_cache"
    head_dim = 128
    with set_current_vllm_config(config):
        cache = DeepseekV32IndexerCache(head_dim + 4, torch.uint8, prefix, config.cache_config)
        indexer = NS(
            n_head=64,
            head_dim=head_dim,
            topk_tokens=hf_config.index_topk,
            q_lora_rank=1536,
            wq_b=None,
            wk_weights_proj=None,
            k_norm=None,
            softmax_scale=head_dim**-0.5,
            k_cache=cache,
        )
        wrapper = IndexerWrapper(indexer, qk_rope_head_dim=64)
        assert type(wrapper.impl) is expected

    # Worker metadata discovery uses the registered owner after construction.
    owner = get_layers_from_vllm_config(config, AttentionLayerBase, [prefix])[prefix]
    assert owner is wrapper.k_cache
    assert owner.get_attn_backend() is expected
    assert owner.get_attn_backend().get_builder_cls() is expected_builder
    # Another model's configuration must not change this owner's backend.
    other = VllmConfig()
    other.attention_config.hisparse_config = None if hisparse else HiSparseConfig()
    with set_current_vllm_config(other):
        assert owner.get_attn_backend() is expected


def test_failed_unregister_retains_host_owner_for_safe_retry(monkeypatch):
    tensor = torch.empty(64, dtype=torch.uint8)
    events = []

    class Registration:
        def __init__(self, allocation):
            self.tensor = allocation

        def close(self):
            events.append("close")
            if len(events) == 1:
                raise RuntimeError("driver did not retire registration")

    monkeypatch.setattr(host_pool, "MappedHostTensor", Registration)
    backend = AscendHiSparseBackend()
    backend.pin_tensor(tensor)
    registration = tensor._hisparse_registration
    assert registration.tensor is tensor
    with pytest.raises(RuntimeError, match="driver did not retire"):
        backend.unpin_tensor(tensor)
    assert tensor._hisparse_registration is registration
    backend.unpin_tensor(tensor)
    assert not hasattr(tensor, "_hisparse_registration")
    assert events == ["close", "close"]


@pytest.fixture
def shared_offload_sdk(monkeypatch):
    import sys

    from vllm.v1.hisparse import runtime

    configs, messages, allocations, dva_queries = [], [], [], []
    group = NS(rank_in_group=0, world_size=2, barrier=lambda: None, cpu_all_reduce_=lambda tensor: tensor)

    def broadcast(value, src):
        if group.rank_in_group == 0:
            messages.append(value)
            return value
        return messages.pop(0)

    def allocate(shape, **kwargs):
        allocations.append(shape[0])
        owner = torch.empty(shape[0] + 4096, dtype=kwargs["dtype"])
        offset = -owner.data_ptr() % 4096
        return owner[offset : offset + shape[0]]

    def get_dva(ptr):
        dva_queries.append(group.rank_in_group)
        if group.rank_in_group != 0:
            raise RuntimeError("host pointer outside local contribution")
        return ptr

    def initialize(config):
        configs.append(config)
        return 0

    group.broadcast_object = broadcast
    sdk = NS(
        OffloadConfig=NS,
        Scene=NS(SHARED="shared"),
        initialize=initialize,
        empty=allocate,
        get_dva=get_dva,
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=sdk))
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", lambda size: None)
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: group.rank_in_group), raising=False)
    monkeypatch.setattr(host_pool, "_shared_owners", [])
    return sdk, group, configs, allocations, dva_queries


def test_single_rank_memfabric_offload_uses_shared_scene(shared_offload_sdk):
    _, _, configs, allocations, dva_queries = shared_offload_sdk
    region = host_pool.MemFabricSharedHostRegion([4096])

    assert allocations == [1024**3]
    (config,) = configs
    assert config.scene == "shared"
    assert (config.world_size, config.rank_id) == (1, 0)
    assert config.alloc_size == config.reserve_size == allocations[0]
    assert dva_queries == [0]
    assert region.base_tensor.data_ptr() % 4096 == 0


def test_shared_offload_contributes_once_and_exposes_real_zero_copy_views(shared_offload_sdk):
    _, group, configs, allocations, dva_queries = shared_offload_sdk
    leader = host_pool.MemFabricSharedHostRegion([32, 64], group=group)
    group.rank_in_group = 1
    follower = host_pool.MemFabricSharedHostRegion([32, 64], group=group)
    assert allocations == [1024**3]
    assert [config.alloc_size for config in configs] == [1024**3, 0]
    assert all(not getattr(config, "flags", 0) for config in configs)
    assert all(config.scene == "shared" for config in configs)
    assert [config.rank_id for config in configs] == [0, 1]
    assert all(config.world_size == 2 for config in configs)
    assert configs[0].store_url == configs[1].store_url
    assert leader.base_tensor.data_ptr() == follower.base_tensor.data_ptr()
    assert dva_queries == [0]
    first = leader.base_tensor[:32]
    second = leader.base_tensor[32:96]
    second.fill_(19)
    torch.testing.assert_close(follower.base_tensor[32:96], second)
    assert second.data_ptr() == first.data_ptr() + 32
    leader.cleanup()
    leader.cleanup()


def test_shared_offload_resolves_distinct_device_mapping_per_rank(shared_offload_sdk):
    sdk, group, _, allocations, _ = shared_offload_sdk
    sdk.get_dva = lambda ptr: ptr + (group.rank_in_group + 1) * 4096
    leader = host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    follower = host_pool.MemFabricSharedHostRegion([32], group=group)
    assert allocations == [1024**3]
    for region, offset in [(leader, 4096), (follower, 8192)]:
        mapping = region.base_tensor._hisparse_registration
        assert mapping.device_ptr == mapping.host_address + offset
        assert mapping.address_of(region.base_tensor[:32]) == mapping.device_ptr


@pytest.mark.parametrize("raises", [False, True], ids=["nonzero-status", "exception"])
def test_shared_offload_follower_init_failure_stops_all_ranks(shared_offload_sdk, monkeypatch, raises):
    sdk, _, _, _, _ = shared_offload_sdk
    bound = []
    barriers = []
    rank = threading.local()
    sync = threading.Barrier(2)

    class Group:
        world_size = 2
        flags = [0, 0]

        @property
        def rank_in_group(self):
            return rank.value

        def broadcast_object(self, value, src):
            if rank.value == src:
                self.message = value
            sync.wait(timeout=5)
            result = self.message
            sync.wait(timeout=5)
            return result

        def cpu_all_reduce_(self, failure):
            self.flags[rank.value] = failure.item()
            sync.wait(timeout=5)
            failure.fill_(sum(self.flags))
            sync.wait(timeout=5)

        def barrier(self):
            barriers.append(rank.value)

    group = Group()
    monkeypatch.setattr(torch.npu, "current_device", lambda: rank.value)

    def initialize(config):
        if config.rank_id == 1 and raises:
            raise RuntimeError("follower SDK failure")
        return int(config.rank_id == 1)

    sdk.initialize = initialize
    monkeypatch.setattr(host_pool.MemFabricSharedHostRegion, "_bind_host_pool", lambda *args, **kwargs: bound.append(1))

    def initialize_rank(rank_id):
        rank.value = rank_id
        try:
            host_pool.MemFabricSharedHostRegion([32], group=group)
        except RuntimeError as exc:
            return str(exc)
        return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        errors = list(executor.map(initialize_rank, (0, 1)))
    assert all(error and "initialization failed" in error for error in errors)
    assert bound == barriers == []


def test_shared_offload_checks_rounded_capacity_before_initialization(monkeypatch, shared_offload_sdk):
    from vllm.v1.hisparse import runtime

    _, group, configs, allocations, _ = shared_offload_sdk
    checked = []

    def reject(size):
        checked.append(size)
        raise ValueError("insufficient host memory")

    monkeypatch.setattr(runtime, "check_hisparse_host_memory", reject)
    for rank in (0, 1):
        group.rank_in_group = rank
        with pytest.raises(RuntimeError, match="insufficient host memory"):
            host_pool.MemFabricSharedHostRegion([32], group=group)

    assert checked == [1024**3]
    assert configs == allocations == []


def test_shared_offload_allocation_error_reaches_followers(shared_offload_sdk):
    sdk, group, _, _, _ = shared_offload_sdk

    def fail(*args, **kwargs):
        raise RuntimeError("allocation failed")

    sdk.empty = fail
    with pytest.raises(RuntimeError, match="allocation failed"):
        host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="allocation failed"):
        host_pool.MemFabricSharedHostRegion([32], group=group)


def test_shared_offload_mapping_error_reaches_followers(shared_offload_sdk):
    sdk, group, _, _, _ = shared_offload_sdk

    def fail(ptr):
        raise RuntimeError("device mapping unavailable")

    sdk.get_dva = fail
    with pytest.raises(RuntimeError, match="device mapping unavailable"):
        host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="device mapping unavailable"):
        host_pool.MemFabricSharedHostRegion([32], group=group)


def test_private_host_allocator_keeps_other_backends_on_core_path(monkeypatch):
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend.hisparse.host_pool import install

    class OtherBackend(core_backend.HiSparseBackend):
        def pin_tensor(self, tensor):
            tensor._test_registration = self

    backend = OtherBackend()
    monkeypatch.setattr(runtime, "get_hisparse_backend", lambda: backend)
    monkeypatch.setattr(core_backend, "get_hisparse_backend", lambda: backend)
    # Restore the process-wide binding when this test exits.
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    monkeypatch.setattr(runtime, "allocate_hisparse_host_pools", runtime.allocate_hisparse_host_pools)
    install()
    installed = runtime.HiSparseHostPool.allocate
    install()
    assert runtime.HiSparseHostPool.allocate is installed
    pool = runtime.HiSparseHostPool(None, NS(hisparse_shared_host_pool=False))
    payload = pool.allocate(1001)
    registered = pool.registered
    assert registered._test_registration is backend
    assert payload.numel() == 1001 and registered.data_ptr() % 4096 == 0
    payload.fill_(17)
    torch.testing.assert_close(registered[:1001], payload)


@pytest.mark.parametrize(
    "connector, transfer_backend, active_config, nested, expected",
    [
        ("HiSparseConnector", "memfabric", True, False, True),
        ("HiSparseConnector", "memfabric", False, False, True),
        ("HiSparseConnector", "memfabric", False, True, True),
        ("HiSparseConnector", None, False, False, False),
        ("MooncakeConnectorV2", "memfabric", False, True, False),
        ("MooncakeConnectorV2", "memfabric", False, False, False),
    ],
)
def test_private_host_allocator_selects_explicit_memfabric(
    monkeypatch, connector, transfer_backend, active_config, nested, expected
):
    from vllm import config
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend import ascend_config

    transfer = NS(
        kv_connector=connector,
        kv_connector_extra_config={"transfer_backend": transfer_backend},
    )
    if nested:
        transfer = NS(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [vars(transfer)]})
    vllm_config = NS(kv_transfer_config=transfer)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: vllm_config if active_config else None)
    monkeypatch.setattr(ascend_config, "_INIT_VLLM_CONFIG", None if active_config else vllm_config)
    monkeypatch.setattr(core_backend, "get_hisparse_backend", AscendHiSparseBackend)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    allocation = torch.empty(32, dtype=torch.int8)
    registration = NS(tensor=allocation)
    allocation._hisparse_registration = registration

    def allocate_mapped_host(shape, dtype, *, memfabric=False):
        assert (shape, dtype) == ((17,), torch.int8)
        assert memfabric is expected
        return allocation

    monkeypatch.setattr(host_pool, "allocate_mapped_host", allocate_mapped_host)
    host_pool.install()
    payload, registered = runtime.allocate_pinned_host_pool(17)
    payload.fill_(7)
    assert registered.numel() == 32
    assert registered._hisparse_registration is registration
    torch.testing.assert_close(registered[:17], torch.full((17,), 7, dtype=torch.int8))


@pytest.mark.parametrize("device_address", [0, 4096])
@pytest.mark.parametrize("legacy", [False, True])
def test_memfabric_host_pool_releases_arena(monkeypatch, device_address, legacy):
    from vllm.utils import network_utils

    initialized = []
    released = []
    backing = torch.empty(2 * mmap.PAGESIZE, dtype=torch.uint8)
    offset = -backing.data_ptr() % mmap.PAGESIZE

    def initialize(config):
        initialized.append(config)
        return 0

    arena = NS(
        initialize=initialize,
        empty=lambda size, **kwargs: backing[offset : offset + size[0]],
        get_dva=lambda addr: device_address,
        uninitialize=lambda: released.append(True),
    )
    offload = NS(OffloadConfig=NS, Scene=NS(LOCAL=0, SHARED=1))
    if legacy:
        vars(offload).update(vars(arena))
    else:
        offload.Offload = lambda: arena
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=offload))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(network_utils, "get_open_port", lambda: 12345)

    if not device_address:
        with pytest.raises(RuntimeError, match="device address"):
            host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
    else:
        tensor = host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
        mapping = tensor._hisparse_registration
        assert mapping.address_of(tensor[16:]) == device_address + 16
        if legacy:
            with pytest.raises(RuntimeError, match="one HiSparse Host pool"):
                host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
        mapping.close()
        mapping.close()
        assert mapping.closed

    (config,) = initialized
    assert config.scene == offload.Scene.SHARED
    assert config.world_size == 1 and config.rank_id == 0
    assert config.store_url == "tcp://127.0.0.1:12345"
    assert released == [True]
    assert not host_pool._LEGACY_MEMFABRIC_POOL.locked()


def test_mapped_addresses_retain_offsets_and_reject_expired_or_external_views():
    backing = torch.arange(128, dtype=torch.uint8)
    mapping = host_pool.MappedHostTensor.__new__(host_pool.MappedHostTensor)
    mapping.tensor = backing
    mapping.host_address = backing.data_ptr()
    mapping.nbytes = backing.numel()
    mapping.device_ptr = 4096
    mapping.closed = False
    assert mapping.address_of(backing[17:43]) == 4113
    with pytest.raises(ValueError, match="outside"):
        mapping.address_of(torch.empty(256, dtype=torch.uint8))
    with pytest.raises(ValueError, match="contiguous"):
        mapping.address_of(backing[::2])
    mapping.closed = True
    with pytest.raises(ValueError, match="live mapped"):
        mapping.address_of(backing)


@pytest.mark.parametrize("max_rows,hot_rows,union_rows", [(1, 16, 8), (9, 48, 24), (37, 128, 72)])
def test_resolver_scratch_follows_group_geometry_and_is_not_shared_across_groups(
    monkeypatch, max_rows, hot_rows, union_rows, prepare_workspaces
):
    # Loading a device extension is the only mocked boundary; the group-owned
    # tensors below are real CPU storage, not a replacement resolver algorithm.
    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    backend = AscendHiSparseBackend()

    def group():
        owner = NS(
            copy_stream=NS(device=torch.device("cpu")),
            shared_topk=NS(device_topk_rows=torch.empty((max_rows, union_rows), dtype=torch.int32)),
        )
        leader = NS(
            index_group=owner,
            max_swap_rows=max_rows,
            region_stride=hot_rows,
            max_union_rows=union_rows,
            device=torch.device("cpu"),
            kv_dtype=torch.bfloat16,
            registered_host_pool=NS(_hisparse_registration=object()),
        )
        owner.leader = leader
        if prepare_workspaces is not None:
            prepare_workspaces([leader, leader])
            pending = leader._ascend_profiled_cache_ops
            prepare_workspaces([leader])
            assert leader._ascend_profiled_cache_ops is pending
        leader.cache_ops = backend.create_cache_ops(leader)
        if prepare_workspaces is not None:
            assert leader.cache_ops.workspace is pending[0]
        assert not hasattr(leader, "_ascend_profiled_cache_ops")
        follower = NS(**vars(leader))
        return leader, backend.create_cache_ops(follower)

    first, follower = group()
    second, _ = group()
    assert follower.workspace is first.cache_ops.workspace
    assert follower.host_mapping is first.registered_host_pool._hisparse_registration
    assert second.cache_ops.workspace is not first.cache_ops.workspace
    first_workspace, second_workspace = first.cache_ops.workspace, second.cache_ops.workspace
    assert first_workspace.first_refs.shape == (max_rows * union_rows,)
    assert first_workspace.errors.shape == (max_rows, 8)
    assert first_workspace.max_union_rows == union_rows
    assert not torch.is_inference(first_workspace.first_refs)
    assert not torch.is_inference(first_workspace.errors)
    first_workspace.errors.fill_(17)
    first_workspace.first_refs.fill_(13)
    second_workspace.first_refs.zero_()
    assert torch.all(follower.workspace.first_refs == 13)
    assert torch.count_nonzero(second_workspace.first_refs) == 0


@pytest.mark.parametrize("topk", [0, 17])
def test_resolver_scratch_rejects_topk_outside_hot_capacity(topk):
    with pytest.raises(ValueError, match="TopK capacity"):
        hisparse_ops.ResolverWorkspace(4, 16, 8, torch.device("cpu"), max_topk=topk)


def test_missing_native_resolver_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(hisparse_ops.torch.ops, "_C_ascend", NS())
    with pytest.raises(RuntimeError, match="requires its compiled AscendC resolver"):
        hisparse_ops._load_resolver()


@pytest.fixture
def indexer_spec():
    return AscendSFAIndexerCacheSpec(
        block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float32, block_stride_alignment=3
    )


@pytest.mark.parametrize("role", [SparseCacheRole.SPARSE, SparseCacheRole.INDEXER])
def test_indexer_spec_merge_retains_core_cache_role(indexer_spec, role):
    spec = replace(indexer_spec, cache_role=role)
    merged = AscendSFAIndexerCacheSpec.merge([spec, spec])
    assert merged.cache_role is role
    assert merged.block_stride_alignment == spec.block_stride_alignment


@pytest.mark.parametrize("blocks,stride", [(1, 1), (3, 2), (5, 3)])
def test_expanded_indexer_alias_preserves_shared_slab_offsets(indexer_spec, blocks, stride):
    spec = indexer_spec
    page = 16
    backing = torch.arange(blocks * stride * page + page, dtype=torch.float32)
    original = backing.as_strided((blocks, 1, 4, 4), (stride * page, page, 4, 1), storage_offset=page)
    layer = NS()
    caches = {"indexer": original}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    view = caches["indexer"][0]
    assert view.data_ptr() == original.data_ptr()
    assert view.storage_offset() == original.storage_offset()
    assert view.untyped_storage().data_ptr() == backing.data_ptr()
    assert layer.hisparse_block_stride == stride
    for block in range(blocks):
        torch.testing.assert_close(view[block * stride, :, 0], original[block, 0])
    view[(blocks - 1) * stride, 1, 0, 2] = -73
    assert original[-1, 0, 1, 2] == -73


@pytest.mark.parametrize("c8", [False, True])
def test_indexer_page_alignment_preserves_input_specs(indexer_spec, c8):
    source = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float32)
    specs = {"source": source, "indexer": indexer_spec}
    packed_row_bytes = None
    if c8:
        indexer_spec = replace(
            indexer_spec,
            block_size=128,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
        )
        packed_row_bytes = 656
        specs.update(
            indexer=indexer_spec,
            resident=HiSparseResidentSpec(block_size=128, page_size=128 * 656, block_stride_alignment=128),
            hot=HiSparseHotSpec(
                block_size=128,
                page_size=128 * 656,
                block_stride_alignment=128,
                **({"blocks_per_request": 1} if vllm_version_is("0.34.0") else {}),
            ),
        )
    result = align_hisparse_indexer_specs(specs, packed_row_bytes=packed_row_bytes)
    assert result["source"] is source
    assert specs["indexer"] is indexer_spec and indexer_spec.block_stride_alignment == 3
    if c8:
        alignment = math.lcm(*(spec.get_block_stride_alignment() for name, spec in result.items() if name != "source"))
        assert alignment % 656 == 0 and alignment % 128 == 0
        assert result["indexer"].page_size_padded == 128 * (128 + 4)
        assert indexer_spec.page_size_padded is None
        for name in ("resident", "hot"):
            assert specs[name].block_stride_alignment == 128
            assert packed_row_bytes is not None
            # Core #64562 includes whole-page Hot alignment in the accessor.
            assert result[name].get_block_stride_alignment() == math.lcm(
                specs[name].get_block_stride_alignment(), packed_row_bytes
            )
    else:
        assert result["indexer"].get_block_stride_alignment() == math.lcm(3, indexer_spec.page_size_bytes)


def test_c8_subpage_alignment_rules(indexer_spec):
    c8_indexer = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
        block_stride_alignment=None,
    )
    base_mla = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
    )
    hot_args = {"blocks_per_request": 1} if vllm_version_is("0.34.0") else {}
    specs: dict[str, KVCacheSpec] = {
        "c8_indexer": c8_indexer,
        "non_sparse": replace(base_mla, cache_role=SparseCacheRole.INDEXER),
        "sparse_none": base_mla,
        "sparse_mul8": replace(base_mla, block_stride_alignment=MultipleOf(8)),
        "sparse_mul32": replace(base_mla, block_stride_alignment=MultipleOf(32)),
        "sparse_int": replace(base_mla, block_stride_alignment=256),
        "sparse_8": replace(base_mla, block_size=8),
        "sparse_24": replace(base_mla, block_size=24),
        "resident_128": HiSparseResidentSpec(block_size=128, page_size=128 * C8_ROW_BYTES),
        "resident_24": HiSparseResidentSpec(block_size=24, page_size=24 * C8_ROW_BYTES),
        "resident_8": HiSparseResidentSpec(block_size=8, page_size=8 * C8_ROW_BYTES),
        "hot_64": HiSparseHotSpec(block_size=64, page_size=64 * C8_ROW_BYTES, **hot_args),
        "hot_8": HiSparseHotSpec(block_size=8, page_size=8 * C8_ROW_BYTES, **hot_args),
    }
    result = align_hisparse_indexer_specs(specs, packed_row_bytes=C8_ROW_BYTES)
    assert result["c8_indexer"].get_block_stride_alignment() == 128
    assert result["c8_indexer"].page_size_padded == 128 * (128 + 4)
    assert result["non_sparse"] is specs["non_sparse"]
    assert base_mla.block_stride_alignment is None
    assert result["sparse_none"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_mul8"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_mul32"] is specs["sparse_mul32"]
    assert result["sparse_int"].get_block_stride_alignment() == math.lcm(256, 16 * C8_ROW_BYTES)
    assert result["sparse_8"] is specs["sparse_8"]
    assert result["sparse_24"] is specs["sparse_24"]
    for name in ("resident_128", "resident_24", "resident_8", "hot_64", "hot_8"):
        spec = specs[name]
        assert result[name].get_block_stride_alignment() == math.lcm(spec.get_block_stride_alignment(), C8_ROW_BYTES)
    assert align_hisparse_indexer_specs({"sparse": base_mla}, packed_row_bytes=None)["sparse"] is base_mla


@pytest.fixture
def registered_kv_cache_specs():
    """Register Core and Ascend KVCacheSpecs and restore global registries on exit."""
    if not vllm_version_is("0.34.0"):
        yield
        return
    spec_registry = dict(kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST)
    role_managers = dict(kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS)
    try:
        register_all_kvcache_specs(None)
        register_ascend_kv_cache_specs()
        yield
    finally:
        # In-place clear+update also covers code holding a direct reference to
        # the global registry dicts.
        kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST.clear()
        kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST.update(spec_registry)
        kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS.clear()
        kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS.update(role_managers)


def _plan_hisparse_c8_allocation(monkeypatch, *, block_size: int, num_layers: int, use_c8_indexer: bool):
    vllm_config = NS(
        attention_config=NS(hisparse_config=NS(device_buffer_size=None, eager_host_mirror=True)),
        cache_config=NS(
            kv_cache_layout=KVCacheLayout.BLHNC,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
        ),
        model_config=NS(
            max_model_len=block_size * 4,
            hf_config=NS(index_topk=2048),
            hf_text_config=NS(index_topk=2048),
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=1,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
        ),
        speculative_config=None,
    )
    monkeypatch.setattr(hisparse_runtime, "get_hisparse_backend", AscendHiSparseBackend)

    source_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    if use_c8_indexer:
        indexer_spec: MLAAttentionSpec = AscendSFAIndexerCacheSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
            cache_role=SparseCacheRole.INDEXER,
        )
    else:
        indexer_spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            cache_role=SparseCacheRole.INDEXER,
        )
    raw_specs: dict[str, KVCacheSpec] = {}
    for idx in range(num_layers):
        raw_specs[f"layer_{idx}.attn"] = source_spec
        raw_specs[f"layer_{idx}.indexer"] = indexer_spec
    backend = NS(get_supported_kernel_block_sizes=lambda _spec=None: [block_size])
    attn_layers = {name: NS(get_attn_backend=lambda: backend) for name in raw_specs}

    if vllm_version_is("0.34.0"):
        resolved = resolve_hisparse_specs(vllm_config, raw_specs, attn_layers)
        aligned = align_hisparse_indexer_specs(resolved, packed_row_bytes=C8_ROW_BYTES)
        groups = get_hisparse_kv_cache_groups(vllm_config, aligned)
    else:
        configs = resolve_hisparse_specs(vllm_config, make_layer_cache_configs(raw_specs), attn_layers)
        aligned = align_hisparse_indexer_specs(
            {name: config.spec for name, config in configs.items()}, packed_row_bytes=C8_ROW_BYTES
        )
        groups = get_hisparse_kv_cache_groups(
            vllm_config, {name: replace(config, spec=aligned[name]) for name, config in configs.items()}
        )
    assert groups is not None
    kv_cache_config = get_hisparse_kv_cache_config(
        vllm_config,
        groups,
        available_memory=64 * 1024 * 1024,
        host_budget=64 * num_layers * block_size * C8_ROW_BYTES,
    )
    return aligned, groups, kv_cache_config


@pytest.mark.usefixtures("registered_kv_cache_specs")
def test_c8_subpage_alignment_planner_allocation_chain(monkeypatch):
    for num_layers, expected_rows, expected_gcd in ((22, 576, 64), (21, 544, 32)):
        aligned, groups, kv_cache_config = _plan_hisparse_c8_allocation(
            monkeypatch, block_size=128, num_layers=num_layers, use_c8_indexer=True
        )
        assert aligned["layer_0.attn"].block_stride_alignment == MultipleOf(16)
        (source_group,) = [g for g in groups if g.host_resident]
        group_specs = [get_group_layout(group) for group in groups]
        resident_specs = [spec for spec in group_specs if type(spec) is HiSparseResidentSpec]
        hot_specs = [spec for spec in group_specs if isinstance(spec, HiSparseHotSpec)]
        assert resident_specs and all(spec.block_stride_alignment is None for spec in resident_specs)
        assert hot_specs

        source_layouts = get_group_layer_layouts(source_group)
        assert sum(spec.page_size_bytes for spec in source_layouts.values()) == num_layers * 128 * C8_ROW_BYTES
        assert all(spec.page_size_bytes == 128 * C8_ROW_BYTES for spec in source_layouts.values())
        (host_tensor,) = [t for t in kv_cache_config.kv_cache_tensors if t.host_resident]
        assert host_tensor.block_stride == 128 * C8_ROW_BYTES

        device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
        assert len(device_tensors) == 1 + len(resident_specs) + len(hot_specs)
        device_strides = {t.block_stride for t in device_tensors}
        assert len(device_strides) == 1
        stride_bytes = device_strides.pop()
        assert stride_bytes % C8_ROW_BYTES == 0
        stride_rows = stride_bytes // C8_ROW_BYTES

        hot_spec = hot_specs[0]
        if hot_spec.block_stride_alignment == MultipleOf(16):
            assert hot_spec.get_block_stride_alignment() == 16 * C8_ROW_BYTES
            assert stride_rows == expected_rows
            assert math.gcd(stride_rows, 128) == expected_gcd
        else:
            assert hot_spec.block_stride_alignment is None
            assert hot_spec.get_block_stride_alignment() == 128 * C8_ROW_BYTES
            assert stride_rows == 640
            assert stride_rows % 128 == 0
            assert math.gcd(stride_rows, 128) == 128

    aligned, groups, kv_cache_config = _plan_hisparse_c8_allocation(
        monkeypatch, block_size=24, num_layers=22, use_c8_indexer=False
    )
    assert aligned["layer_0.attn"].block_stride_alignment is None
    group_specs = [get_group_layout(group) for group in groups]
    resident_specs = [spec for spec in group_specs if type(spec) is HiSparseResidentSpec]
    hot_specs = [spec for spec in group_specs if isinstance(spec, HiSparseHotSpec)]
    assert resident_specs and all(spec.block_stride_alignment is None for spec in resident_specs)
    hot_spec = hot_specs[0]
    assert hot_spec.block_stride_alignment is None

    device_strides = {t.block_stride for t in kv_cache_config.kv_cache_tensors if not t.host_resident}
    assert len(device_strides) == 1
    stride_bytes = device_strides.pop()
    assert stride_bytes % C8_ROW_BYTES == 0
    stride_rows = stride_bytes // C8_ROW_BYTES
    if hot_spec.get_block_stride_alignment() == C8_ROW_BYTES:
        assert stride_rows == 104
        assert stride_rows % 16 != 0
    else:
        assert hot_spec.get_block_stride_alignment() == 24 * C8_ROW_BYTES
        assert stride_rows == 120
        assert stride_rows % 24 == 0


@pytest.mark.parametrize("field", ["scale_dim", "cache_sparse_li_c8", "cache_sparse_li_c4"])
def test_unsupported_indexer_formats_are_rejected_before_pool_binding(indexer_spec, field):
    spec = replace(indexer_spec, **{field: 1})
    config = NS(kv_cache_groups=[NS(layer_names=["indexer"], kv_cache_spec=spec)])
    with pytest.raises(ValueError, match="C4|C8|scales"):
        AscendHiSparseBackend().validate_kv_cache_config(config)


def test_capture_metadata_prevents_warmup_host_mirrors(monkeypatch):
    capture_metadata = NS(hisparse_for_capture=False)
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "build_for_cudagraph_capture", lambda *args, **kwargs: capture_metadata
    )
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.build_for_cudagraph_capture(NS())
    real_metadata = NS(hisparse_for_capture=False)
    submitted = []
    cache = NS(finish_kv_update=lambda: submitted.append(True))
    finish_hisparse_kv_update(cache, capture_metadata)
    assert submitted == []
    finish_hisparse_kv_update(cache, real_metadata)
    assert submitted == [True]


def test_metadata_builder_registers_representative_warmup(monkeypatch):
    config = make_mock_vllm_config()
    config.compilation_config.max_cudagraph_capture_size = 0
    registry = make_registry(config)
    # Isolate parent setup while exercising HiSparse's real constructor and registration.
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "__init__", lambda self, *args, **kwargs: setattr(self, "use_pcp", False)
    )
    with registry.activate():
        AscendHiSparseMetadataBuilder(NS(block_size=128), ["layer"], config, torch.device("cpu"))
    launcher = sfa_hisparse._TRITON_SCATTER_MIN_REPRESENTATIVES
    assert registry._registrations[launcher] == [((config,), {})]


@pytest.fixture
def prefill_mask_builder(monkeypatch):
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.device = torch.device("cpu")
    builder._row_capacity = 16
    builder._request_row_buffers = {}
    monkeypatch.setattr(AscendSFAMetadataBuilder, "_build", lambda self, common, *args: common.metadata)
    monkeypatch.setattr(sfa_hisparse, "compute_token_to_req_indices", lambda query, buffer, actual, rows: buffer[:rows])
    monkeypatch.setattr(sfa_hisparse, "build_hisparse_prefill_staging_plan", lambda *args: NS())

    def build(boundaries, rows, num_decodes=0, draft_index=None):
        query = torch.tensor(boundaries, dtype=torch.int32)
        num_reqs = len(boundaries) - 1
        metadata = NS(
            num_input_tokens=rows,
            num_actual_tokens=boundaries[-1],
            query_start_loc=query,
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            num_prefills=num_reqs - num_decodes,
            seq_lens_cpu=torch.diff(query),
            seq_lens=torch.diff(query),
            block_table=torch.ones((num_reqs, 1), dtype=torch.int32),
            block_size=128,
            hisparse_for_capture=False,
            prefill_valid_token_mask=None,
        )
        common = NS(num_reqs=num_reqs, query_start_loc_cpu=query, metadata=metadata)
        return builder._build(common, draft_index=draft_index)

    return build


@pytest.mark.parametrize("boundaries,rows,num_decodes", [([0, 4], 4, 0), ([0, 1, 5], 8, 1)])
def test_prefill_mask_is_reused_without_mutating_layer_topk(
    prefill_mask_builder, monkeypatch, boundaries, rows, num_decodes
):
    metadata = prefill_mask_builder(boundaries, rows, num_decodes)
    mask = metadata.prefill_valid_token_mask
    expected_mask = (torch.arange(rows) < boundaries[-1])[:, None]
    torch.testing.assert_close(mask, expected_mask)
    assert mask.dtype == torch.bool

    observed = []
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group_index = 0
    impl.index_group = NS(set_logical_topk_ready=lambda index: None, physical_kv_cache=lambda index: None)
    impl.enable_sparse_sfa_c8 = False
    impl.hisparse_cache = NS(
        draft_layer=False,
        source_block_table=metadata.block_table,
        swap_in=lambda *args, **kwargs: None,
        runtime=NS(request_state_indices=None, cache_ops=NS(attention_capacity=0)),
    )

    def resident_prefill(query, query_rope, logical, *args):
        observed.append(logical.clone())
        return query

    impl._try_c8_resident_prefill = resident_prefill
    impl._attention_physical = lambda query, *args, **kwargs: query
    query = torch.zeros((rows, 1, 4))
    logical = torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 4)
    logical[0, 0] = -1
    original = logical.clone()

    def unexpected_arange(*args, **kwargs):
        pytest.fail("Per-layer forward must reuse the metadata mask")

    monkeypatch.setattr(torch, "arange", unexpected_arange)
    for layer_topk in (logical, logical + 100):
        result = impl._execute_sparse_flash_attention_process(query, None, None, layer_topk, metadata, None, None)
        torch.testing.assert_close(result, query)
        expected = torch.where(expected_mask, layer_topk, -1)[num_decodes:]
        torch.testing.assert_close(observed[-1], expected)
        assert metadata.prefill_valid_token_mask is mask
    torch.testing.assert_close(logical, original)
    torch.testing.assert_close(mask, expected_mask)


def test_cold_mixed_prefill_uses_valid_table_for_padded_rows(prefill_mask_builder):
    metadata = prefill_mask_builder([0, 1, 2, 4], 5, num_decodes=2)
    metadata.hisparse_for_capture = False
    metadata.prefill.host_staging_plan = NS(block_size=128)
    staged = torch.empty((1, 128, 1))
    staged_table = torch.tensor([[1]], dtype=torch.int32)
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = False
    impl.index_group_index = 0
    impl.qk_rope_head_dim = 64
    impl.index_group = NS(
        set_logical_topk_ready=lambda _: None,
        physical_kv_cache=lambda _: staged,
        stage_prefill_rows=lambda *_: (staged, staged_table, torch.tensor([0, 0, -2])),
    )
    impl.hisparse_cache = NS(
        draft_layer=False,
        source_block_table=metadata.block_table,
        swap_in=lambda *args, **kwargs: torch.tensor([[5], [6]], dtype=torch.int32),
        runtime=NS(host_cache=staged, request_state_indices=None, cache_ops=NS(attention_capacity=0)),
    )
    impl._try_c8_resident_prefill = lambda *_: None
    impl._attention_physical = lambda query, _rope, _cache, indices, **kwargs: indices.view_as(query)
    query = torch.empty((5, 1, 1), dtype=torch.int32)
    logical = torch.tensor([[5], [6], [1], [2], [127]], dtype=torch.int32)

    result = impl._execute_sparse_flash_attention_process(query, None, None, logical, metadata, None, None)

    assert result.flatten().tolist() == [5, 6, 129, 130, -1]


def test_prefill_mask_refreshes_for_new_batches_and_draft_owners(prefill_mask_builder):
    first = prefill_mask_builder([0, 7], 8)
    second = prefill_mask_builder([0, 2], 8)
    draft = prefill_mask_builder([0, 1, 4], 8, num_decodes=1, draft_index=0)
    assert first.prefill_valid_token_mask.sum() == 7
    assert second.prefill_valid_token_mask.sum() == 2
    assert draft.prefill_valid_token_mask.sum() == 4
    assert first.prefill_valid_token_mask.data_ptr() != second.prefill_valid_token_mask.data_ptr()
    assert second.prefill_valid_token_mask.data_ptr() != draft.prefill_valid_token_mask.data_ptr()


def test_decode_metadata_does_not_allocate_prefill_mask(prefill_mask_builder):
    metadata = prefill_mask_builder([0, 1, 2], 8, num_decodes=2)
    assert metadata.prefill_valid_token_mask is None


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_packing_preserves_opaque_rope_scale_and_nan_payloads(dtype):
    rows = 3
    raw = [torch.arange(rows * width).to(torch.uint8).reshape(rows, width) for width in (512, 128, 16)]
    components = [values.view(dtype) for values in raw]
    packed = pack_c8_components(*components)
    assert packed.dtype == torch.uint8 and packed.shape == (rows, 656)
    torch.testing.assert_close(packed, torch.cat(raw, dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("stride_rows", [128, 136])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_storage_mapping_preserves_shared_slab_offsets(stride_rows, dtype):
    pages, block, width, offset = 3, 128, 656, 1312
    backing = torch.full((offset + pages * stride_rows * width,), 17, dtype=torch.uint8)
    cache = backing.view(dtype).as_strided(
        (pages, block, width), (stride_rows * width, width, 1), storage_offset=offset
    )
    view, actual_block, actual_stride, capacity = c8_storage_view(cache)
    assert (actual_block, actual_stride, capacity) == (block, stride_rows, pages * block)
    assert view.data_ptr() == cache.data_ptr()
    assert view.untyped_storage().data_ptr() == backing.data_ptr()
    indices = torch.tensor([[0, 127, 128, 255, 256, 383, -1, 384]], dtype=torch.int32)
    mapped = map_c8_physical_indices(indices, actual_block, actual_stride, capacity)
    expected = torch.tensor(
        [[0, 127, stride_rows, stride_rows + 127, 2 * stride_rows, 2 * stride_rows + 127, -1, -1]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
    view[2 * stride_rows, 0, 1:2].view(torch.uint8).fill_(123)
    assert backing[offset + 2 * stride_rows * width + 1] == 123


@pytest.mark.parametrize("pages,stride_rows,max_rows", [(2, 128, 9), (3, 136, 37)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_decode_lengths_follow_binding_geometry_and_survive_rebind(
    monkeypatch, pages, stride_rows, max_rows, prepare_workspaces, dtype
):
    monkeypatch.setattr(
        hisparse_ops, "_load_resolver", lambda: NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    )
    backend = AscendHiSparseBackend()
    group = NS(copy_stream=NS(device=torch.device("cpu")))
    runtime = NS(
        index_group=group,
        max_swap_rows=max_rows,
        region_stride=128,
        max_union_rows=64,
        device=torch.device("cpu"),
        kv_dtype=dtype,
        registered_host_pool=NS(_hisparse_registration=object()),
    )
    group.shared_topk = NS(device_topk_rows=torch.empty((max_rows, runtime.max_union_rows), dtype=torch.int32))
    group.leader = runtime

    def bind(num_pages):
        backing = torch.empty(num_pages * stride_rows * 656, dtype=dtype)
        cache = backing.as_strided((num_pages, 128, 656), (stride_rows * 656, 656, 1))
        runtime.hot = NS(cache=cache, attention_cache=cache, block_size=128)
        if prepare_workspaces is not None:
            prepare_workspaces([runtime])
            pending = runtime._ascend_profiled_cache_ops
            prepare_workspaces([runtime])
            assert runtime._ascend_profiled_cache_ops is pending
        ops = backend.create_cache_ops(runtime)
        if prepare_workspaces is not None:
            assert ops.workspace is pending[0]
        assert not hasattr(runtime, "_ascend_profiled_cache_ops")
        return ops

    first = bind(pages)
    query, key = first.attention_lengths
    for tensor in (first.workspace.first_refs, first.workspace.errors, query, key):
        assert not torch.is_inference(tensor)
    first.workspace.errors.fill_(17)
    for rows in (1, max_rows, 3, 1):
        torch.testing.assert_close(query[rows : rows + 1], torch.tensor([rows], dtype=torch.int32))
    expected = (pages - 1) * stride_rows + 128
    torch.testing.assert_close(key, torch.tensor([expected], dtype=torch.int32))
    second = bind(pages + 1)
    if prepare_workspaces is not None:
        assert second.workspace is first.workspace
    torch.testing.assert_close(second.attention_lengths[1], torch.tensor([expected + stride_rows], dtype=torch.int32))
    torch.testing.assert_close(key, torch.tensor([expected], dtype=torch.int32))
    assert key.data_ptr() != second.attention_lengths[1].data_ptr()


def test_c8_compaction_preserves_duplicate_order_and_empty_rows():
    indices = torch.tensor([[7, -1, 2, 7, -1, 0], [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    expected = torch.tensor([[7, 2, 7, 0, -1, -1], [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    torch.testing.assert_close(compact_c8_indices(indices), expected, rtol=0, atol=0)


def test_bf16_hisparse_indexer_passes_through_page_scatter_indices(monkeypatch):
    cache = torch.empty((2, 4, 128), dtype=torch.bfloat16)
    keys = torch.zeros((2, 128), dtype=torch.bfloat16)
    slots = torch.tensor([2, 4], dtype=torch.int32)
    scatter_indices = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    writer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    torch.nn.Module.__init__(writer)
    writer.k_cache = NS(kv_cache=(cache,))
    writer.enable_sparse_li_c8 = False
    writer.enable_sparse_li_c4 = False
    calls = []

    def write_cache_tensor(cache_arg, updates, slots_arg, indices_arg):
        calls.append(indices_arg)
        assert cache_arg is cache
        assert slots_arg is slots
        torch.testing.assert_close(updates, keys)

    monkeypatch.setattr(writer, "_write_cache_tensor", write_cache_tensor)
    writer.write_cache(keys, None, slots, scatter_indices)
    assert len(calls) == 1 and calls[0] is scatter_indices


@pytest.mark.parametrize("padding", [0, 256])
@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)])
def test_c8_indexer_views_and_writes_preserve_neighboring_slab_bytes(
    monkeypatch, indexer_spec, padding, dtype, scale_dtype
):
    scale_size = scale_dtype.itemsize
    scale_bits = torch.int16 if scale_size == 2 else torch.int32
    spec = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=dtype,
        scale_dim=1,
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=True,
    )
    pages, offset = 3, 256
    key_bytes = 128 * 128
    stride = spec.page_size_bytes + padding
    raw = torch.full((offset + pages * stride + 256,), 165, dtype=torch.uint8)
    tensor_config = KVCacheTensor(
        size=raw.numel(), layers=["indexer"], layer_stride=spec.page_size_bytes, block_stride=stride, offset=offset
    )
    (cache,) = create_kv_cache_views(raw.view(torch.int8), spec, pages, KVCacheLayout.BLHNC, tensor_config)
    assert cache.shape == (pages, 1, 128, 128 + scale_size)
    layer = NS()
    caches = {"indexer": cache}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    key, scale = caches["indexer"]
    assert key.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr() == raw.data_ptr()
    assert layer.hisparse_block_stride == 1
    slots = torch.tensor([127, 0, 128, 383, -1, 256], dtype=torch.int32)
    values_raw = torch.arange(6 * 128).to(torch.uint8).reshape(6, 128)
    values = values_raw.view(dtype)
    scales = torch.arange(6, dtype=torch.float32).reshape(6, 1) + 0.5

    def store(quant, scales, slots, cache, scale_cache, *, block_size, key_block_stride, scale_block_stride):
        # Emulate only the device-store boundary; production views and addresses
        # are checked against the independent byte oracle below.
        assert block_size == 128 and key_block_stride == stride and scale_block_stride == stride // scale_size
        assert cache.dtype == torch.int8 and scale_cache.dtype == scale_bits
        for i, slot in enumerate(slots.tolist()):
            if 0 <= slot < pages * block_size:
                page, row = divmod(slot, block_size)
                cache[page, row, 0].copy_(quant[i])
                scale_cache[page, row, 0, 0] = scales[i]

    monkeypatch.setattr(sfa_indexer_store, "store_indexer_key_scale", store)
    writer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    torch.nn.Module.__init__(writer)
    writer.k_cache = NS(kv_cache=caches["indexer"])
    writer.enable_sparse_li_c8 = True
    writer.enable_sparse_li_c4 = False
    expected = raw.clone()
    scale_bytes = scales.to(scale_dtype).view(torch.uint8).reshape(6, scale_size)
    for i, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        page, row = divmod(slot, 128)
        start = offset + page * stride + row * 128
        expected[start : start + 128] = values_raw[i]
        start = offset + page * stride + key_bytes + row * scale_size
        expected[start : start + scale_size] = scale_bytes[i]
    scatter_indices = torch.stack((slots // spec.block_size, slots % spec.block_size), dim=-1)
    writer.write_cache(values, scales, slots, scatter_indices)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
