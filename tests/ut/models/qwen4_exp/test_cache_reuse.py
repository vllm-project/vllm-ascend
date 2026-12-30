# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheGroup,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import with_draft_layers
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    LayerwiseCachePlanner,
    get_cache_reuse_policy,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    allocate_cache_backing,
    apply_layerwise_kv_cache_plan,
    get_cache_views,
    get_layerwise_kv_cache_specs,
)
from vllm_ascend.models.qwen4_exp.c8_formats import QSAInt8C8Spec, QSAMXFP8Spec
from vllm_ascend.models.qwen4_exp.cache_config import (
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.models.qwen4_exp.cache_reuse import QWEN4_EXP_CACHE_REUSE_POLICY
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views


def _group(layer_names, spec, manager_cls=FullAttentionManager, **manager_params) -> KVCacheGroup:
    return KVCacheGroup.from_layers({name: manager_cls.layer_config(spec, **manager_params) for name in layer_names})


def _groups(*, padded: bool = False):
    sources = [f"model.layers.{layer}.self_attn" for layer in range(3, 48, 4)]
    page_size_padded = 65536 if padded else None
    main = AttentionSpec(block_size=256, num_kv_heads=1, head_size=64, head_size_v=64, dtype=torch.bfloat16)
    raw = AttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.bfloat16,
        dcp_sharded=False,
        page_size_padded=page_size_padded,
    )
    compressed = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        page_size_padded=page_size_padded,
    )
    state = MambaSpec(
        block_size=256,
        shapes=((3, 64), (8, 32, 32)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page_size_padded,
    )
    ple = MambaSpec(block_size=256, shapes=((3, 64),), dtypes=(torch.bfloat16,), tp_replicated=True)
    composite = {f"{source}.attn": FullAttentionManager.layer_config(main) for source in sources}
    composite.update(
        {f"{source}.indexer.compressed_key_cache": FullAttentionManager.layer_config(compressed) for source in sources}
    )
    return [
        _group([f"{source}.indexer.raw_key_cache" for source in sources], raw, CircularBufferManager),
        KVCacheGroup.from_layers(composite),
        *[
            _group(
                [f"model.layers.{layer}.linear_attn" for layer in layers],
                state,
                MambaManager,
                enable_prefix_caching=True,
            )
            for layers in (
                tuple(layer for layer in range(start, start + 16) if layer % 4 != 3) for start in (0, 16, 32)
            )
        ],
        _group(["model.layers.1.ple"], ple, MambaManager, enable_prefix_caching=True),
    ]


def _runtime(buffers=2, independent=None, model_type="qwen4_exp_text"):
    return SimpleNamespace(
        additional_config=None,
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type=model_type),
            get_num_layers=lambda _: 48,
            get_total_num_hidden_layers=lambda: 48,
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        speculative_config=None,
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "backend": "memcache",
                "use_layerwise": True,
                "layerwise_num_shared_buffers": buffers,
                "layerwise_independent_layers": [0] if independent is None else independent,
            },
        ),
    )


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_exp_text"])
def test_model_policy_resolves_through_common_registry(model_type):
    assert get_cache_reuse_policy(_runtime(model_type=model_type)) is QWEN4_EXP_CACHE_REUSE_POLICY


def test_rules_keep_ple_raw_and_hidden_resident():
    # TODO(#26398): Remove Stage-C bridged FullAttentionSpec check once Stage D
    # deletes kv_cache_compat.bridge_attention_layout().
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec

    groups = _groups()
    config = get_qwen4_exp_kv_cache_config(_runtime(), groups, get_qwen4_exp_pool_bytes_per_block(groups))
    specs = get_layerwise_kv_cache_specs(config)
    rules = QWEN4_EXP_CACHE_REUSE_POLICY.spec_reuse_rules
    for name, spec in specs.items():
        expected = name.endswith((".attn", ".compressed_key_cache", ".linear_attn"))
        assert LayerwiseCachePlanner.can_reuse_spec(spec, rules) == expected
    hidden = HiddenStateCacheSpec(block_size=256, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    mx = QSAMXFP8Spec(block_size=256, num_kv_heads=1, head_size=64, head_size_v=64, dtype=torch.float8_e4m3fn)
    int8_c8 = QSAInt8C8Spec(block_size=256, num_kv_heads=1, head_size=64, head_size_v=64, dtype=torch.int8)
    bridged_main = FullAttentionSpec(block_size=256, num_kv_heads=1, head_size=64, head_size_v=64, dtype=torch.bfloat16)
    assert not LayerwiseCachePlanner.can_reuse_spec(hidden, rules)
    assert not LayerwiseCachePlanner.can_reuse_spec(mx, rules)
    assert not LayerwiseCachePlanner.can_reuse_spec(int8_c8, rules)
    assert LayerwiseCachePlanner.can_reuse_spec(bridged_main, rules)
    with pytest.raises(TypeError):
        rules[AttentionSpec] = False


@pytest.mark.parametrize("buffers", [2, 4, 8])
def test_common_planner_allocates_native_qwen_views_and_accounts_once(buffers):
    groups = _groups()
    runtime = _runtime(buffers)
    cost = get_qwen4_exp_pool_bytes_per_block(groups)
    probe = get_qwen4_exp_kv_cache_config(runtime, groups, cost)
    native = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * cost)
    specs = get_layerwise_kv_cache_specs(native)
    original_windows = get_cache_views(native, specs)

    probe_layout = plan_layerwise_cache_reuse(probe, runtime)
    layout = plan_layerwise_cache_reuse(native, runtime)
    assert probe_layout is not None
    assert layout is not None
    assert "model.layers.4.linear_attn" in layout.reused_cache_names
    worker_config = apply_layerwise_kv_cache_plan(native, runtime.kv_transfer_config, layout)

    assert len({tensor.size for tensor in worker_config.kv_cache_tensors}) == 1
    assert worker_config.kv_cache_tensors[0].size == 3 * probe_layout.kv_cache_tensors[0].size < 3 * cost
    assert all(tensor.layer_stride == 0 for tensor in worker_config.kv_cache_tensors)
    allocations = []

    def allocate(size):
        allocations.append(size)
        return torch.zeros(size, dtype=torch.int8)

    raw = allocate_cache_backing(worker_config, specs, allocate, layout.cache_view_sizes)
    assert allocations == [worker_config.kv_cache_tensors[0].size]
    views = get_cache_views(worker_config, specs, layout.cache_view_sizes)
    for name, (_, start, end) in views.items():
        _, old_start, old_end = original_windows[name]
        assert end - start == old_end - old_start
        assert raw[name].numel() == end - start
        assert raw[name].data_ptr() - start == raw[next(iter(raw))].data_ptr() - views[next(iter(raw))][1]

    # The same owner-relative component offsets used by MRV2 must remain valid.
    name = "model.layers.4.linear_attn"
    spec = specs[name]
    descriptor = next(tensor for tensor in worker_config.kv_cache_tensors if name in tensor.layers)
    conv, ssm = create_cache_component_views(
        raw[name],
        tuple((native.num_blocks, *shape) for shape in spec.shapes),
        spec.dtypes,
        descriptor.block_stride,
    )
    conv.fill_(7)
    ssm.fill_(11)
    assert torch.all(conv == 7) and torch.all(ssm == 11)
    assert ssm.dtype == torch.float32
    if buffers == 2:
        # Main KV and compressed indexer rotate in separate compact descriptor
        # banks with 2-buffer cadence, preserving layer 19's (11, 15) reuse window.
        assert layout.prefetch_layer_map[19] == (11, 15)

    assert get_cache_views(native, specs) == original_windows
    assert plan_layerwise_cache_reuse(native, runtime) == layout


@pytest.mark.parametrize("independent,buffers", [("all", 2), ([0], 48)])
def test_no_rotation_preserves_native_qwen_descriptors(independent, buffers):
    groups = _groups()
    runtime = _runtime(buffers, independent)
    config = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * get_qwen4_exp_pool_bytes_per_block(groups))
    original = deepcopy(config.kv_cache_tensors)
    assert plan_layerwise_cache_reuse(config, runtime) is None
    assert config.kv_cache_tensors == original


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_exp_text"])
@pytest.mark.parametrize("backend", ["mooncake", "memcache", None, "unsupported"])
def test_qwen_policy_selects_shared_buffer_backends(backend, model_type):
    groups = _groups()
    runtime = _runtime(model_type=model_type)
    extra_config = runtime.kv_transfer_config.kv_connector_extra_config
    if backend is None:
        extra_config.pop("backend")
    else:
        extra_config["backend"] = backend
    config = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * get_qwen4_exp_pool_bytes_per_block(groups))
    if backend == "unsupported":
        with pytest.raises(ValueError, match="requires the memcache or mooncake backend"):
            plan_layerwise_cache_reuse(config, runtime)
    else:
        layout = plan_layerwise_cache_reuse(config, runtime)
        assert layout is not None
        assert layout.has_layer_reuse
        assert {
            "model.layers.4.linear_attn",
            "model.layers.19.self_attn.attn",
            "model.layers.19.self_attn.indexer.compressed_key_cache",
        } <= layout.reused_cache_names


@pytest.mark.parametrize("unsupported", [{"enable_prefix_caching": False}, {"num_prefill_checkpoint_blocks": 1}])
def test_common_planner_rejects_unsupported_qwen_state(unsupported):
    groups = _groups()
    runtime = _runtime()
    groups[2] = replace(groups[2], manager_config=groups[2].manager_config.replace_params(**unsupported))
    config = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * get_qwen4_exp_pool_bytes_per_block(groups))
    with pytest.raises(NotImplementedError, match="unsupported state semantics"):
        plan_layerwise_cache_reuse(config, runtime)


def test_draft_state_stays_resident():
    groups = _groups()
    mtp_draft_name = "model.mtp.0.linear_attn"
    low_index_draft_name = "draft.model.layers.0.linear_attn"
    state_spec = next(iter(groups[2].kv_cache_specs.values()))
    groups.append(_group([mtp_draft_name], state_spec, MambaManager, enable_prefix_caching=True))
    groups.append(
        with_draft_layers(
            _group([low_index_draft_name], state_spec, MambaManager, enable_prefix_caching=True),
            (low_index_draft_name,),
        )
    )
    runtime = _runtime()
    cost = get_qwen4_exp_pool_bytes_per_block(groups)
    config = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * cost)
    layout = plan_layerwise_cache_reuse(config, runtime)
    assert layout is not None
    assert mtp_draft_name not in layout.reused_cache_names
    assert low_index_draft_name not in layout.reused_cache_names
    assert layout.draft_entry_names == {mtp_draft_name, low_index_draft_name}


def test_unregistered_model_keeps_native_placement():
    groups = _groups()
    runtime = _runtime(model_type="unregistered")
    config = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * get_qwen4_exp_pool_bytes_per_block(groups))
    original = deepcopy(config.kv_cache_tensors)
    assert plan_layerwise_cache_reuse(config, runtime) is None
    assert config.kv_cache_tensors == original


def test_qwen4_layerwise_reuse_allocates_through_unified_path(monkeypatch):
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend
    from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2

    groups = _groups()
    runtime = _runtime(buffers=2)
    native = get_qwen4_exp_kv_cache_config(runtime, groups, 3 * get_qwen4_exp_pool_bytes_per_block(groups))
    layout = plan_layerwise_cache_reuse(native, runtime)
    assert layout is not None
    worker_config = apply_layerwise_kv_cache_plan(native, runtime.kv_transfer_config, layout)

    specs = get_layerwise_kv_cache_specs(worker_config)
    layers = {}
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            backend = PleShortConvAttentionBackend if spec.tp_replicated else AscendGDNAttentionBackend
        elif isinstance(spec, MLAAttentionSpec) or spec.head_size_v == 0:
            backend = AscendQSAIndexerBackend
        else:
            backend = AscendQSABackend
        layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)

    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})

    block_sizes = [
        128 if g.manager_cls is FullAttentionManager else g.block_size for g in worker_config.kv_cache_groups
    ]
    caches = attn_utils_v2.allocate_kv_cache_main(
        worker_config,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        block_sizes,
    )
    assert set(caches) == set(specs)

    def _first_tensor(cache):
        return cache[0] if isinstance(cache, (list, tuple)) else cache

    # Every layer view must live inside the single unified backing allocation.
    assert len({_first_tensor(cache).untyped_storage().data_ptr() for cache in caches.values()}) == 1

    # Rotated layers sharing a zero-stride slot must alias the exact same byte window.
    shared_slot = next(
        tensor for tensor in worker_config.kv_cache_tensors if len(tensor.layers) >= 2 and tensor.layer_stride == 0
    )
    first_t = _first_tensor(caches[shared_slot.layers[0]])
    second_t = _first_tensor(caches[shared_slot.layers[1]])
    assert first_t.data_ptr() == second_t.data_ptr()
    first_t[0].fill_(7)
    assert torch.all(second_t[0] == 7)

    # Resident caches (PLE / raw) must stay disjoint from rotated slots.
    ple_t = _first_tensor(caches["model.layers.1.ple"])
    assert ple_t.data_ptr() != first_t.data_ptr()
    assert torch.count_nonzero(ple_t) == 0
