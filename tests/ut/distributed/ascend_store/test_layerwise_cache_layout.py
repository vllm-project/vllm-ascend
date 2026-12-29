# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.attention.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    LayerwiseCachePlanner,
    apply_layerwise_budget,
    get_cache_reuse_policy,
    get_layerwise_offload_config,
    plan_layerwise_cache_reuse,
    validate_layerwise_plan,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    CacheReusePolicy,
    LayerwiseCacheConfig,
    allocate_cache_backing,
    apply_layerwise_kv_cache_plan,
    get_cache_layer_indices,
    get_cache_views,
    get_layerwise_reuse_layout,
    get_physical_layer_index,
)
from vllm_ascend.models import deepseek_v4, glm5next, kimi_k3


def _group(names, spec, manager_cls=FullAttentionManager, **params):
    return KVCacheGroup.from_layers({name: manager_cls.layer_config(spec, **params) for name in names})


def _native_config(groups, num_blocks=3):
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * spec.page_size_bytes,
                layers=[name],
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
            for group in groups
            for name, spec in group.kv_cache_specs.items()
        ],
    )


def _runtime(num_layers, num_buffers, package=glm5next, **extra):
    if package == "glm_loop_text":
        from vllm_ascend.models.glm54.model import Glm54ForCausalLM

        policy_fn = Glm54ForCausalLM.get_ascend_cache_reuse_policy
    else:
        policy_fn = getattr(package, "get_ascend_cache_reuse_policy", None) or package.get_cache_reuse_policy

    class Target:
        get_ascend_cache_reuse_policy = staticmethod(policy_fn)

    return SimpleNamespace(
        model_config=SimpleNamespace(
            get_total_num_hidden_layers=lambda: num_layers,
            architectures=["Target"],
            registry=SimpleNamespace(resolve_model_cls=lambda *_: (Target, "Target")),
        ),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "backend": "memcache",
                "use_layerwise": True,
                "layerwise_num_shared_buffers": num_buffers,
                **extra,
            },
        ),
    )


def _plan(config, runtime, rules):
    return LayerwiseCachePlanner(
        config,
        runtime,
        runtime.kv_transfer_config.kv_connector_extra_config,
        reuse_policy=CacheReusePolicy(spec_reuse_rules=rules),
    ).build()


def _attention_spec(dtype=torch.int8, head_size=8):
    return AttentionSpec(block_size=2, num_kv_heads=1, head_size=head_size, head_size_v=head_size, dtype=dtype)


def test_default_layout_keeps_native_buffers():
    settings = LayerwiseCacheConfig.parse(27)
    assert settings.num_shared_buffers is None
    assert settings.num_prefetch_layers == 8
    assert settings.independent_layers == [0]
    names = [f"model.layers.{index}.self_attn" for index in range(27)]
    config = _native_config([_group(names, _attention_spec())])
    runtime = _runtime(27, None)
    runtime.model_config.registry.resolve_model_cls = lambda *_: pytest.fail("reuse disabled")
    assert plan_layerwise_cache_reuse(config, runtime) is None


def test_reuse_layout_matches_round_robin_buffer_assignments():
    names = [f"model.layers.{index}.self_attn" for index in range(27)]
    config = _native_config([_group(names, _attention_spec())])
    runtime = _runtime(27, 6)
    layout = _plan(config, runtime, {AttentionSpec: True})
    assert layout.prefetch_layer_map[7] == (1,)
    assert layout.prefetch_layer_map[8] == (2,)
    assert [tensor.layers for tensor in layout.kv_cache_tensors][:3] == [[names[0]], names[1::6], names[2::6]]
    assert sorted(name for tensor in layout.kv_cache_tensors for name in tensor.layers) == sorted(names)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([3, 5, 10], [3, 5, 10]),
        ([-1], [26]),
        ([1, 4], [1, 4]),
        ("all", list(range(27))),
    ],
)
def test_independent_layer_parsing(value, expected):
    layout = LayerwiseCacheConfig.parse(27, {"layerwise_independent_layers": value})

    assert layout.independent_layers == expected


def test_invalid_layout_config_is_rejected():
    with pytest.raises(TypeError):
        LayerwiseCacheConfig.parse(27, {"layerwise_num_shared_buffers": True})
    with pytest.raises(ValueError):
        LayerwiseCacheConfig.parse(27, {"layerwise_num_shared_buffers": 0})
    with pytest.raises(TypeError):
        LayerwiseCacheConfig.parse(27, {"layerwise_independent_layers": 27})
    with pytest.raises(TypeError):
        LayerwiseCacheConfig.parse(27, {"layerwise_independent_layers": "1,4"})


def test_prefetch_count_can_be_overridden():
    layout = LayerwiseCacheConfig.parse(
        27,
        {
            "layerwise_num_shared_buffers": 6,
            "layerwise_prefetch_layers": 3,
        },
    )

    assert layout.num_prefetch_layers == 3


def test_reuse_config_is_scoped_to_layerwise_backend_connector():
    ascend_store_config = {
        "backend": "memcache",
        "use_layerwise": True,
        "layerwise_num_shared_buffers": 2,
    }
    multi_config = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "OtherConnector",
                    "kv_connector_extra_config": {"use_layerwise": True},
                },
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": ascend_store_config,
                },
            ]
        },
    )
    unsupported = SimpleNamespace(
        kv_connector="AscendStoreConnector",
        kv_connector_extra_config={"backend": "mooncake", "use_layerwise": True},
    )
    not_opted_in = SimpleNamespace(
        kv_connector="AscendStoreConnector",
        kv_connector_extra_config={"backend": "memcache"},
    )

    assert get_layerwise_offload_config(multi_config) is ascend_store_config
    multi_config.kv_connector_extra_config["connectors"][1]["kv_role"] = "kv_producer"
    for role in ("kv_consumer", "kv_both"):
        multi_config.kv_role = role
        with pytest.raises(AssertionError, match="requires kv_role=kv_producer"):
            get_layerwise_offload_config(multi_config)
    for connector_name in (
        "AscendStoreConnector",
        "MooncakeConnectorStoreV1",
    ):
        direct_config = SimpleNamespace(
            kv_connector=connector_name,
            kv_role="kv_producer",
            kv_connector_extra_config=ascend_store_config,
        )
        assert get_layerwise_offload_config(direct_config) is ascend_store_config
        for role in ("kv_consumer", "kv_both"):
            direct_config.kv_role = role
            with pytest.raises(AssertionError, match="requires kv_role=kv_producer"):
                get_layerwise_offload_config(direct_config)
    assert get_layerwise_offload_config(unsupported) is None
    assert get_layerwise_offload_config(not_opted_in) is None


@pytest.mark.parametrize(
    ("layer_name", "expected"),
    [
        ("model.mtp.0.self_attn", 4),
        ("mtp.layers.0.self_attn", 4),
        ("model.mtp.layers.1.self_attn", 5),
        ("model.layers.4.self_attn", 4),
        ("notlayers.2.model.layers.3.attn", 2),
    ],
)
def test_physical_layer_index_supports_mtp_names(
    layer_name,
    expected,
):
    assert get_physical_layer_index(layer_name, 4) == expected


def test_glm_loop_mtp_cache_ownership_sets_execution_order():
    target = "language_model.model.layers.78.self_attn.attn"
    target_indexer = "language_model.model.layers.78.self_attn.indexer.k_cache"
    draft = "mtp.model.layers.78.self_attn.attn"
    draft_indexer = "mtp.model.layers.78.self_attn.indexer.k_cache"
    next_draft = "model.layers.79.self_attn.attn"
    indexer_spec = AscendSFAIndexerCacheSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.int8)
    specs = {
        target: SimpleNamespace(is_draft=False),
        target_indexer: indexer_spec,
        draft_indexer: indexer_spec,
        draft: SimpleNamespace(is_draft=True),
        next_draft: SimpleNamespace(is_draft=True),
        "model.mtp.0.self_attn.attn": SimpleNamespace(is_draft=True),
        "model.mtp.layers.1.self_attn.attn": SimpleNamespace(is_draft=True),
        "model.layers.77.self_attn.attn": SimpleNamespace(is_draft=True),
    }

    hf_config = SimpleNamespace(loop_physical_num_hidden_layers=78)
    expected = {
        target: 78,
        target_indexer: 78,
        draft: 106,
        draft_indexer: 106,
        next_draft: 107,
        "model.mtp.0.self_attn.attn": 106,
        "model.mtp.layers.1.self_attn.attn": 107,
        "model.layers.77.self_attn.attn": 77,
    }
    indices = get_cache_layer_indices(specs, 106, hf_config)
    assert indices == expected
    assert list(indices) == list(specs)


def test_pp_stage_uses_global_independent_layers():
    names = [f"model.layers.{index}.attn" for index in range(4, 8)]
    config = _native_config([_group(names, _attention_spec())])
    runtime = _runtime(8, 1, layerwise_independent_layers=[0, 6])
    layout = _plan(config, runtime, {AttentionSpec: True})
    assert layout.layers == (4, 5, 6, 7)
    assert layout.independent_layers == [6]
    assert layout.prefetch_layer_map == {5: (4,), 7: (5,)}


@pytest.mark.parametrize("num_buffers", [None, 6])
@pytest.mark.parametrize("package", [glm5next, deepseek_v4])
def test_no_reuse_preserves_native_descriptors(num_buffers, package):
    state = MambaSpec(block_size=2, shapes=((4,),), dtypes=(torch.int8,))
    names = [f"model.layers.{index}.state" for index in range(6)]
    config = _native_config([_group(names, state, MambaManager, enable_prefix_caching=True)])
    original_tensors = tuple(config.kv_cache_tensors)
    assert plan_layerwise_cache_reuse(config, _runtime(6, num_buffers, package)) is None
    assert tuple(config.kv_cache_tensors) == original_tensors


@pytest.mark.parametrize("model_type", [None, "unknown", "deepseek_v41", "glm5_next"])
def test_text_type_alone_cannot_enable_reuse(model_type):
    model = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))
    assert get_cache_reuse_policy(SimpleNamespace(model_config=model)) is None


def test_v4_swa_reuse_requires_an_explicit_layout_rule():
    policy = get_cache_reuse_policy(_runtime(24, 3, deepseek_v4))
    assert policy is not None
    swa = AscendSlidingWindowMLASpec(
        block_size=128, num_kv_heads=1, head_size=512, dtype=torch.bfloat16, sliding_window=128
    )
    assert LayerwiseCachePlanner.can_reuse_spec(swa, policy.spec_reuse_rules, manager_cls=SlidingWindowManager)
    for manager in (SlidingWindowManager, DFlashSlidingWindowManager):
        assert not LayerwiseCachePlanner.can_reuse_spec(_attention_spec(), {AttentionSpec: True}, manager_cls=manager)


def test_kimi_k3_reuse_policy():
    policy = get_cache_reuse_policy(_runtime(24, 3, kimi_k3))
    assert policy is not None
    assert policy.supported_backends == ("memcache",)
    mla = MLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    assert LayerwiseCachePlanner.can_reuse_spec(mla, policy.spec_reuse_rules)
    assert not LayerwiseCachePlanner.can_reuse_spec(_attention_spec(), policy.spec_reuse_rules)


def test_kimi_k3_rotates_mla_and_kda_but_keeps_layer_zero_and_draft_resident():
    mla = AscendMLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    kda = MambaSpec(
        block_size=2,
        shapes=((2, 4), (1, 2, 2)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    # Each group of four target layers contains three KDA layers followed by one MLA layer.
    layers = [f"language_model.model.layers.{i}.self_attn" for i in range(24)]
    attention = [f"{name}.attn" for name in layers[3::4]]
    draft = "model.layers.24.self_attn.attn"
    groups = [_group([*attention, draft], mla)]
    groups.extend(_group(layers[i::4], kda, MambaManager, enable_prefix_caching=True) for i in range(3))
    layout = plan_layerwise_cache_reuse(_native_config(groups), _runtime(24, 3, kimi_k3))

    assert layout is not None
    assert layout.draft_entry_names == {draft}
    assert layout.reused_cache_names.isdisjoint({layers[0], draft})
    assert layout.prefetch_layer_map[13] == (1,)
    assert layout.prefetch_layer_map[15] == (3,)


@pytest.mark.parametrize("num_blocks", [1, 3])
def test_registered_glm_reuse_preserves_resident_components_and_native_views(num_blocks):
    names = [f"model.layers.{index}.self_attn.attn" for index in range(4)]
    indexer_names = [f"model.layers.{index}.self_attn.indexer.k_cache" for index in (1, 2, 3)]
    draft = "model.mtp.0.self_attn.attn"
    main = AscendMLAAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, model_version="glm5_next"
    )
    indexer = replace(main, head_size=4, tokens_per_state=2)
    config = _native_config(
        [
            _group(names + [draft], main),
            _group(indexer_names, indexer),
        ],
        num_blocks,
    )
    runtime = _runtime(4, 1)
    layout = plan_layerwise_cache_reuse(config, runtime)
    assert layout is not None
    assert layout.draft_entry_names == {draft}
    assert layout.reused_cache_names == set(names[1:])
    assert layout.prefetch_layer_map == {2: (1,), 3: (2,)}
    assert set(layout.cache_view_sizes) == set(names + indexer_names + [draft])
    specs = dict.fromkeys(names + [draft], main) | dict.fromkeys(indexer_names, indexer)
    native_views = get_cache_views(config, specs)
    assert layout.cache_view_sizes == {name: end - start for name, (_, start, end) in native_views.items()}
    worker_config = apply_layerwise_kv_cache_plan(config, runtime.kv_transfer_config, layout)
    assert get_layerwise_reuse_layout(worker_config) is layout
    assert get_layerwise_reuse_layout(config) is None
    allocated_sizes: list[int] = []

    def allocate(size):
        allocated_sizes.append(size)
        return torch.empty(size, dtype=torch.uint8)

    tensors = allocate_cache_backing(worker_config, specs, allocate, layout.cache_view_sizes)
    # Independent layer, one rotating slot, and the persistent MTP cache.
    expected_bytes = num_blocks * (3 * main.page_size_bytes + 3 * indexer.page_size_bytes)
    assert allocated_sizes == [expected_bytes]
    assert tensors[names[1]] is tensors[names[2]] is tensors[names[3]]
    offsets = {tensors[name].data_ptr() for name in [names[0], names[1], draft, *indexer_names]}
    assert len(offsets) == 6


def test_layout_resolves_two_source_dependencies_on_one_target_layer():
    attention = _attention_spec()
    state = MambaSpec(block_size=2, shapes=((attention.page_size_bytes,),), dtypes=(torch.int8,))
    attn_names = ["model.layers.0.attn", "model.layers.2.attn"]
    state_names = ["model.layers.1.state", "model.layers.2.state"]
    config = _native_config([_group(attn_names, attention), _group(state_names, state, MambaManager)])
    layout = _plan(config, _runtime(3, 1, layerwise_independent_layers=[]), {AttentionSpec: True, MambaSpec: True})
    assert layout.prefetch_layer_map == {2: (0, 1)}
    assert set(layout.kv_cache_tensors[0].layers) == set(attn_names + state_names)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"size": 1}, "exceeds its backing"),
        ({"block_stride": 0}, "positive block strides"),
        ({"offset": 1}, "is not aligned"),
    ],
)
def test_invalid_native_view_is_rejected(changes, message):
    names = [f"model.layers.{index}.attn" for index in range(3)]
    config = _native_config([_group(names, _attention_spec(torch.float16))])
    config.kv_cache_tensors[-1] = replace(config.kv_cache_tensors[-1], **changes)
    with pytest.raises(ValueError, match=message):
        _plan(config, _runtime(3, 1), {AttentionSpec: True})


def test_worker_rejects_layerwise_plan_drift():
    runtime = _runtime(4, 1)
    spec = AscendMLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    native = _native_config([_group(names, spec)])
    native.kv_transfer_config = runtime.kv_transfer_config
    layout = plan_layerwise_cache_reuse(native, runtime)
    assert layout is not None
    validate_layerwise_plan(native, None)
    with pytest.raises(RuntimeError, match="planner=None"):
        validate_layerwise_plan(native, layout)

    config = apply_layerwise_budget(runtime, native)
    validate_layerwise_plan(config, plan_layerwise_cache_reuse(config, runtime))
    with pytest.raises(RuntimeError, match="worker=None"):
        validate_layerwise_plan(config, None)
    first, *rest = layout.kv_cache_tensors
    for change, message in [
        ({"size": first.size + 1}, "backing mismatch"),
        ({"offset": first.offset + 1}, "layout mismatch"),
    ]:
        changed = replace(layout, kv_cache_tensors=(replace(first, **change), *rest))
        with pytest.raises(RuntimeError, match=message):
            validate_layerwise_plan(config, changed)
    with pytest.raises(RuntimeError, match="layout mismatch"):
        validate_layerwise_plan(config, replace(layout, prefetch_layer_map={3: (1,)}))


@pytest.mark.parametrize(
    ("window_layers", "buffers", "expected"),
    [
        ((78, 58, 59, 60, 55), 4, {5: (1,), 78: (55,)}),
        # The second layer-78 entry cannot overwrite the first, even with an intervening writer.
        ((78, 55, 78), 1, {2: (1,), 78: (55,)}),
    ],
)
def test_glm54_window_writers_follow_execution_order(window_layers, buffers, expected):
    # Each native view pairs an early full-attention layer with a later window.
    full = [f"model.layers.{i + 1}.attn" for i in range(len(window_layers))]
    window = [f"model.layers.{layer}.window_{i}" for i, layer in enumerate(window_layers)]
    spec = AscendMLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    config = _native_config(
        [_group(full, spec), _group(window, spec, SlidingWindowManager, sliding_window=2)],
        num_blocks=1,
    )
    page = spec.page_size_bytes
    config.kv_cache_tensors = [
        KVCacheTensor(size=len(full) * page, layers=[name], offset=i * page, layer_stride=0, block_stride=page)
        for entries in (full, window)
        for i, name in enumerate(entries)
    ]
    layout = plan_layerwise_cache_reuse(config, _runtime(106, buffers, "glm_loop_text"))
    assert layout is not None
    assert layout.prefetch_layer_map == expected
    if window_layers[0] == window_layers[-1]:
        assert not any({window[0], window[-1]} <= set(t.layers) for t in layout.kv_cache_tensors)
