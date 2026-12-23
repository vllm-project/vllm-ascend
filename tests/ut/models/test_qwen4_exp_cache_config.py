# mypy: disable-error-code="operator, union-attr"
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.model_executor.models import ModelRegistry
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, KVCacheSpec, MambaSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    legacy_group_view,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.qwen4_exp.cache_config import (
    DRAFT,
    DRAFT_PRIVATE,
    GDN,
    HIDDEN,
    PLE,
    _merge_mamba_state_groups,
    _merge_qsa_composite_groups,
    _prepare_qsa_composite_groups,
    build_qwen4_kv_cache_layout,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_kv_cache_groups,
    get_qwen4_exp_pool_bytes_per_block,
    make_slab_view,
)
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


def _groups() -> list[KVCacheGroupSpec]:
    # Match vLLM alignment: 256 tokens cover the full 33KiB GDN page.
    sources = [
        "model.layers.11.self_attn",
        "model.layers.47.self_attn",
        "model.mtp.layers.48.self_attn",
    ]
    main = FullAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=64,
        head_size_v=64,
        dtype=torch.bfloat16,
    )
    raw = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    compressed = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    gdn = MambaSpec(
        block_size=128,
        shapes=((64, 4), (128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
    )
    ple = MambaSpec(
        block_size=128,
        shapes=((128, 5),),
        dtypes=(torch.bfloat16,),
        tp_replicated=True,
    )
    hidden = HiddenStateCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    raw_sources = [sources[2], sources[0], sources[1]]
    compressed_sources = [sources[1], sources[2], sources[0]]
    return [
        KVCacheGroupSpec(
            [f"{source}.attn" for source in sources],
            main,
        ),
        KVCacheGroupSpec(
            [f"{source}.indexer.raw_key_cache" for source in raw_sources],
            raw,
        ),
        KVCacheGroupSpec(
            [f"{source}.indexer.compressed_key_cache" for source in compressed_sources],
            compressed,
        ),
        KVCacheGroupSpec(
            [
                "model.layers.0.linear_attn",
                "model.layers.1.linear_attn",
            ],
            gdn,
        ),
        KVCacheGroupSpec(["model.ple"], ple),
        KVCacheGroupSpec(["model.cache_only_layers.0"], hidden),
    ]


def _ungrouped_qwen_specs() -> dict[str, KVCacheSpec]:
    main = FullAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=64,
        head_size_v=64,
        dtype=torch.bfloat16,
    )
    raw = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    compressed = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    gdn = LegacyMambaSpec(
        block_size=128,
        shapes=((64, 4), (128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        mamba_cache_mode="align",
        num_speculative_blocks=3,
    )
    ple = LegacyMambaSpec(
        block_size=128,
        shapes=((128, 5),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
        num_speculative_blocks=3,
        tp_replicated=True,
    )
    specs: dict[str, KVCacheSpec] = {}
    for index in range(13):
        source = f"model.layers.{index * 4 + 3}.self_attn"
        # Deliberately register the compressed owner first: grouping must
        # still choose the main attention spec as the scheduler representative.
        specs[f"{source}.indexer.compressed_key_cache"] = compressed
        specs[f"{source}.indexer.raw_key_cache"] = raw
        specs[f"{source}.attn"] = main
    for index in range(48):
        if index % 4 != 3:
            specs[f"model.layers.{index}.linear_attn"] = gdn
    specs["model.ple"] = ple
    assert len(specs) == 76
    return specs


@pytest.fixture
def bf16_alignment_groups() -> list[KVCacheGroupSpec]:
    groups = _groups()
    groups[1] = KVCacheGroupSpec(groups[1].layer_names, replace(groups[1].kv_cache_spec, head_size=36))
    return groups


@pytest.mark.parametrize("num_blocks", [4035, 4036])
def test_bf16_qsa_slot_alignment(bf16_alignment_groups: list[KVCacheGroupSpec], num_blocks: int) -> None:
    groups = bf16_alignment_groups
    layout = build_qwen4_kv_cache_layout(groups, num_blocks=num_blocks)
    assert layout is not None
    end = layout.region("r5").end
    assert end % 128 == (64 if num_blocks % 2 else 0)
    assert layout.slot_backing_size == end + (-end % 128)
    for name in groups[0].layer_names:
        base, region = layout.owner_region(layout.owner(name))
        assert (base + region.offset) % 128 == 0
        assert region.block_stride == 65536
    assert layout.backing_size == layout.slot_count * layout.slot_backing_size


def test_block_packed_states_have_disjoint_components_and_aligned_kv_pages() -> None:
    layout = build_qwen4_kv_cache_layout(_groups(), num_blocks=3)
    assert layout is not None
    assert layout.slot_count == 3
    conv, ssm = layout.region("r1"), layout.region("r2")
    assert conv.block_stride == ssm.block_stride == 65536
    assert ssm.offset == conv.page_size_bytes
    occupied = []
    for block in range(3):
        for region in (conv, ssm):
            start = region.offset + block * region.block_stride
            occupied.append((start, start + region.page_size_bytes))
    occupied.sort()
    assert all(left[1] <= right[0] for left, right in zip(occupied, occupied[1:]))
    assert layout.region("r4").offset >= occupied[-1][1]
    assert layout.region("r5").offset >= layout.region("r4").end
    assert layout.slot_backing_size >= layout.region("r5").end

    for slot, source in enumerate(
        [
            "model.layers.11.self_attn",
            "model.layers.47.self_attn",
            "model.mtp.layers.48.self_attn",
        ]
    ):
        assert layout.owner(f"{source}.attn").slot == slot
        assert layout.owner(f"{source}.indexer.raw_key_cache").slot == slot
        assert layout.owner(f"{source}.indexer.compressed_key_cache").slot == slot
    assert layout.owner("model.layers.0.linear_attn").role == GDN
    assert layout.owner("model.ple").role == PLE
    assert layout.owner("model.cache_only_layers.0").role == HIDDEN


def test_qwen4_cache_views_are_contiguous_and_advanced_index_is_bounded() -> None:
    num_blocks = 3
    layout = build_qwen4_kv_cache_layout(
        _groups(),
        num_blocks=num_blocks,
    )
    assert layout is not None
    backing = torch.zeros(layout.slot_backing_size, dtype=torch.int8)

    def view(region_name: str, shape: tuple[int, ...]) -> torch.Tensor:
        return make_slab_view(
            backing,
            dtype=torch.bfloat16,
            num_blocks=num_blocks,
            item_shape=shape,
            storage_offset=layout.region(region_name).offset,
            block_stride=layout.region(region_name).block_stride,
        )

    views = {
        "raw": view("r4", (8, 1, 32)),
        "compressed": view("r5", (64, 1, 32)),
        "gdn_conv": view("r1", (64, 4)),
        "gdn_ssm": view("r2", (128, 128)),
    }
    region_for_view = {
        "raw": "r4",
        "compressed": "r5",
        "gdn_conv": "r1",
        "gdn_ssm": "r2",
    }
    storage_ptr = backing.untyped_storage().data_ptr()
    for name, slab in views.items():
        region = layout.region(region_for_view[name])
        assert slab.untyped_storage().data_ptr() == storage_ptr
        assert slab[0].is_contiguous()
        assert slab.is_contiguous() == (region.block_stride == slab[0].numel() * slab.element_size())
        assert slab.storage_offset() * slab.element_size() == region.offset
        assert slab.stride(0) * slab.element_size() == region.block_stride
        assert slab[0].numel() * slab.element_size() <= region.page_size_bytes

    packed = [
        make_slab_view(
            backing,
            dtype=torch.bfloat16,
            num_blocks=num_blocks,
            item_shape=(128, 1, 64),
            storage_offset=layout.region("r0").offset + offset,
            block_stride=layout.region("r2").block_stride,
        )
        for offset in (0, 16384)
    ]
    keys, values = packed
    assert not keys.is_contiguous() and not values.is_contiguous()
    assert keys.stride(0) * keys.element_size() == layout.region("r2").block_stride
    keys[1].fill_(7)
    values[1].fill_(11)
    ssm = views["gdn_ssm"]
    assert torch.all(views["gdn_conv"][1] == 7)
    assert torch.all(ssm[1].flatten()[:7936] == 7)
    assert torch.all(ssm[1].flatten()[7936:16128] == 11)
    assert torch.count_nonzero(ssm[1].flatten()[16128:]) == 0
    assert torch.count_nonzero(ssm[[0, 2]]) == 0
    ssm.zero_()
    views["gdn_conv"].zero_()

    views["gdn_ssm"][:, 0, 0] = torch.tensor(
        [1, 2, 3],
        dtype=torch.bfloat16,
    )
    selected = views["gdn_ssm"][torch.tensor([0, 2])]
    assert selected.shape == (2, 128, 128)
    assert selected.numel() == 2 * 128 * 128
    assert selected.is_contiguous()
    assert selected.untyped_storage().data_ptr() != storage_ptr
    assert selected.untyped_storage().nbytes() == (selected.numel() * selected.element_size())
    assert selected[:, 0, 0].tolist() == [1, 3]
    views["gdn_ssm"][:, 0, 0] = 0

    views["raw"][1, 3, 0, 7] = 17
    for name, slab in views.items():
        if name != "raw":
            assert torch.count_nonzero(slab).item() == 0


def test_main_planner_uses_one_shared_backing_geometry() -> None:
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=3,
                prefix_cache_retention_interval=None,
            )
        ),
        _groups(),
        10**9,
    )
    assert config is not None
    assert config.num_blocks == 3
    layout = build_qwen4_kv_cache_layout(
        config.kv_cache_groups,
        num_blocks=3,
    )
    assert layout is not None
    role_tensors = config.kv_cache_tensors[:4]
    ple_tensor = config.kv_cache_tensors[4]
    hidden_tensor = config.kv_cache_tensors[5]
    expected_backing_size = layout.slot_count * layout.slot_backing_size
    assert all(tensor.size == expected_backing_size for tensor in role_tensors)
    assert [tensor.offset for tensor in role_tensors] == [
        layout.region(name).offset for name in ("r0", "r4", "r5", "r1")
    ]
    assert all(tensor.layer_stride == layout.slot_backing_size for tensor in role_tensors)
    assert ple_tensor.layers == ["model.ple"]
    assert ple_tensor.size == 3 * 128 * 5 * 2
    assert ple_tensor.block_stride == 128 * 5 * 2
    assert ple_tensor.offset == 0
    assert hidden_tensor.layers == ["model.cache_only_layers.0"]
    assert hidden_tensor.size == 49152


def _allocate_mrv2_kv_cache(
    config,
    monkeypatch,
    *,
    use_main: bool = False,
    kernel_block_sizes: list[int] | None = None,
    kv_transfer_config=None,
):
    """Allocate and materialize Qwen4Exp cache views through MRV2 only."""
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _: False)
    block_sizes = kernel_block_sizes or [128] * len(config.kv_cache_groups)
    backend = SimpleNamespace(
        full_cls_name=lambda: "qwen-cache-test",
        get_supported_kernel_block_sizes=lambda _spec: block_sizes,
        get_supported_kernel_block_sizes_for_layers=lambda _spec, _names: block_sizes,
        get_kv_cache_shape=lambda num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto": (
            2,
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
        ),
    )
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: backend, num_heads=1)
        for group in config.kv_cache_groups
        for name in group.layer_names
    }
    monkeypatch.setattr(
        attn_utils_v2,
        "get_layers_from_vllm_config",
        lambda *_: layers,
    )
    raw = attn_utils_v2._allocate_kv_cache(config, {}, torch.device("cpu"))
    if use_main:
        with monkeypatch.context() as local_patch:
            local_patch.setattr(attn_utils_v2, "_allocate_kv_cache", lambda *_, **__: raw)
            caches = attn_utils_v2.allocate_kv_cache_main(
                config,
                torch.device("cpu"),
                KVCacheLayout.BLNHC,
                block_sizes,
            )
    else:
        groups = [
            SimpleNamespace(
                kernel_block_size=None,
                kv_cache_group_id=i,
                kv_cache_spec=group.kv_cache_spec,
                layer_names=group.layer_names,
                backend=backend,
            )
            for i, group in enumerate(config.kv_cache_groups)
        ]
        caches = attn_utils_v2._reshape_kv_cache_v2(
            groups,
            raw,
            "auto",
            block_sizes,
            {},
            config,
        )
    layout = build_qwen4_kv_cache_layout(
        config.kv_cache_groups,
        config.num_blocks,
    )
    return raw, caches, layout


@pytest.mark.parametrize("use_main", [False, True])
def test_runner_materializes_three_recover_views_without_aliasing(monkeypatch, use_main):
    groups = _groups()
    layer = "model.layers.0.linear_attn"
    group = next(group for group in groups if layer in group.layer_names)
    gdn = group.kv_cache_spec
    # Each replay row holds a value delta, a key and one decay scalar.
    replay_shape = (1, 4, sum(gdn.shapes[1]) + 1)
    group.kv_cache_spec = replace(gdn, shapes=(*gdn.shapes, replay_shape), dtypes=(*gdn.dtypes, torch.float32))
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    assert config is not None
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch, use_main=use_main)
    assert layout is not None
    assert layout.owner(layer).role == GDN
    assert layout.owner("model.ple").role == PLE
    slot, conv, checkpoint, replay = (layout.region(name) for name in ("r0", "r1", "r2", "r3"))
    assert checkpoint.offset + checkpoint.page_size_bytes <= replay.offset
    assert replay.offset + replay.page_size_bytes <= slot.page_size_bytes

    views = caches[layer]
    assert views[2].dtype == torch.float32
    for view, region in zip(views, (conv, checkpoint, replay), strict=True):
        assert view.stride(0) * view.element_size() == region.block_stride == slot.block_stride
        assert view.storage_offset() * view.element_size() == region.offset
        view.zero_()

    # Write all three middle pages before checking for overlap and changes to their neighbors.
    values = (2, 3, 7.5)
    for view, value in zip(views, values, strict=True):
        view[1].fill_(value)
    for view, value in zip(views, values, strict=True):
        assert torch.all(view[1] == value)
        assert torch.count_nonzero(view[0]) == torch.count_nonzero(view[2]) == 0


@pytest.mark.parametrize("runner_kind", ["v2", "v2_main"])
@pytest.mark.parametrize("with_kv_transfer", [False, True])
def test_runner_materializes_packed_kv_and_contiguous_ssm_views(monkeypatch, runner_kind, with_kv_transfer) -> None:
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=3,
                prefix_cache_retention_interval=None,
            )
        ),
        _groups(),
        10**9,
    )
    assert config is not None
    raw, caches, layout = _allocate_mrv2_kv_cache(
        config,
        monkeypatch,
        use_main=runner_kind == "v2_main",
        kv_transfer_config=(
            KVTransferConfig(kv_connector="MooncakeConnector", kv_role="kv_both") if with_kv_transfer else None
        ),
    )
    # Every physical byte is represented once by the planner, including the
    # single PLE and hidden banks outside the shared slot backing.
    allocations = {t.untyped_storage().data_ptr(): t.numel() for t in raw.values()}
    assert sum(allocations.values()) == config.num_blocks * get_qwen4_exp_pool_bytes_per_block(config.kv_cache_groups)
    assert layout is not None

    shared_names = [owner.layer_name for owner in layout.owners if owner.role not in (HIDDEN, PLE)]
    backing = raw[shared_names[0]]
    assert isinstance(backing, torch.Tensor)
    assert all(raw[name] is backing for name in shared_names)
    if with_kv_transfer:
        assert all(t.data_ptr() % (2 * 1024 * 1024) == 0 for t in raw.values())
    assert raw["model.cache_only_layers.0"] is not backing

    expected_regions = {
        "model.layers.0.linear_attn": ("r1", "r2"),
        "model.layers.1.linear_attn": ("r1", "r2"),
    }
    for layer_name, region_names in expected_regions.items():
        owner = layout.owner(layer_name)
        states = caches[layer_name]
        assert isinstance(states, list)
        assert len(states) == len(region_names)
        for state, region_name in zip(
            states,
            region_names,
            strict=True,
        ):
            region = layout.region(region_name)
            assert state[0].is_contiguous()
            assert not state.is_contiguous()
            assert state.storage_offset() * state.element_size() - backing.storage_offset() == (
                owner.slot * layout.slot_backing_size + region.offset
            )
            assert state.stride(0) * state.element_size() == region.block_stride
            assert state.untyped_storage().data_ptr() == (backing.untyped_storage().data_ptr())
            assert state[0].numel() * state.element_size() <= region.page_size_bytes

    ple = caches["model.ple"][0]
    assert ple.is_contiguous()
    assert ple.shape == (3, 128, 5)
    assert ple.stride(0) == 128 * 5
    assert raw["model.ple"] is not backing
    assert raw["model.ple"].numel() == ple.numel() * ple.element_size()
    # Indexed updates address only selected request blocks in the private bank.
    indices = torch.tensor([0, 2])
    selected = ple.index_select(0, indices)
    selected.fill_(7)
    ple.index_copy_(0, indices, selected)
    assert torch.all(ple[indices] == 7)
    assert torch.count_nonzero(ple[1]) == 0
    assert torch.count_nonzero(backing) == 0

    k, v = caches["model.layers.11.self_attn.attn"]
    ssm = caches["model.layers.0.linear_attn"][1]
    assert k.shape == v.shape == (6, 128, 1, 64)
    assert k.stride() == v.stride() == (16384, 64, 64, 1)
    assert v.data_ptr() - k.data_ptr() == 16384
    assert k.data_ptr() == caches["model.layers.0.linear_attn"][0].data_ptr()
    assert ssm.data_ptr() - k.data_ptr() == 512
    k[4].fill_(5)
    v[4].fill_(9)
    torch.testing.assert_close(ssm[2].flatten()[:7936], torch.full((7936,), 5, dtype=ssm.dtype))
    torch.testing.assert_close(ssm[2].flatten()[7936:16128], torch.full((8192,), 9, dtype=ssm.dtype))
    assert torch.count_nonzero(ssm[:2]) == 0

    raw_qsa = caches["model.layers.11.self_attn.indexer.raw_key_cache"]
    assert raw_qsa.shape == (3, 8, 1, 32)
    assert raw_qsa.is_contiguous()

    compressed = caches["model.layers.11.self_attn.indexer.compressed_key_cache"]
    assert compressed.shape == (6, 32, 1, 32)
    assert compressed.is_contiguous()


def test_qsa_source_sets_must_match() -> None:
    groups = _groups()
    groups[1].layer_names[-1] = "model.layers.46.self_attn.indexer.raw_key_cache"
    try:
        build_qwen4_kv_cache_layout(groups, num_blocks=2)
    except ValueError as error:
        assert "one-to-one source-layer mapping" in str(error)
    else:
        raise AssertionError("mismatched QSA source owners were accepted")


def test_qsa_76_input_specs_restore_composite_block_table_lifetimes() -> None:
    specs = _ungrouped_qwen_specs()
    groups = [
        KVCacheGroupSpec(
            [name],
            spec,
            is_eagle_group=name.startswith("model.layers.51.self_attn"),
        )
        for name, spec in specs.items()
    ]
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    merged = _merge_qsa_composite_groups(
        groups,
        specs,
        *owners,
    )

    assert len(merged) == 39
    composite = [group for group in merged if any(name.endswith(".attn") for name in group.layer_names)]
    raw = [group for group in merged if any(name.endswith(".indexer.raw_key_cache") for name in group.layer_names)]
    assert len(composite) == 1
    assert len(composite[0].layer_names) == 26
    assert sum(name.endswith(".attn") for name in composite[0].layer_names) == 13
    assert sum(name.endswith(".indexer.compressed_key_cache") for name in composite[0].layer_names) == 13
    first_composite_spec = next(iter(composite[0].kv_cache_spec.kv_cache_specs.values()))
    assert isinstance(first_composite_spec, FullAttentionSpec)
    assert not isinstance(first_composite_spec, MLAAttentionSpec)
    assert composite[0].is_eagle_group
    assert len(raw) == 1
    assert len(raw[0].layer_names) == 13
    assert raw[0].is_eagle_group


def test_qwen4_cache_admission_matches_shared_planner_allocation() -> None:
    specs = _ungrouped_qwen_specs()
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    groups = _merge_qsa_composite_groups(
        [KVCacheGroupSpec([name], spec) for name, spec in specs.items()],
        specs,
        *owners,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=135168, hf_config=SimpleNamespace(model_type="qwen4_exp")),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(
            block_size=specs["model.layers.3.self_attn.attn"].block_size,
            mamba_cache_mode="align",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
        ),
        max_in_flight_tokens=4096,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    required_bytes = planning._max_memory_usage_bytes_from_groups(
        AscendKVCacheConfigBuilder(),
        vllm_config,
        groups,
    )
    required_blocks = sum(
        (group.kv_cache_spec.max_memory_usage_bytes(vllm_config) + group.kv_cache_spec.page_size_bytes - 1)
        // group.kv_cache_spec.page_size_bytes
        for group in groups
    )
    planned = get_qwen4_exp_kv_cache_config(
        vllm_config,
        groups,
        required_bytes,
    )
    assert planned is not None
    assert planned.num_blocks == required_blocks
    layout = build_qwen4_kv_cache_layout(
        groups,
        num_blocks=required_blocks,
    )
    assert layout is not None
    assert layout.slot_count == 13
    assert (
        layout.slot_count * layout.slot_backing_size
        + sum(owner.spec.real_page_size_bytes * required_blocks for owner in layout.owners if owner.role == PLE)
    ) == required_bytes


def test_mamba_state_groups_merge_shares_one_block_table(monkeypatch) -> None:
    """36 GDN layers use three block tables over 13 shared slots."""
    specs = _ungrouped_qwen_specs()
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    groups = _merge_qsa_composite_groups(
        [KVCacheGroupSpec([name], spec) for name, spec in specs.items()],
        specs,
        *owners,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=135168, hf_config=SimpleNamespace(model_type="qwen4_exp")),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(
            block_size=specs["model.layers.3.self_attn.attn"].block_size,
            mamba_cache_mode="align",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
        ),
        max_in_flight_tokens=4096,
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    def is_gdn_group(group) -> bool:
        spec = group.kv_cache_spec
        members = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else [spec]
        return all(isinstance(member, MambaSpec) and len(member.shapes) == 2 for member in members)

    def required_blocks(group_list) -> int:
        return sum(
            (g.kv_cache_spec.max_memory_usage_bytes(vllm_config) + g.kv_cache_spec.page_size_bytes - 1)
            // g.kv_cache_spec.page_size_bytes
            for g in group_list
        )

    gdn_groups = [g for g in groups if is_gdn_group(g)]
    assert len(gdn_groups) == 36
    assert all(len(g.layer_names) == 1 for g in gdn_groups)
    gdn_blocks_each = required_blocks(gdn_groups[:1])

    blocks_before = required_blocks(groups)
    bytes_before = planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), vllm_config, groups)

    merged = _merge_mamba_state_groups(groups, 13)

    gdn_merged = [g for g in merged if is_gdn_group(g)]
    assert [group.layer_names for group in gdn_merged] == [
        [f"model.layers.{index}.linear_attn" for index in range(offset, 48, 4)] for offset in range(3)
    ]
    # PLE (single-shape MambaSpec) keeps its own group.
    ple_groups = [g for g in merged if isinstance(g.kv_cache_spec, MambaSpec) and len(g.kv_cache_spec.shapes) == 1]
    assert len(ple_groups) == 1
    assert len(merged) == len(groups) - 33

    blocks_after = required_blocks(merged)
    assert blocks_before - blocks_after == 33 * gdn_blocks_each

    probe = build_qwen4_kv_cache_layout(merged, num_blocks=1)
    assert probe is not None
    assert probe.slot_count == 13
    pool_block_bytes = probe.slot_count * probe.slot_backing_size + sum(
        owner.spec.real_page_size_bytes for owner in probe.owners if owner.role == PLE
    )

    bytes_after = planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), vllm_config, merged)
    assert bytes_after == blocks_after * pool_block_bytes
    assert bytes_before - bytes_after == 33 * gdn_blocks_each * pool_block_bytes

    # Every group reuses the same 13-slot backing, but its block table owns
    # distinct live IDs. Verify both the alias and the non-overlapping writes.
    layout = build_qwen4_kv_cache_layout(merged, num_blocks=3)
    assert layout is not None
    backing = torch.zeros(layout.slot_count * layout.slot_backing_size, dtype=torch.int8)
    views = []
    for group in gdn_merged:
        slots = [layout.owner(name).slot for name in group.layer_names]
        assert slots == list(range(len(group.layer_names)))
        owner = layout.owner(group.layer_names[0])
        region = layout.region("r2")
        views.append(
            make_slab_view(
                backing,
                storage_offset=owner.slot * layout.slot_backing_size + region.offset,
                num_blocks=3,
                item_shape=owner.spec.shapes[1],
                dtype=owner.spec.dtypes[1],
                block_stride=region.block_stride,
            )
        )
    assert len({view.data_ptr() for view in views}) == 1
    for block_id, view in enumerate(views):
        view[block_id].fill_(block_id + 1)
    for view in views:
        for block_id in range(3):
            torch.testing.assert_close(view[block_id], torch.full_like(view[block_id], block_id + 1))
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        merged,
        10**9,
    )
    assert config is not None
    gdn_names = {name for group in gdn_merged for name in group.layer_names}
    descriptors = [tensor for tensor in config.kv_cache_tensors if set(tensor.layers) & gdn_names]
    assert [tensor.layers for tensor in descriptors] == [group.layer_names for group in gdn_merged]
    for tensor in descriptors:
        assert tensor.offset + (len(tensor.layers) - 1) * tensor.layer_stride + region.size <= tensor.size

    raw, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    names = [group.layer_names[0] for group in gdn_merged]
    assert all(raw[name] is raw[names[0]] for name in names)
    assert raw[names[0]].numel() == 13 * layout.slot_backing_size
    states = [caches[name][1] for name in names]
    assert all(state[0].is_contiguous() and not state.is_contiguous() for state in states)
    for block_id, state in enumerate(states):
        state[block_id].fill_(block_id + 1)
    for state in states:
        for block_id in range(3):
            torch.testing.assert_close(state[block_id], torch.full_like(state[block_id], block_id + 1))


def test_state_group_packing_preserves_draft_and_state_lifetime_boundaries():
    spec = next(spec for name, spec in _ungrouped_qwen_specs().items() if name.endswith("linear_attn"))
    groups = [
        KVCacheGroupSpec(["target.0"], spec),
        KVCacheGroupSpec(["draft.0"], spec, is_eagle_group=True),
        KVCacheGroupSpec(["checkpoint.0"], replace(spec, num_prefill_checkpoint_blocks=1)),
        KVCacheGroupSpec(["target.1"], spec),
    ]
    packed = _merge_mamba_state_groups(groups, 13)
    assert [group.layer_names for group in packed] == [
        ["target.0", "target.1"],
        ["draft.0"],
        ["checkpoint.0"],
    ]
    assert [group.is_eagle_group for group in packed] == [False, True, False]
    assert _merge_mamba_state_groups(packed, 13) == packed


@pytest.mark.parametrize("cache_mode", ["align", "all"])
def test_qsa_block_alignment_reuses_vllm_for_whole_gdn_page(monkeypatch, cache_mode):
    # Actual TP4 GDN: 30KiB conv + 768KiB SSM, rounded to 896 token pairs.
    model_class = SimpleNamespace(
        get_mamba_specs_from_config=lambda config: [
            MambaSpec(block_size=128, shapes=((6, 2560), (12, 128, 128)), dtypes=(torch.bfloat16, torch.float32))
        ]
    )
    monkeypatch.setattr(ModelRegistry, "resolve_model_cls", lambda *args, **kwargs: (model_class, "test"))
    cache = SimpleNamespace(
        cache_dtype="auto",
        block_size=128,
        mamba_cache_mode=cache_mode,
        enable_prefix_caching=cache_mode == "align",
        mamba_block_size=None,
        user_specified_mamba_block_size=False,
        mamba_page_size_padded=None,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=False,
            hf_text_config=SimpleNamespace(indexer_compress_ratio=4),
            architecture="Qwen4ExpForConditionalGeneration",
            dtype=torch.bfloat16,
            get_num_kv_heads=lambda config: 2,
            get_head_size=lambda: 128,
            get_mamba_chunk_size=lambda: 64,
        ),
        cache_config=cache,
        speculative_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend

    monkeypatch.setattr(
        NPUPlatform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, config: [AscendQSABackend]),
    )
    NPUPlatform._align_hybrid_block_size(config, AscendQSABackend)
    assert cache.block_size == 896
    expected_mamba_block_size = 896 if cache_mode == "align" else None
    assert cache.mamba_block_size == expected_mamba_block_size
    assert cache.mamba_page_size_padded == 896 * 1024


def test_large_ple_uses_one_dense_bank_without_expanding_shared_slots(monkeypatch) -> None:
    groups = _groups()
    groups[4] = KVCacheGroupSpec(
        ["model.ple"], replace(groups[4].kv_cache_spec, shapes=((20001,),), page_size_padded=65536)
    )
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    assert config is not None
    raw, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    assert layout.region("r2").page_size_bytes == 32768
    ple = caches["model.ple"][0]
    assert ple.is_contiguous()
    assert ple.shape == (3, 20001)
    assert raw["model.ple"].numel() == 3 * 20001 * 2
    allocations = {tensor.data_ptr(): tensor.numel() for tensor in raw.values()}
    assert sum(allocations.values()) == 3 * get_qwen4_exp_pool_bytes_per_block(groups)
    keys = caches["model.layers.11.self_attn.attn"][0]
    keys.fill_(7)
    ids = torch.tensor([0, 2])
    selected = ple.index_select(0, ids)
    selected.fill_(3)
    ple.index_copy_(0, ids, selected)
    assert torch.all(keys == 7)
    assert torch.all(ple[ids] == 3)
    assert torch.count_nonzero(ple[1]) == 0


def test_public_qwen4_grouping_and_pool_charge_match_physical_backing() -> None:
    specs = _ungrouped_qwen_specs()
    original_specs = dict(specs)
    original_groups = [KVCacheGroupSpec([name], spec) for name, spec in specs.items()]
    calls = []

    def upstream(config, input_specs):
        calls.append((config, input_specs))
        return original_groups

    config = object()
    groups = get_qwen4_exp_kv_cache_groups(config, specs, upstream)
    assert specs == original_specs
    assert list(specs) == list(original_specs)
    assert calls == [
        (
            config,
            {
                name: (
                    replace(spec, page_size_padded=33280)
                    if isinstance(spec, (CircularBufferSpec, MLAAttentionSpec))
                    else spec
                )
                for name, spec in original_specs.items()
            },
        )
    ]
    assert groups is not None
    assert len(groups) == 6
    assert sorted(name for group in groups for name in group.layer_names) == sorted(specs)
    layout = build_qwen4_kv_cache_layout(groups, num_blocks=7)
    assert layout is not None
    assert layout.slot_count == 13
    assert get_qwen4_exp_pool_bytes_per_block(groups) * 7 == (
        layout.slot_count * layout.slot_backing_size
        + 7 * next(owner.spec.real_page_size_bytes for owner in layout.owners if owner.role == PLE)
    )


@pytest.mark.parametrize("override", [None, 7])
def test_platform_builder_uses_qwen_pool_accounting(override) -> None:
    groups = _groups()
    layer = "model.layers.48.self_attn.attn"
    attention = dict(block_size=256, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    spec = AttentionSpec(**attention)
    draft = KVCacheGroup.from_layers({layer: DFlashSlidingWindowManager.layer_config(spec, sliding_window=1024)})
    target = KVCacheGroup.from_layers({layer: SlidingWindowManager.layer_config(spec, sliding_window=1024)})

    with pytest.raises(ValueError, match="unsupported"):
        build_qwen4_kv_cache_layout([*groups, target], num_blocks=3)
    groups.append(draft)
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp")),
        cache_config=SimpleNamespace(num_gpu_blocks_override=override, prefix_cache_retention_interval=None),
    )
    builder = AscendKVCacheConfigBuilder()
    pool_bytes = get_qwen4_exp_pool_bytes_per_block(groups)
    assert pool_bytes is not None
    assert builder._get_pool_bytes_per_block(config, groups) == pool_bytes
    # On main, Core passes the settled block count to the materializer.
    expected_blocks = override if override is not None else 3
    num_blocks = expected_blocks
    result = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    expected = get_qwen4_exp_kv_cache_config(config, groups, 3 * pool_bytes)
    assert result.num_blocks == expected_blocks
    assert result.kv_cache_tensors == expected.kv_cache_tensors
    assert any(tensor.layers == [layer] for tensor in result.kv_cache_tensors)


def test_layout_sizes_slots_for_pp_aggregated_state_owners() -> None:
    groups = _groups()
    gdn_group = groups[3]
    groups[3] = KVCacheGroupSpec(
        [
            *gdn_group.layer_names,
            "model.layers.2.linear_attn",
            "model.layers.3.linear_attn",
        ],
        gdn_group.kv_cache_spec,
    )

    layout = build_qwen4_kv_cache_layout(groups, num_blocks=3)

    assert layout is not None
    assert layout.slot_count == 4
    assert [owner.slot for owner in layout.owners if owner.role == GDN] == [0, 1, 2, 3]


def test_layout_allows_pp_stage_without_ple_owner() -> None:
    groups = [
        group
        for group in _groups()
        if not isinstance(group.kv_cache_spec, MambaSpec) or len(group.kv_cache_spec.shapes) != 1
    ]

    layout = build_qwen4_kv_cache_layout(groups, num_blocks=3)

    assert layout is not None
    assert all(owner.role != PLE for owner in layout.owners)


def _qsa_page_test_config(manager_block_size, *, user_specified_block_size=False, kv_transfer_config=None):
    groups = [
        KVCacheGroupSpec(
            group.layer_names,
            group.kv_cache_spec
            if isinstance(group.kv_cache_spec, CircularBufferSpec)
            else replace(group.kv_cache_spec, block_size=manager_block_size),
        )
        for group in _groups()
    ]
    runtime_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            block_size=manager_block_size,
            user_specified_block_size=user_specified_block_size,
            num_gpu_blocks_override=3,
            prefix_cache_retention_interval=None,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(),
            max_model_len=4096,
            get_num_attention_heads=lambda _: 1,
            is_mm_prefix_lm=False,
            rswa_window=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            cudagraph_mode=CUDAGraphMode.NONE,
            max_cudagraph_capture_size=None,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        speculative_config=None,
        num_speculative_tokens=0,
    )
    return groups, runtime_config


def _create_qsa_metadata_builders(group, cache_group, runtime_config, device, kernel_block_size):
    kwargs = {}
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

    kwargs["kv_cache_group"] = KVCacheGroup.from_layers(make_layer_cache_configs(get_group_layer_layouts(cache_group)))
    group.create_metadata_builders(runtime_config, device, kernel_block_size=kernel_block_size, **kwargs)


def _qsa_page_boundary_metadata(manager_block_size, block_table):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    locs = torch.tensor([0, 8], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=locs,
        query_start_loc_cpu=locs,
        seq_lens=torch.tensor([manager_block_size + 4], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=8,
        max_query_len=8,
        max_seq_len=manager_block_size + 4,
        block_table_tensor=block_table,
        slot_mapping=torch.zeros(8, dtype=torch.int64),
        is_prefilling=torch.zeros(1, dtype=torch.bool),
    )
    # Avoid the device-only token-to-request mapping kernel.
    common._token_to_req_indices_cache = torch.zeros(8, dtype=torch.int32)
    return common


def _assert_qsa_compressed_page_boundary(cache, metadata, manager_table, manager_block_size):
    keys_per_page = cache.shape[1]
    for token_row, manager_id in zip((3, 7), manager_table[0].tolist(), strict=True):
        position = manager_block_size - 4 + token_row
        page_column, row = divmod(position // 4, keys_per_page)
        block = int(metadata.block_table[0, page_column])
        expected_slot = manager_id * (manager_block_size // 4) + (position % manager_block_size) // 4
        slot = int(metadata.slot_mapping[token_row])
        assert slot == expected_slot
        written = cache.flatten(0, 1)[slot]
        written.fill_(token_row + 1)
        selected = cache[block, row]
        assert selected.data_ptr() == written.data_ptr()
        torch.testing.assert_close(selected, torch.full_like(selected, token_row + 1))


def test_qsa_raw_cache_binds_keys_and_rope_positions(monkeypatch):
    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    groups, runtime_config = _qsa_page_test_config(256)
    config = get_qwen4_exp_kv_cache_config(runtime_config, groups, 10**9)
    assert config is not None
    raw, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    raw_name = groups[1].layer_names[0]
    raw_layer = qsa.QSARawKeyCache(
        head_size=20,
        dtype=caches[raw_name].dtype,
        prefix=raw_name,
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        cache_rope_positions=True,
        vllm_config=runtime_config,
    )
    bind_kv_cache_to_layers({raw_name: caches[raw_name]}, {raw_name: raw_layer})
    assert raw_layer.key_cache.shape == (3, 8, 1, 20)
    assert raw_layer.rope_position_cache.shape == (3, 8, 1, 3)
    assert raw_layer.key_cache.untyped_storage().data_ptr() == raw[raw_name].untyped_storage().data_ptr()
    positions = torch.tensor([2**40, 2**40 + 1, 2**40 + 2], dtype=torch.int64)
    raw_layer.rope_position_cache[2, 7, 0] = positions
    torch.testing.assert_close(raw_layer.rope_position_cache[2, 7, 0], positions)


@pytest.mark.parametrize("manager_block_size", [512, 1024])
def test_qsa_hisparse_can_negotiate_source_pages_with_large_indexer_pages(manager_block_size):
    from vllm.v1.worker.utils import select_common_block_size

    from vllm_ascend.models.qwen4_exp import hisparse, qsa

    backends = [hisparse.AscendQSAHiSparseBackend, qsa.AscendQSACompressedKeyBackend]
    assert select_common_block_size(manager_block_size, backends) == qsa.GBSA_PAGE_SIZE
    assert select_common_block_size(manager_block_size, backends[1:]) == qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE


@pytest.mark.parametrize(
    ("manager_block_size", "kernel_block_size"),
    [(256, 128), (384, 128), (768, 128), (512, 512)],
)
def test_compressed_qsa_builder_and_cache_use_matching_pages(monkeypatch, manager_block_size, kernel_block_size):
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes

    groups, runtime_config = _qsa_page_test_config(manager_block_size)
    config = get_qwen4_exp_kv_cache_config(runtime_config, groups, 10**9)
    assert config is not None
    compressed_group = groups[2]
    spec = compressed_group.kv_cache_spec
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime_config)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _: False)
    raw = attn_utils_v2._allocate_kv_cache(config, {}, torch.device("cpu"))
    attn_groups = [
        AttentionGroup(qsa.QSAIndexerBackend, g.layer_names, g.kv_cache_spec, i) for i, g in enumerate(groups)
    ]
    name = compressed_group.layer_names[0]
    layer = qsa.AscendQSACompressedKeyCache(
        head_size=spec.head_size,
        dtype=spec.dtype,
        prefix=name,
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        vllm_config=runtime_config,
    )
    group = attn_groups[2]
    group.backend = layer.get_attn_backend()
    pcp_layer = qsa.AscendPCPQSACompressedKeyCache(
        head_size=spec.head_size,
        dtype=spec.dtype,
        prefix=f"{name}.pcp",
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        vllm_config=runtime_config,
    )
    block_sizes = [128] * len(groups)
    if kernel_block_size == 512:
        assert group.backend is qsa.AscendQSACompressedKeyBackend
        assert pcp_layer.get_attn_backend() is qsa.AscendPCPQSACompressedKeyBackend
        attn_groups[0].backend = qsa.AscendQSABackend
        block_sizes = prepare_ascend_kernel_block_sizes(config, [[g] for g in attn_groups])
        assert block_sizes[2] == manager_block_size
    else:
        assert group.backend is qsa.QSAIndexerBackend
        assert pcp_layer.get_attn_backend() is qsa.AscendPCPQSAIndexerBackend
    # The MRV2 metadata factory refines the manager size using this backend.
    _create_qsa_metadata_builders(group, config.kv_cache_groups[2], runtime_config, torch.device("cpu"), block_sizes[2])
    builder = group.get_metadata_builder(0)
    caches = attn_utils_v2._reshape_kv_cache_v2(attn_groups, raw, "auto", block_sizes, {}, config)
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    bind_kv_cache_to_layers({name: caches[name]}, {name: layer})
    assert layer.kv_cache is caches[name]
    keys_per_page = kernel_block_size // 4
    factor = manager_block_size // kernel_block_size
    assert layer.kv_cache.shape == (3 * factor, keys_per_page, 1, spec.head_size)
    assert builder.storage_block_size == keys_per_page
    assert layer.kv_cache.untyped_storage().data_ptr() == raw[name].untyped_storage().data_ptr()
    manager = torch.tensor([[2, 0]], dtype=torch.int32)
    virtual = (manager.unsqueeze(-1) * factor + torch.arange(factor)).flatten(1).to(torch.int32)
    common = _qsa_page_boundary_metadata(manager_block_size, manager)
    monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata", qsa.qsa_indexer._build_qsa_metadata_torch)
    metadata = group.build_metadata(common)
    torch.testing.assert_close(metadata.block_table, virtual)
    _assert_qsa_compressed_page_boundary(layer.kv_cache, metadata, manager, manager_block_size)


@pytest.mark.parametrize(
    ("manager_block_size", "user_specified_block_size", "with_kv_transfer", "expected_gate"),
    [
        # Without KV transfer the enlarged page stays the default.
        (512, False, False, True),
        # KV transfer needs an explicit opt-in on every role.
        (512, False, True, False),
        (512, True, True, True),
        (1024, True, True, True),
        (896, True, True, True),
    ],
)
def test_compressed_qsa_large_pages_require_explicit_block_size_under_kv_transfer(
    manager_block_size, user_specified_block_size, with_kv_transfer, expected_gate
) -> None:
    from vllm_ascend.models.qwen4_exp import qsa

    groups, runtime_config = _qsa_page_test_config(
        manager_block_size,
        user_specified_block_size=user_specified_block_size,
        kv_transfer_config=(
            KVTransferConfig(kv_connector="MooncakeConnector", kv_role="kv_both") if with_kv_transfer else None
        ),
    )
    spec = groups[2].kv_cache_spec
    layers: list[qsa.AscendQSACompressedKeyCache | qsa.AscendPCPQSACompressedKeyCache] = [
        qsa.AscendQSACompressedKeyCache(
            head_size=spec.head_size,
            dtype=spec.dtype,
            prefix=groups[2].layer_names[0],
            cache_config=runtime_config.cache_config,
            compress_ratio=4,
            vllm_config=runtime_config,
        ),
        qsa.AscendPCPQSACompressedKeyCache(
            head_size=spec.head_size,
            dtype=spec.dtype,
            prefix=f"{groups[2].layer_names[0]}.pcp",
            cache_config=runtime_config.cache_config,
            compress_ratio=4,
            vllm_config=runtime_config,
        ),
    ]
    # The gate is the KV-transfer policy; the existing divisibility check in
    # get_attn_backend still requires a whole number of 512-token pages.
    large_backend = manager_block_size % qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE == 0 and expected_gate
    expected_backends = (
        (qsa.AscendQSACompressedKeyBackend, qsa.AscendPCPQSACompressedKeyBackend)
        if large_backend
        else (qsa.QSAIndexerBackend, qsa.AscendPCPQSAIndexerBackend)
    )
    for layer, expected_backend in zip(layers, expected_backends, strict=True):
        assert layer.large_indexer_pages is expected_gate
        assert layer.get_attn_backend() is expected_backend


def test_large_page_gate_accepts_config_without_kv_transfer_field() -> None:
    # Upstream UT fixtures build SimpleNamespace configs that only carry
    # cache_config and compilation_config; a missing kv_transfer_config must
    # read as "no KV transfer" instead of raising AttributeError.
    from vllm_ascend.models.qwen4_exp import qsa

    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=1024),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    cache = qsa.AscendQSACompressedKeyCache(
        head_size=32,
        dtype=torch.bfloat16,
        prefix="model.layers.0.self_attn.indexer.compressed_key_cache",
        cache_config=vllm_config.cache_config,
        compress_ratio=4,
        vllm_config=vllm_config,
    )
    assert cache.large_indexer_pages is True
    assert cache.get_attn_backend() is qsa.AscendQSACompressedKeyBackend


def _allocate_qsa_composite_cache(monkeypatch, groups, runtime_config, compressed_cache_cls):
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes

    specs = {name: group.kv_cache_spec for group in groups for name in group.layer_names}
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    main_names, compressed_names, _ = owners
    merged_groups = _merge_qsa_composite_groups(groups, specs, *owners)
    config = get_qwen4_exp_kv_cache_config(runtime_config, merged_groups, 10**9)
    assert config is not None
    assert set(config.kv_cache_groups[0].layer_names) == main_names | compressed_names

    layers = {}
    for name, spec in specs.items():
        if name in compressed_names:
            layers[name] = compressed_cache_cls(
                head_size=spec.head_size,
                dtype=spec.dtype,
                prefix=name,
                cache_config=runtime_config.cache_config,
                compress_ratio=4,
                vllm_config=runtime_config,
            )
        else:
            backend = qsa.AscendQSABackend if name in main_names else qsa.QSAIndexerBackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime_config)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _: False)
    monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata", qsa.qsa_indexer._build_qsa_metadata_torch)
    device = torch.device("cpu")

    attn_groups = attn_utils_v2._get_cache_attention_groups(config, layers, {})
    grouped: list[list[AttentionGroup]] = [[] for _ in config.kv_cache_groups]
    for group in attn_groups:
        grouped[group.kv_cache_group_id].append(group)
    block_sizes = prepare_ascend_kernel_block_sizes(config, grouped)
    caches = attn_utils_v2.allocate_kv_cache_main(config, device, KVCacheLayout.BLNHC, block_sizes)
    return config, grouped[0], block_sizes[0], caches


@pytest.mark.parametrize(
    ("manager_block_size", "expected_group_block_size", "expected_main_factor", "expected_compressed_factor"),
    [
        (1024, 1024, 8, 2),
        (768, 128, 6, 6),
    ],
)
def test_qsa_composite_retains_manager_block_for_distinct_kernel_sizes(
    monkeypatch,
    manager_block_size,
    expected_group_block_size,
    expected_main_factor,
    expected_compressed_factor,
):
    from vllm_ascend.models.qwen4_exp import qsa

    groups, runtime_config = _qsa_page_test_config(manager_block_size)
    config, (main_group, compressed_group), group_block_size, caches = _allocate_qsa_composite_cache(
        monkeypatch, groups, runtime_config, qsa.AscendQSACompressedKeyCache
    )
    expected_compressed_backend = (
        qsa.AscendQSACompressedKeyBackend if manager_block_size % 512 == 0 else qsa.QSAIndexerBackend
    )
    assert compressed_group.backend is expected_compressed_backend
    assert group_block_size == expected_group_block_size

    device = torch.device("cpu")
    for group in (main_group, compressed_group):
        _create_qsa_metadata_builders(group, config.kv_cache_groups[0], runtime_config, device, group_block_size)
    manager_table = torch.tensor([[1, 2]], dtype=torch.int32)
    common = _qsa_page_boundary_metadata(manager_block_size, manager_table)
    main_metadata = main_group.build_metadata(common)
    compressed_metadata = compressed_group.build_metadata(common)
    torch.testing.assert_close(
        main_metadata.block_table,
        torch.arange(expected_main_factor, 3 * expected_main_factor, dtype=torch.int32).unsqueeze(0),
    )
    torch.testing.assert_close(
        compressed_metadata.block_table,
        torch.arange(expected_compressed_factor, 3 * expected_compressed_factor, dtype=torch.int32).unsqueeze(0),
    )

    key, value = caches[main_group.layer_names[0]]
    assert key.shape == value.shape == (config.num_blocks * expected_main_factor, 128, 1, 64)
    compressed_cache = caches[compressed_group.layer_names[0]]
    expected_keys_per_page = (manager_block_size // expected_compressed_factor) // 4
    assert compressed_cache.shape == (config.num_blocks * expected_compressed_factor, expected_keys_per_page, 1, 32)
    _assert_qsa_compressed_page_boundary(compressed_cache, compressed_metadata, manager_table, manager_block_size)


@pytest.mark.parametrize("explicit_block_size,keys_per_page", [(False, 32), (True, 128)])
def test_qsa_dcp_gathers_from_reserved_composite_pages(monkeypatch, explicit_block_size, keys_per_page):
    from vllm.v1.worker.workspace import WorkspaceManager

    from vllm_ascend.models.qwen4_exp import qsa, qsa_dcp

    manager_block_size = 1024
    groups, config = _qsa_page_test_config(
        manager_block_size,
        user_specified_block_size=explicit_block_size,
        kv_transfer_config=KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_producer"),
    )
    config.parallel_config.prefill_context_parallel_size = 2
    config.parallel_config.decode_context_parallel_size = 2
    config.attention_config.sparse_mla_prefill_workspace_factor = 5
    _, (main_group, compressed_group), _, caches = _allocate_qsa_composite_cache(
        monkeypatch, groups, config, qsa.AscendPCPQSACompressedKeyCache
    )
    name = compressed_group.layer_names[0]
    compressed = config.compilation_config.static_forward_context[name]
    cache = caches[name]
    assert cache.size(1) == keys_per_page
    config.parallel_config.cp_kv_cache_interleave_size = manager_block_size
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.vllm_config = config
    layer.indexer = SimpleNamespace(compressed_key_cache=compressed)
    layer.attn_backend = main_group.backend
    layer.num_kv_heads = main_group.kv_cache_spec.num_kv_heads
    layer.head_dim = main_group.kv_cache_spec.head_size
    layer.kv_cache_torch_dtype = main_group.kv_cache_spec.dtype
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(qsa_dcp, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    dummy = torch.ones(1, 1, 1)
    layer._run_qsa(dummy, torch.zeros(1), None, None, None, dummy)
    workspace.lock()

    monkeypatch.setattr(qsa_dcp, "get_dcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(qsa_dcp, "all_gather_async", lambda send, group, *, output, async_op: (output, None))

    def gather_at_budget(*components, ratio):
        budget = qsa_dcp._page_budget(config, components[0].size(1), ratio)
        blocks = torch.zeros(budget, dtype=torch.long)
        interleave = config.parallel_config.cp_kv_cache_interleave_size // ratio
        return qsa_dcp.QSAGatherBatch(blocks, [], interleave, budget, request_end=1).gather(*components)

    gather_at_budget(*caches[main_group.layer_names[0]], ratio=1)
    (reserved,) = gather_at_budget(cache, ratio=compressed.compress_ratio)
    config.model_config.max_model_len //= 2
    (gathered,) = gather_at_budget(cache, ratio=compressed.compress_ratio)
    assert gathered.size(0) < reserved.size(0)
    assert gathered.data_ptr() == reserved.data_ptr()


def test_whole_page_sharing_uses_one_tp4_page_for_qsa_or_complete_gdn():
    groups = _groups()
    groups[0] = KVCacheGroupSpec(
        groups[0].layer_names,
        replace(groups[0].kv_cache_spec, block_size=896, num_kv_heads=2, head_size=128, head_size_v=128),
    )
    groups[2] = KVCacheGroupSpec(groups[2].layer_names, replace(groups[2].kv_cache_spec, block_size=896))
    groups[3] = KVCacheGroupSpec(
        groups[3].layer_names,
        replace(
            groups[3].kv_cache_spec,
            block_size=896,
            shapes=((6, 2560), (12, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
        ),
    )
    layout = build_qwen4_kv_cache_layout(groups, 3)
    whole, conv, ssm = (layout.region(name) for name in ("r0", "r1", "r2"))
    assert whole.offset == conv.offset == 0
    assert ssm.offset == 30 * 1024
    assert whole.page_size_bytes == whole.block_stride == conv.block_stride == ssm.block_stride == 896 * 1024
    assert ssm.page_size_bytes == 768 * 1024
    assert layout.region("r4").offset == 3 * whole.block_stride
    backing = torch.zeros(layout.slot_backing_size, dtype=torch.int8)
    qsa = make_slab_view(
        backing,
        dtype=torch.bfloat16,
        num_blocks=3,
        item_shape=(896, 2, 256),
        storage_offset=0,
        block_stride=whole.block_stride,
    )
    gdn_conv = make_slab_view(
        backing,
        dtype=torch.bfloat16,
        num_blocks=3,
        item_shape=(6, 2560),
        storage_offset=conv.offset,
        block_stride=conv.block_stride,
    )
    gdn_ssm = make_slab_view(
        backing,
        dtype=torch.float32,
        num_blocks=3,
        item_shape=(12, 128, 128),
        storage_offset=ssm.offset,
        block_stride=ssm.block_stride,
    )
    # Different groups have disjoint live pool IDs; after recycling a QSA
    # page, GDN initialization must overwrite both components of that page.
    qsa[1].fill_(7)
    assert torch.all(gdn_conv[1] == 7)
    assert torch.count_nonzero(gdn_ssm[1]) == gdn_ssm[1].numel()
    gdn_conv[1].zero_()
    gdn_ssm[1].zero_()
    assert torch.count_nonzero(qsa[1].flatten()[: 798 * 1024 // 2]) == 0
    assert torch.count_nonzero(qsa[[0, 2]]) == 0


def test_qwen4_exp_collector_aligned_planner_characterization() -> None:
    """Pin Qwen4-Exp groups and tensor descriptors on collector-aligned specs."""
    specs = _ungrouped_qwen_specs()
    main_page = max(
        spec.page_size_bytes
        for name, spec in specs.items()
        if name.endswith(".attn") and isinstance(spec, FullAttentionSpec)
    )
    specs = {
        name: replace(spec, page_size_padded=main_page) if isinstance(spec, MambaSpec) else spec
        for name, spec in specs.items()
    }
    aligned = {
        name: (
            replace(spec, page_size_padded=main_page)
            if isinstance(spec, (FullAttentionSpec, CircularBufferSpec, MLAAttentionSpec))
            and spec.page_size_bytes < main_page
            else spec
        )
        for name, spec in specs.items()
    }

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=135168,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            supports_kv_cache_grouping=False,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            num_gpu_blocks_override=5,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                is_layer_compact=True, is_block_compact=True, is_block_outermost=False
            ),
        ),
        max_in_flight_tokens=4096,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout

    builder = AscendKVCacheConfigBuilder()
    aligned_inputs = make_layer_cache_configs(aligned)
    groups = builder.get_kv_cache_groups(vllm_config, aligned_inputs)
    plan = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=5)

    assert len(groups) == 6
    assert [
        (
            len(g.layer_names),
            get_group_layout(g).block_size,
            sum(spec.page_size_bytes for spec in get_group_layer_layouts(g).values()),
        )
        for g in groups
    ] == [
        (26, 256, 26 * main_page),
        (13, 8, 13 * main_page),
        (12, 128, 12 * main_page),
        (12, 128, 12 * main_page),
        (12, 128, 12 * main_page),
        (1, 128, main_page),
    ]
    layout = build_qwen4_kv_cache_layout(groups, num_blocks=5)
    assert layout is not None
    expected_backing = layout.slot_count * layout.slot_backing_size
    assert len(plan.kv_cache_tensors) == 7
    assert all(t.size == expected_backing for t in plan.kv_cache_tensors[:-1])
    assert plan.kv_cache_tensors[-1].layers == ["model.ple"]
    assert plan.kv_cache_tensors[-1].size == 5 * 1280
    assert plan.kv_cache_tensors[-1].layer_stride == 5 * 1280
    assert plan.kv_cache_tensors[-1].block_stride == 1280


def test_qwen4_exp_planner_is_identical_and_pure_across_raw_and_aligned_specs() -> None:
    base_specs = _ungrouped_qwen_specs()
    main_page = max(
        spec.page_size_bytes
        for name, spec in base_specs.items()
        if name.endswith(".attn") and isinstance(spec, FullAttentionSpec)
    )
    raw_specs = {
        name: replace(spec, page_size_padded=main_page) if isinstance(spec, MambaSpec) else spec
        for name, spec in base_specs.items()
    }
    aligned_specs = {
        name: (
            replace(spec, page_size_padded=main_page)
            if isinstance(spec, (FullAttentionSpec, CircularBufferSpec, MLAAttentionSpec))
            and spec.page_size_bytes < main_page
            else spec
        )
        for name, spec in raw_specs.items()
    }

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=135168,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            supports_kv_cache_grouping=False,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            num_gpu_blocks_override=5,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                is_layer_compact=True, is_block_compact=True, is_block_outermost=False
            ),
        ),
        max_in_flight_tokens=4096,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    from tests.ut.kvpp_utils import make_layer_cache_configs

    raw_inputs = make_layer_cache_configs(raw_specs)
    aligned_inputs = make_layer_cache_configs(aligned_specs)
    raw_snapshot = dict(raw_inputs)
    aligned_snapshot = dict(aligned_inputs)

    builder = AscendKVCacheConfigBuilder()
    raw_groups = builder.get_kv_cache_groups(vllm_config, raw_inputs)
    aligned_groups = builder.get_kv_cache_groups(vllm_config, aligned_inputs)
    assert raw_inputs == raw_snapshot
    assert aligned_inputs == aligned_snapshot
    assert raw_groups == aligned_groups

    raw_plan = builder.get_kv_cache_config_from_groups(vllm_config, raw_groups, num_blocks=5)
    aligned_plan = builder.get_kv_cache_config_from_groups(vllm_config, aligned_groups, num_blocks=5)
    assert raw_plan.kv_cache_tensors == aligned_plan.kv_cache_tensors


def _dspark_target_specs() -> dict[str, KVCacheSpec]:
    base_specs = _ungrouped_qwen_specs()
    main_page = max(
        spec.page_size_bytes
        for name, spec in base_specs.items()
        if name.endswith(".attn") and isinstance(spec, FullAttentionSpec)
    )
    return {
        name: replace(spec, page_size_padded=main_page) if isinstance(spec, MambaSpec) else spec
        for name, spec in base_specs.items()
    }


def _dspark_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=135168,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            supports_kv_cache_grouping=False,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            num_gpu_blocks_override=3,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                is_layer_compact=True, is_block_compact=True, is_block_outermost=False
            ),
        ),
        max_in_flight_tokens=4096,
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def _assert_dspark_draft_views(
    name_specs: list[tuple[str, int, int]],
    *,
    raw: dict[str, torch.Tensor],
    caches: dict[str, tuple[torch.Tensor, torch.Tensor]],
    layout,
    target_backing: torch.Tensor,
    expected_role: str,
    expected_unified_page: int | None = None,
) -> None:
    """Validate draft backing identity, shape/stride, and read/write isolation."""
    r0 = layout.region("r0")
    written: list[tuple[str, int, int, int]] = []
    for idx, (name, expected_heads, block_id) in enumerate(name_specs):
        owner = layout.owner(name)
        assert owner.role == expected_role
        k_cache, v_cache = caches[name]
        sub_blocks = owner.spec.block_size // 128
        assert k_cache.shape == v_cache.shape == (3 * sub_blocks, 128, expected_heads, 64)
        if expected_role == DRAFT:
            assert raw[name] is target_backing
            assert k_cache.untyped_storage().data_ptr() == target_backing.untyped_storage().data_ptr()
            assert v_cache.untyped_storage().data_ptr() == target_backing.untyped_storage().data_ptr()
            assert k_cache.stride(0) * k_cache.element_size() == r0.block_stride // sub_blocks
        else:
            assert raw[name] is not target_backing
            if expected_unified_page is not None:
                assert raw[name].numel() == 3 * expected_unified_page
                assert k_cache.stride(0) * k_cache.element_size() == expected_unified_page // sub_blocks
        base_sub = block_id * sub_blocks
        for sub in range(sub_blocks):
            k_cache[base_sub + sub].fill_(idx * 10 + sub + 1)
            v_cache[base_sub + sub].fill_(idx * 10 + sub + 51)
        written.append((name, idx, base_sub, sub_blocks))
    for name, idx, base_sub, sub_blocks in written:
        k_cache, v_cache = caches[name]
        for sub in range(sub_blocks):
            assert torch.all(k_cache[base_sub + sub] == idx * 10 + sub + 1)
            assert torch.all(v_cache[base_sub + sub] == idx * 10 + sub + 51)


@pytest.mark.parametrize("draft_kind", ["sliding", "full"])
def test_qwen4_dspark_draft_groups_once_shares_r0_and_falls_back_cleanly(monkeypatch, draft_kind: str) -> None:
    """5 DSpark draft layers must stay in 1 group (not shattered by 1-layer PLE) and share r0 at 0 extra bytes."""
    from tests.ut.kvpp_utils import make_layer_cache_configs

    target_specs = _dspark_target_specs()
    draft_spec = (
        SlidingWindowSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            sliding_window=2048,
            is_draft=True,
        )
        if draft_kind == "sliding"
        else FullAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            is_draft=True,
        )
    )
    draft_names = [f"draft_model.layers.{i}.self_attn.attn" for i in range(5)]
    specs = {**target_specs, **{name: draft_spec for name in draft_names}}
    vllm_config = _dspark_vllm_config()

    builder = AscendKVCacheConfigBuilder()
    target_groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(target_specs))
    groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(specs))

    # All 5 draft layers stay in 1 unified group instead of 5 single-layer groups.
    assert len(groups) == len(target_groups) + 1 == 7
    assert groups[-1].layer_names == draft_names
    assert builder._get_pool_bytes_per_block(vllm_config, groups) == builder._get_pool_bytes_per_block(
        vllm_config, target_groups
    )

    plan = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=3)
    raw, caches, layout = _allocate_mrv2_kv_cache(plan, monkeypatch, use_main=True)
    assert layout is not None
    assert [layout.owner(name).slot for name in draft_names] == [0, 1, 2, 3, 4]
    _assert_dspark_draft_views(
        [(name, 1, 0) for name in draft_names],
        raw=raw,
        caches=caches,
        layout=layout,
        target_backing=raw["model.layers.3.self_attn.attn"],
        expected_role=DRAFT,
    )

    if draft_kind == "sliding":
        # Overflowing r0 page stride falls back cleanly to private dense banks.
        oversized = replace(draft_spec, num_kv_heads=16)
        oversized_specs = {**target_specs, **{name: oversized for name in draft_names[:2]}}
        fallback_groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(oversized_specs))
        fallback_pool = get_qwen4_exp_pool_bytes_per_block(fallback_groups)
        base_pool = get_qwen4_exp_pool_bytes_per_block(target_groups)
        assert fallback_pool == base_pool + 2 * oversized.page_size_bytes
        fallback_plan = builder.get_kv_cache_config_from_groups(vllm_config, fallback_groups, num_blocks=3)
        fb_raw, fb_caches, fb_layout = _allocate_mrv2_kv_cache(fallback_plan, monkeypatch, use_main=True)
        assert fb_layout is not None
        _assert_dspark_draft_views(
            [(name, 16, 0) for name in draft_names[:2]],
            raw=fb_raw,
            caches=fb_caches,
            layout=fb_layout,
            target_backing=fb_raw["model.layers.3.self_attn.attn"],
            expected_role=DRAFT_PRIVATE,
            expected_unified_page=oversized.page_size_bytes,
        )

        # Non-draft SWA and MLA draft specs remain loudly rejected.
        non_draft_swa = replace(draft_spec, is_draft=False)
        with pytest.raises(ValueError, match="unsupported"):
            build_qwen4_kv_cache_layout(
                [*target_groups, KVCacheGroupSpec(["model.layers.0.swa"], non_draft_swa)],
                num_blocks=3,
            )
        mla_draft = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="unsupported"):
            build_qwen4_kv_cache_layout(
                [*target_groups, KVCacheGroupSpec(["draft.mla"], mla_draft, is_eagle_group=True)],
                num_blocks=3,
            )


def test_collect_cache_layouts_keeps_qwen4_draft_specs_unpadded(monkeypatch) -> None:
    """Collection tags draft layers and defers target padding to Qwen4 cache grouping."""
    from tests.ut.kvpp_utils import make_layer_cache_configs

    qsa_backend = SimpleNamespace(
        uses_descriptor_cache_view=True,
        customize_spec=lambda spec: spec,
        get_supported_kernel_block_sizes=lambda _spec: [128],
    )
    draft_backend = SimpleNamespace(
        uses_descriptor_cache_view=False,
        customize_spec=lambda spec: spec,
        get_supported_kernel_block_sizes=lambda _spec: [128],
    )
    main_spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=64, head_size_v=64, dtype=torch.bfloat16)
    draft_spec = SlidingWindowSpec(
        block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, sliding_window=2048
    )
    mamba_spec = MambaSpec(block_size=128, shapes=((64, 4), (128, 128)), dtypes=(torch.bfloat16, torch.bfloat16))
    layer_configs: dict[str, object] = make_layer_cache_configs(
        {
            "model.layers.3.self_attn.attn": main_spec,
            "draft_model.layers.0.self_attn.attn": draft_spec,
            "model.layers.0.linear_attn": mamba_spec,
        }
    )
    attn_layers = {
        "model.layers.3.self_attn.attn": SimpleNamespace(
            is_draft_layer=False,
            get_attn_backend=lambda: qsa_backend,
            align_kv_cache_with_mamba=True,
            get_kv_cache_spec=lambda _cfg: main_spec,
            get_kv_cache_config=lambda _cfg: layer_configs["model.layers.3.self_attn.attn"],
        ),
        "draft_model.layers.0.self_attn.attn": SimpleNamespace(
            is_draft_layer=True,
            get_attn_backend=lambda: draft_backend,
            align_kv_cache_with_mamba=True,
            get_kv_cache_spec=lambda _cfg: draft_spec,
            get_kv_cache_config=lambda _cfg: layer_configs["draft_model.layers.0.self_attn.attn"],
        ),
        "model.layers.0.linear_attn": SimpleNamespace(
            is_draft_layer=False,
            defer_hybrid_cache_alignment=False,
            get_kv_cache_spec=lambda _cfg: mamba_spec,
            get_kv_cache_config=lambda _cfg: layer_configs["model.layers.0.linear_attn"],
        ),
    }
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace()),
    )
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: attn_layers)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _: False)
    monkeypatch.setattr(attn_utils_v2, "customize_layer_config", lambda _backend, cfg, _name: cfg)

    collected, _ = attn_utils_v2._collect_cache_layouts(vllm_config)
    assert collected["draft_model.layers.0.self_attn.attn"].page_size_padded is None
    assert collected["draft_model.layers.0.self_attn.attn"].is_draft is True
    assert collected["model.layers.3.self_attn.attn"].page_size_bytes == main_spec.page_size_bytes
    assert collected["model.layers.0.linear_attn"].page_size_bytes == mamba_spec.page_size_bytes


@pytest.mark.parametrize(
    ("large_block_size", "expected_role", "expected_unified_page"),
    [
        (128, DRAFT, 65536),
        (256, DRAFT_PRIVATE, 131072),
    ],
    ids=["fits_r0_shared", "overflows_r0_private"],
)
def test_qwen4_dspark_mixed_draft_page_sizes_through_default_groups(
    monkeypatch,
    large_block_size: int,
    expected_role: str,
    expected_unified_page: int,
) -> None:
    """Multiple draft specs with distinct page sizes run through real get_default_groups."""
    from tests.ut.kvpp_utils import make_layer_cache_configs

    target_specs = _dspark_target_specs()
    small_draft = SlidingWindowSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=2048,
        is_draft=True,
    )
    large_draft = FullAttentionSpec(
        block_size=large_block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        is_draft=True,
    )
    small_names = [f"draft_model.layers.{i}.self_attn.attn" for i in range(2)]
    large_names = [f"draft_model.layers.{i}.self_attn.attn" for i in range(2, 4)]
    mixed_specs = {
        **target_specs,
        **{name: small_draft for name in small_names},
        **{name: large_draft for name in large_names},
    }
    vllm_config = _dspark_vllm_config()

    builder = AscendKVCacheConfigBuilder()
    target_groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(target_specs))
    mixed_groups = builder.get_kv_cache_groups(vllm_config, make_layer_cache_configs(mixed_specs))
    draft_groups = [
        legacy_group_view(group)
        for group in mixed_groups
        if any(name.startswith("draft_model.") for name in group.layer_names)
    ]
    assert len(draft_groups) == 2
    assert {tuple(group.layer_names) for group in draft_groups} == {tuple(small_names), tuple(large_names)}
    for group in draft_groups:
        assert group.kv_cache_spec.is_draft is True
        assert group.kv_cache_spec.page_size_bytes == expected_unified_page

    base_pool = get_qwen4_exp_pool_bytes_per_block([legacy_group_view(g) for g in target_groups])
    mixed_pool = get_qwen4_exp_pool_bytes_per_block([legacy_group_view(g) for g in mixed_groups])
    assert base_pool is not None and mixed_pool is not None
    expected_extra = 0 if expected_role == DRAFT else 4 * expected_unified_page
    assert mixed_pool == base_pool + expected_extra

    plan = builder.get_kv_cache_config_from_groups(vllm_config, mixed_groups, num_blocks=3)
    raw, caches, layout = _allocate_mrv2_kv_cache(plan, monkeypatch, use_main=True)
    assert layout is not None
    if expected_role == DRAFT:
        from vllm.v1.core.block_pool import BlockPool

        # Distinct cache groups own mutually exclusive physical block IDs from
        # the shared BlockPool while restarting slot ordinals at 0 per group_id.
        assert [layout.owner(name).slot for name in small_names] == [0, 1]
        assert [layout.owner(name).slot for name in large_names] == [0, 1]
        assert layout.owner(small_names[0]).group_id != layout.owner(large_names[0]).group_id

        pool = BlockPool(num_gpu_blocks=plan.num_blocks, enable_caching=False, hash_block_size=128)
        small_blocks = pool.get_new_blocks(1)
        large_blocks = pool.get_new_blocks(1)
        small_blk_id = small_blocks[0].block_id
        large_blk_id = large_blocks[0].block_id
        assert small_blk_id != large_blk_id

        _assert_dspark_draft_views(
            [(name, 1, small_blk_id) for name in small_names] + [(name, 2, large_blk_id) for name in large_names],
            raw=raw,
            caches=caches,
            layout=layout,
            target_backing=raw["model.layers.3.self_attn.attn"],
            expected_role=expected_role,
            expected_unified_page=expected_unified_page,
        )

        # Freeing small_names' block and reallocating it to large_names reclaims
        # the block cleanly without disturbing large_names' active block.
        pool.free_blocks(small_blocks)
        reused_blocks = pool.get_new_blocks(1)
        reused_blk_id = reused_blocks[0].block_id
        assert reused_blk_id == small_blk_id
        large_k0, large_v0 = caches[large_names[0]]
        large_k0[reused_blk_id].fill_(99)
        large_v0[reused_blk_id].fill_(109)
        assert torch.all(large_k0[reused_blk_id] == 99) and torch.all(large_v0[reused_blk_id] == 109)
        assert torch.all(large_k0[large_blk_id] == 21) and torch.all(large_v0[large_blk_id] == 71)

        # Negative control: forcing both groups onto the SAME physical block ID
        # in slot 0 must collide, proving the read/write isolation check is real.
        small_k0, _ = caches[small_names[0]]
        small_sub = layout.owner(small_names[0]).spec.block_size // 128
        small_k0[large_blk_id * small_sub].fill_(77)
        large_k0[large_blk_id].fill_(88)
        assert not torch.all(small_k0[large_blk_id * small_sub] == 77)
    else:
        assert [layout.owner(name).slot for name in small_names + large_names] == [0, 1, 2, 3]
        _assert_dspark_draft_views(
            [(name, 1, 0) for name in small_names] + [(name, 2, 0) for name in large_names],
            raw=raw,
            caches=caches,
            layout=layout,
            target_backing=raw["model.layers.3.self_attn.attn"],
            expected_role=expected_role,
            expected_unified_page=expected_unified_page,
        )
