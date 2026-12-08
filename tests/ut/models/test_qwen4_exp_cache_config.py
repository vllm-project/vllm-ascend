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

from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.qwen4_exp.cache_config import (
    GDN,
    HIDDEN,
    PLE,
    _get_qwen4_exp_cache_slots,
    _merge_mamba_state_groups,
    _merge_qsa_composite_groups,
    _prepare_qsa_composite_groups,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_kv_cache_groups,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.models.qwen4_exp.ple import AscendPCPPLEBackend
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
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


def test_block_packed_states_have_disjoint_components_and_aligned_kv_pages() -> None:
    groups = _groups()
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
        num_blocks=3,
    )
    assert config is not None
    assert config.num_blocks == 3
    by_layer = {d.layers[0]: d for d in config.kv_cache_tensors}
    qsa0 = by_layer["model.layers.11.self_attn.attn"]
    gdn0 = by_layer["model.layers.0.linear_attn"]
    assert qsa0.offset == gdn0.offset == 0
    assert qsa0.block_stride == gdn0.block_stride == 65536
    assert by_layer["model.layers.11.self_attn.indexer.raw_key_cache"].offset >= 3 * qsa0.layer_stride
    assert by_layer["model.ple"].offset > by_layer["model.layers.11.self_attn.indexer.compressed_key_cache"].offset
    assert by_layer["model.cache_only_layers.0"].offset > by_layer["model.ple"].offset


def test_qwen4_cache_views_are_contiguous_and_advanced_index_is_bounded(monkeypatch) -> None:
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        _groups(),
        10**9,
        num_blocks=3,
    )
    assert config is not None
    raw, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch, use_main=True)
    storage_ptr = raw["model.layers.11.self_attn.attn"].untyped_storage().data_ptr()
    gdn_conv, gdn_ssm = caches["model.layers.0.linear_attn"]
    raw_qsa = caches["model.layers.11.self_attn.indexer.raw_key_cache"]
    compressed = caches["model.layers.11.self_attn.indexer.compressed_key_cache"]
    for slab in (gdn_conv, gdn_ssm, raw_qsa, compressed):
        assert slab.untyped_storage().data_ptr() == storage_ptr
        assert slab[0].is_contiguous()

    gdn_ssm[:, 0, 0] = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
    selected = gdn_ssm[torch.tensor([0, 2])]
    assert selected.shape == (2, 128, 128)
    assert selected.is_contiguous()
    assert selected.untyped_storage().data_ptr() != storage_ptr
    assert selected[:, 0, 0].tolist() == [1, 3]
    gdn_ssm[:, 0, 0] = 0

    raw_qsa[1, 0, 3, 7] = 17
    for slab in (gdn_conv, gdn_ssm, compressed):
        assert torch.count_nonzero(slab).item() == 0


def test_main_planner_uses_one_shared_backing_geometry() -> None:
    groups = _groups()
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=3,
                prefix_cache_retention_interval=None,
            )
        ),
        groups,
        10**9,
    )
    assert config is not None
    assert config.num_blocks == 3
    pool_bytes = get_qwen4_exp_pool_bytes_per_block(groups)
    assert pool_bytes is not None
    expected_backing_size = 3 * pool_bytes
    assert all(tensor.size == expected_backing_size for tensor in config.kv_cache_tensors)
    by_layer = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    assert by_layer["model.layers.0.linear_attn"].offset == by_layer["model.layers.11.self_attn.attn"].offset
    assert by_layer["model.layers.1.linear_attn"].offset == by_layer["model.layers.47.self_attn.attn"].offset
    ple_tensor = by_layer["model.ple"]
    assert ple_tensor.block_stride == 128 * 5 * 2
    assert ple_tensor.layer_stride == 3 * 128 * 5 * 2
    hidden_tensor = by_layer["model.cache_only_layers.0"]
    assert hidden_tensor.layer_stride == 49152


class _HiddenBackend:
    @staticmethod
    def full_cls_name():
        return ("test", "_HiddenBackend")

    @staticmethod
    def get_name():
        return "TEST_HIDDEN"

    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.LBNHC,)

    @staticmethod
    def get_supported_kernel_block_sizes(_spec=None):
        return [128]


def _backend_for_layer(name: str, spec: KVCacheSpec):
    if name.endswith(".attn"):
        return AscendQSABackend
    if name.endswith((".raw_key_cache", ".compressed_key_cache")):
        return AscendQSAIndexerBackend
    if isinstance(spec, MambaSpec):
        return AscendGDNAttentionBackend if len(spec.shapes) == 2 else AscendPCPPLEBackend
    return _HiddenBackend


def _allocate_mrv2_kv_cache(
    config,
    monkeypatch,
    *,
    use_main: bool = False,
    kernel_block_sizes: list[int] | None = None,
    kv_transfer_config=None,
):
    """Allocate and materialize Qwen4Exp cache views through unified_allocate_kv_cache."""
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
    )
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _: False)
    block_sizes = kernel_block_sizes or [128] * len(config.kv_cache_groups)
    layers = {}
    for group in config.kv_cache_groups:
        layer_specs = (
            group.kv_cache_spec.kv_cache_specs
            if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
            else {name: group.kv_cache_spec for name in group.layer_names}
        )
        for name in group.layer_names:
            backend = _backend_for_layer(name, layer_specs[name])
            layers[name] = SimpleNamespace(get_attn_backend=lambda b=backend: b, num_heads=1)
    monkeypatch.setattr(
        attn_utils_v2,
        "get_layers_from_vllm_config",
        lambda *_: layers,
    )
    if use_main:
        caches = attn_utils_v2.allocate_kv_cache_main(
            config,
            torch.device("cpu"),
            None,
            block_sizes,
        )
    else:
        caches = attn_utils_v2.unified_allocate_kv_cache(
            config,
            torch.device("cpu"),
            None,
            block_sizes,
        )
    raw = {
        name: (cache[0] if isinstance(cache, tuple) else cache)
        for name, cache in caches.items()
    }
    return raw, caches, config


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
    raw, caches, _ = _allocate_mrv2_kv_cache(
        config,
        monkeypatch,
        use_main=runner_kind == "v2_main",
        kv_transfer_config=(
            KVTransferConfig(kv_connector="MooncakeConnector", kv_role="kv_both") if with_kv_transfer else None
        ),
    )
    storage_ptrs = {t.untyped_storage().data_ptr() for t in raw.values()}
    assert len(storage_ptrs) == 1
    backing = raw["model.layers.11.self_attn.attn"]
    assert backing.untyped_storage().nbytes() >= config.kv_cache_tensors[0].size
    if with_kv_transfer:
        assert backing.data_ptr() % (2 * 1024 * 1024) == 0

    for layer_name in ("model.layers.0.linear_attn", "model.layers.1.linear_attn"):
        states = caches[layer_name]
        assert isinstance(states, tuple)
        assert len(states) == 2
        for state in states:
            assert state[0].is_contiguous()
            assert state.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()

    ple = caches["model.ple"][0]
    assert ple.is_contiguous()
    assert ple.shape == (3, 128, 5)
    assert ple.stride(0) == 128 * 5
    indices = torch.tensor([0, 2])
    selected = ple.index_select(0, indices)
    selected.fill_(7)
    ple.index_copy_(0, indices, selected)
    assert torch.all(ple[indices] == 7)
    assert torch.count_nonzero(ple[1]) == 0

    k, v = caches["model.layers.11.self_attn.attn"]
    conv, ssm = caches["model.layers.0.linear_attn"]
    assert k.shape == v.shape == (6, 128, 1, 64)
    assert k.stride() == v.stride() == (16384, 64, 64, 1)
    assert v.data_ptr() - k.data_ptr() == 16384
    assert k.data_ptr() == conv.data_ptr()
    assert ssm.data_ptr() - k.data_ptr() == 512

    raw_qsa = caches["model.layers.11.self_attn.indexer.raw_key_cache"]
    assert raw_qsa.shape == (3, 1, 8, 32)
    assert raw_qsa.is_contiguous()

    compressed = caches["model.layers.11.self_attn.indexer.compressed_key_cache"]
    assert compressed.shape == (6, 1, 32, 32)
    assert compressed.is_contiguous()


def test_qsa_source_sets_must_match() -> None:
    groups = _groups()
    groups[1].layer_names[-1] = "model.layers.46.self_attn.indexer.raw_key_cache"
    with pytest.raises(ValueError, match="one-to-one source-layer mapping"):
        get_qwen4_exp_pool_bytes_per_block(groups)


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
    pool_bytes = get_qwen4_exp_pool_bytes_per_block(groups)
    assert pool_bytes == required_bytes // required_blocks
    assert {t.size for t in planned.kv_cache_tensors} == {required_bytes}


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

    pool_block_bytes = get_qwen4_exp_pool_bytes_per_block(merged)
    assert pool_block_bytes is not None
    bytes_after = planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), vllm_config, merged)
    assert bytes_after == blocks_after * pool_block_bytes
    assert bytes_before - bytes_after == 33 * gdn_blocks_each * pool_block_bytes

    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        merged,
        10**9,
    )
    assert config is not None
    gdn_names = {name for group in gdn_merged for name in group.layer_names}
    descriptors = [tensor for tensor in config.kv_cache_tensors if set(tensor.layers) & gdn_names]
    assert len(descriptors) == sum(len(group.layer_names) for group in gdn_merged)

    _, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch, use_main=True)
    names = [group.layer_names[0] for group in gdn_merged]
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
        ["model.ple"], replace(groups[4].kv_cache_spec, shapes=((20001,),), page_size_padded=None)
    )
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    assert config is not None
    _, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch, use_main=True)
    ple = caches["model.ple"][0]
    assert ple.is_contiguous()
    assert ple.shape == (3, 20001)
    assert {t.size for t in config.kv_cache_tensors} == {3 * get_qwen4_exp_pool_bytes_per_block(groups)}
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
    pool_bytes = get_qwen4_exp_pool_bytes_per_block(groups)
    assert pool_bytes is not None
    assert pool_bytes > 0


@pytest.mark.parametrize("override", [None, 7])
def test_platform_builder_uses_qwen_pool_accounting(override) -> None:
    groups = _groups()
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
    num_blocks = 3 if vllm_version_is("0.34.0") else expected_blocks
    result = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    expected = get_qwen4_exp_kv_cache_config(config, groups, 3 * pool_bytes)
    assert result.num_blocks == expected_blocks
    assert result.kv_cache_tensors == expected.kv_cache_tensors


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

    slots = _get_qwen4_exp_cache_slots(groups)
    assert len(slots) >= 4


def test_layout_allows_pp_stage_without_ple_owner() -> None:
    groups = [
        group
        for group in _groups()
        if not isinstance(group.kv_cache_spec, MambaSpec) or len(group.kv_cache_spec.shapes) != 1
    ]

    slots = _get_qwen4_exp_cache_slots(groups)
    assert all(names != ["model.ple"] for _, names in slots)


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
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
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
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, cp_kv_cache_interleave_size=1),
        speculative_config=None,
        num_speculative_tokens=0,
    )
    return groups, runtime_config


def _create_qsa_metadata_builders(group, cache_group, runtime_config, device, kernel_block_size):
    kwargs = {}
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        from tests.ut.kvpp_utils import make_layer_cache_configs
        from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

        kwargs["kv_cache_group"] = KVCacheGroup.from_layers(
            make_layer_cache_configs(get_group_layer_layouts(cache_group))
        )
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
    attn_groups = [
        AttentionGroup(_backend_for_layer(g.layer_names[0], g.kv_cache_spec), g.layer_names, g.kv_cache_spec, i)
        for i, g in enumerate(groups)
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
    caches = attn_utils_v2.unified_allocate_kv_cache(
        config,
        torch.device("cpu"),
        None,
        block_sizes,
        attn_groups=attn_groups,
        shared_layers={},
    )
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    bind_kv_cache_to_layers({name: caches[name]}, {name: layer})
    assert layer.kv_cache.data_ptr() == caches[name].data_ptr()
    assert layer.kv_cache.untyped_storage().data_ptr() == caches[name].untyped_storage().data_ptr()
    keys_per_page = kernel_block_size // 4
    factor = manager_block_size // kernel_block_size
    assert layer.kv_cache.shape == (3 * factor, keys_per_page, 1, spec.head_size)
    assert builder.storage_block_size == keys_per_page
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
    layers = [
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
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes

    groups, runtime_config = _qsa_page_test_config(manager_block_size)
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
            layers[name] = qsa.AscendQSACompressedKeyCache(
                head_size=spec.head_size,
                dtype=spec.dtype,
                prefix=name,
                cache_config=runtime_config.cache_config,
                compress_ratio=4,
                vllm_config=runtime_config,
            )
        else:
            backend = (
                qsa.AscendQSABackend
                if name in main_names
                else _backend_for_layer(name, spec)
            )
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
    main_group, compressed_group = grouped[0]
    expected_compressed_backend = (
        qsa.AscendQSACompressedKeyBackend if manager_block_size % 512 == 0 else qsa.QSAIndexerBackend
    )
    assert compressed_group.backend is expected_compressed_backend
    block_sizes = prepare_ascend_kernel_block_sizes(config, grouped)
    assert block_sizes[0] == expected_group_block_size
    caches = attn_utils_v2.allocate_kv_cache_main(config, device, None, block_sizes)

    for group in (main_group, compressed_group):
        _create_qsa_metadata_builders(group, config.kv_cache_groups[0], runtime_config, device, block_sizes[0])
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
    compressed_name = compressed_group.layer_names[0]
    compressed_layer = layers[compressed_name]
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    bind_kv_cache_to_layers({compressed_name: caches[compressed_name]}, {compressed_name: compressed_layer})
    compressed_cache = compressed_layer.kv_cache
    expected_keys_per_page = (manager_block_size // expected_compressed_factor) // 4
    assert compressed_cache.shape == (config.num_blocks * expected_compressed_factor, expected_keys_per_page, 1, 32)
    _assert_qsa_compressed_page_boundary(compressed_cache, compressed_metadata, manager_table, manager_block_size)


def test_whole_page_sharing_uses_one_tp4_page_for_qsa_or_complete_gdn(monkeypatch):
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
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
        num_blocks=3,
    )
    assert config is not None
    _, caches, _ = _allocate_mrv2_kv_cache(
        config, monkeypatch, use_main=True, kernel_block_sizes=[128, 8, 128, 896, 896, 896]
    )
    k, _ = caches["model.layers.11.self_attn.attn"]
    gdn_conv, gdn_ssm = caches["model.layers.0.linear_attn"]
    assert k.data_ptr() == gdn_conv.data_ptr()
    assert gdn_ssm.data_ptr() > gdn_conv.data_ptr()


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
    from vllm_ascend.utils import vllm_version_is

    builder = AscendKVCacheConfigBuilder()
    aligned_inputs = aligned if vllm_version_is("0.34.0") else make_layer_cache_configs(aligned)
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
        (26, 256, 13 * main_page + 13 * 4096),
        (13, 8, 13 * 512),
        (12, 128, 12 * 33280),
        (12, 128, 12 * 33280),
        (12, 128, 12 * 33280),
        (1, 128, 1280),
    ]
    pool_bytes = get_qwen4_exp_pool_bytes_per_block(groups)
    assert pool_bytes is not None
    expected_backing = 5 * pool_bytes
    assert all(t.size == expected_backing for t in plan.kv_cache_tensors)
    assert plan.kv_cache_tensors[-1].layers == ["model.ple"]
    assert plan.kv_cache_tensors[-1].size == expected_backing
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
    from vllm_ascend.utils import vllm_version_is

    raw_inputs = raw_specs if vllm_version_is("0.34.0") else make_layer_cache_configs(raw_specs)
    aligned_inputs = aligned_specs if vllm_version_is("0.34.0") else make_layer_cache_configs(aligned_specs)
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
