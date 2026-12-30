# mypy: disable-error-code="operator, union-attr"
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.config.kv_transfer import KVTransferConfig
from vllm.model_executor.models import ModelRegistry
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests import kv_cache_utils as cache_storage
from tests.ut.cache_fixtures import MambaLayout, first_layout, make_cache_group
from tests.ut.kvpp_utils import cache_block_bytes, cache_model_config, make_layer_cache_configs
from vllm_ascend.attention.kv_cache_interface import CircularBufferSpec, create_cache_component_views
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.common.draft_cache import _annotate_dspark_groups
from vllm_ascend.models.qwen4_exp.cache_config import (
    Qwen4ExpCacheMixin,
    _merge_mamba_state_groups,
    _merge_qsa_composite_groups,
    _prepare_qsa_composite_groups,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_kv_cache_groups,
)
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is


def _qwen_block_bytes(groups):
    runtime = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=None))
    plan = get_qwen4_exp_kv_cache_config(runtime, groups, num_blocks=1)
    return plan.kv_cache_tensors[0].size if plan is not None else None


def _groups() -> list[KVCacheGroup]:
    # Match vLLM alignment: 256 tokens cover the full 33KiB GDN page.
    sources = [
        "model.layers.11.self_attn",
        "model.layers.47.self_attn",
        "model.mtp.layers.48.self_attn",
    ]
    main = AttentionSpec(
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
        make_cache_group(
            [f"{source}.attn" for source in sources],
            main,
        ),
        make_cache_group(
            [f"{source}.indexer.raw_key_cache" for source in raw_sources],
            raw,
        ),
        make_cache_group(
            [f"{source}.indexer.compressed_key_cache" for source in compressed_sources],
            compressed,
        ),
        make_cache_group(
            [
                "model.layers.0.linear_attn",
                "model.layers.1.linear_attn",
            ],
            gdn,
        ),
        make_cache_group(["model.ple"], ple),
        make_cache_group(["model.cache_only_layers.0"], hidden),
    ]


def _ungrouped_qwen_specs() -> dict[str, KVCacheSpec]:
    main = AttentionSpec(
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
    gdn = MambaLayout(
        block_size=128,
        shapes=((64, 4), (128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        params=MambaManager.Params(enable_prefix_caching=True, num_speculative_blocks=3),
    )
    ple = MambaLayout(
        block_size=128,
        shapes=((128, 5),),
        dtypes=(torch.bfloat16,),
        tp_replicated=True,
        params=MambaManager.Params(enable_prefix_caching=True, num_speculative_blocks=3),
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
def bf16_alignment_groups() -> list[KVCacheGroup]:
    groups = _groups()
    groups[1] = make_cache_group(groups[1].layer_names, replace(first_layout(groups[1]), head_size=36))
    return groups


@pytest.mark.parametrize("num_blocks", [4035, 4036])
def test_bf16_qsa_slot_alignment(bf16_alignment_groups: list[KVCacheGroup], num_blocks: int) -> None:
    groups = bf16_alignment_groups
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=None,
                prefix_cache_retention_interval=None,
            )
        ),
        groups,
        num_blocks=num_blocks,
    )
    assert config is not None
    descriptors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    for name in groups[0].layer_names:
        desc = descriptors[name]
        assert desc.offset % 128 == 0
        assert desc.block_stride == 65536
    pool_bytes = _qwen_block_bytes(groups)
    assert pool_bytes is not None
    assert {tensor.size for tensor in config.kv_cache_tensors} == {num_blocks * pool_bytes}


def test_main_planner_uses_one_shared_backing_geometry() -> None:
    groups = _groups()
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=None,
                prefix_cache_retention_interval=None,
            )
        ),
        groups,
        num_blocks=3,
    )
    assert config is not None
    assert config.num_blocks == 3
    tensors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    assert {tensor.size for tensor in tensors.values()} == {3 * _qwen_block_bytes(groups)}
    for main, gdn in zip(groups[0].layer_names[:2], groups[3].layer_names, strict=True):
        assert tensors[main].offset == tensors[gdn].offset
        assert tensors[main].block_stride == tensors[gdn].block_stride == first_layout(groups[0]).page_size_bytes
    assert len({tensors[name].offset for name in groups[3].layer_names}) == len(groups[3].layer_names)
    assert tensors["model.ple"].block_stride == 128 * 5 * 2
    assert tensors["model.ple"].offset != tensors["model.cache_only_layers.0"].offset


def test_qsa_source_sets_must_match() -> None:
    groups = _groups()
    layouts = groups[1].kv_cache_specs
    layouts["model.layers.46.self_attn.indexer.raw_key_cache"] = layouts.pop(groups[1].layer_names[-1])
    with pytest.raises(ValueError, match="one-to-one source-layer mapping"):
        _qwen_block_bytes(groups)


def test_qsa_76_input_specs_restore_composite_block_table_lifetimes() -> None:
    specs = _ungrouped_qwen_specs()
    groups = [make_cache_group([name], spec) for name, spec in specs.items()]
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
    first_composite_spec = next(iter(composite[0].kv_cache_specs.values()))
    assert isinstance(first_composite_spec, AttentionSpec)
    assert not isinstance(first_composite_spec, MLAAttentionSpec)
    assert "model.layers.51.self_attn.attn" in composite[0].layer_names
    assert len(raw) == 1
    assert len(raw[0].layer_names) == 13
    assert "model.layers.51.self_attn.indexer.raw_key_cache" in raw[0].layer_names


def test_qwen4_cache_admission_matches_unified_planner_allocation() -> None:
    specs = _ungrouped_qwen_specs()
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    groups = _merge_qsa_composite_groups(
        [make_cache_group([name], spec) for name, spec in specs.items()],
        specs,
        *owners,
    )
    vllm_config = SimpleNamespace(
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
            max_model_len=135168,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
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
    required_blocks = sum(group.max_allocated_blocks_per_request(vllm_config) for group in groups)
    planned = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(vllm_config, groups, required_blocks)
    assert planned.num_blocks == required_blocks
    assert {tensor.size for tensor in planned.kv_cache_tensors} == {required_bytes}


def test_mamba_state_groups_merge_shares_one_block_table() -> None:
    """36 GDN layers use three block tables over 13 shared slots."""
    specs = _ungrouped_qwen_specs()
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    groups = _merge_qsa_composite_groups(
        [make_cache_group([name], spec) for name, spec in specs.items()],
        specs,
        *owners,
    )
    vllm_config = SimpleNamespace(
        model_config=cache_model_config(
            Qwen4ExpCacheMixin, max_model_len=135168, hf_config=SimpleNamespace(model_type="qwen4_exp")
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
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
        members = group.kv_cache_specs.values()
        return all(isinstance(member, MambaSpec) and len(member.shapes) == 2 for member in members)

    def required_blocks(group_list) -> int:
        return sum(g.max_allocated_blocks_per_request(vllm_config) for g in group_list)

    gdn_groups = [g for g in groups if is_gdn_group(g)]
    assert len(gdn_groups) == 36
    assert all(len(g.layer_names) == 1 for g in gdn_groups)
    gdn_blocks_each = required_blocks(gdn_groups[:1])

    blocks_before = required_blocks(groups)
    bytes_before = planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), vllm_config, groups)

    merged = _merge_mamba_state_groups(groups, 13, set())

    gdn_merged = [g for g in merged if is_gdn_group(g)]
    assert [group.layer_names for group in gdn_merged] == [
        [f"model.layers.{index}.linear_attn" for index in range(offset, 48, 4)] for offset in range(3)
    ]
    # PLE (single-shape MambaSpec) keeps its own group.
    ple_groups = [
        g for g in merged if all(isinstance(s, MambaSpec) and len(s.shapes) == 1 for s in g.kv_cache_specs.values())
    ]
    assert len(ple_groups) == 1
    assert len(merged) == len(groups) - 33

    blocks_after = required_blocks(merged)
    assert blocks_before - blocks_after == 33 * gdn_blocks_each

    pool_block_bytes = _qwen_block_bytes(merged)
    assert pool_block_bytes is not None

    bytes_after = planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), vllm_config, merged)
    assert bytes_after == blocks_after * pool_block_bytes
    assert bytes_before - bytes_after == 33 * gdn_blocks_each * pool_block_bytes

    # Every group reuses the same 13-slot backing, but its block table owns
    # distinct live IDs. Verify both the alias and the non-overlapping writes.
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
        ),
        merged,
        num_blocks=3,
    )
    assert config is not None
    descriptors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    main_names = [name for name in specs if name.endswith(".attn")]
    main_offsets = {descriptors[name].offset for name in main_names}
    assert len(main_offsets) == 13
    backing = torch.zeros(config.kv_cache_tensors[0].size, dtype=torch.int8)
    views = []
    for group in gdn_merged:
        offsets = {descriptors[name].offset for name in group.layer_names}
        assert offsets <= main_offsets
        assert len(offsets) == len(group.layer_names)
        name = group.layer_names[0]
        descriptor = descriptors[name]
        spec = specs[name]
        assert isinstance(spec, MambaSpec)
        _, ssm = create_cache_component_views(
            backing[descriptor.offset : descriptor.offset + 3 * descriptor.block_stride],
            tuple((3, *shape) for shape in spec.shapes),
            spec.dtypes,
            descriptor.block_stride,
        )
        views.append(ssm)
    assert len({view.data_ptr() for view in views}) == 1
    for block_id, view in enumerate(views):
        view[block_id].fill_(block_id + 1)
    for view in views:
        for block_id in range(3):
            torch.testing.assert_close(view[block_id], torch.full_like(view[block_id], block_id + 1))


def test_state_group_packing_preserves_draft_and_state_lifetime_boundaries():
    spec = next(spec for name, spec in _ungrouped_qwen_specs().items() if name.endswith("linear_attn"))
    groups = [
        make_cache_group(["target.0"], spec),
        make_cache_group(["draft.0"], spec),
        make_cache_group(["checkpoint.0"], replace(spec, params=replace(spec.params, num_prefill_checkpoint_blocks=1))),
        make_cache_group(["target.1"], spec),
    ]
    packed = _merge_mamba_state_groups(groups, 13, {"draft.0"})
    assert [group.layer_names for group in packed] == [
        ["target.0", "target.1"],
        ["draft.0"],
        ["checkpoint.0"],
    ]
    assert _merge_mamba_state_groups(packed, 13, {"draft.0"}) == packed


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
    expected_mamba_block_size = 896 if cache_mode == "align" or vllm_version_is("0.31.0") else None
    assert cache.mamba_block_size == expected_mamba_block_size
    assert cache.mamba_page_size_padded == 896 * 1024


@pytest.mark.parametrize(
    ("cache_dtype", "probe_dtype", "kv_format", "expected_per_token"),
    [
        ("mxfp8", torch.float8_e4m3fn, "MXFP8_C8", 2 * 2 * (256 + 256 // 32)),
        ("mxfp4", torch.uint8, "MXFP4_C4", 2 * 2 * (256 // 2 + 256 // 32)),
    ],
)
def test_mx_one_token_probe_matches_layer_page_size(cache_dtype, probe_dtype, kv_format, expected_per_token):
    from vllm.config.vllm import set_current_vllm_config

    from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend, AscendQwen4ExpQSAAttention

    block_size = 896
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            block_size=block_size,
            kv_cache_dtype_skip_layers=[],
        ),
        quant_config=None,
    )
    probe_spec = AttentionSpec(
        block_size=1,
        num_kv_heads=2,
        head_size=256,
        dtype=probe_dtype,
    )
    bf16_probe = AttentionSpec(
        block_size=1,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        qsa_kv_format=getattr(QSAKVCacheFormat, kv_format),
        num_kv_heads=2,
        head_dim=256,
    )
    real_spec = AscendQwen4ExpQSAAttention.get_kv_cache_spec(layer, vllm_config)
    with set_current_vllm_config(vllm_config):
        main_probe = AscendQSABackend.customize_spec(probe_spec)
        delegated_probe = AscendQSAIndexerBackend.customize_spec(probe_spec)
        skipped_probe = AscendQSABackend.customize_spec(bf16_probe)

    assert main_probe.page_size_bytes == delegated_probe.page_size_bytes == expected_per_token
    assert main_probe.page_size_bytes * block_size == real_spec.page_size_bytes
    assert delegated_probe.page_size_bytes * block_size == real_spec.page_size_bytes
    # Skipped/draft BF16 probes must retain BF16 sizing.
    assert skipped_probe.page_size_bytes == 2 * 2 * 256 * 2


@pytest.mark.parametrize(
    ("cache_dtype", "kv_format", "expected_block_size", "expected_per_token"),
    [
        ("mxfp8", "MXFP8_C8", 896, 2 * 2 * (256 + 256 // 32)),
        ("mxfp4", "MXFP4_C4", 1536, 2 * 2 * (256 // 2 + 256 // 32)),
    ],
)
@pytest.mark.parametrize(("layout_name", "layout"), [("LBNHC", KVCacheLayout.LBNHC), ("LBHNC", KVCacheLayout.LBHNC)])
@pytest.mark.parametrize("include_skipped_bf16_target", [False, True])
def test_mx_hybrid_block_alignment_and_grouping(
    monkeypatch,
    cache_dtype,
    kv_format,
    expected_block_size,
    expected_per_token,
    layout_name,
    layout,
    include_skipped_bf16_target,
):
    import vllm_ascend.quantization.kv_cache_dtype_handlers  # noqa: F401
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend, AscendQwen4ExpQSAAttention

    # 798 KiB GDN state (30 KiB conv + 768 KiB SSM) with MXFP8/MXFP4 (2 KV heads, head_size=256).
    gdn_base = MambaSpec(block_size=128, shapes=((6, 2560), (12, 128, 128)), dtypes=(torch.bfloat16, torch.float32))
    model_class = SimpleNamespace(get_mamba_specs_from_config=lambda config: [gdn_base])
    monkeypatch.setattr(ModelRegistry, "resolve_model_cls", lambda *args, **kwargs: (model_class, "test"))
    cache = SimpleNamespace(
        cache_dtype=cache_dtype,
        block_size=128,
        mamba_cache_mode="align",
        enable_prefix_caching=True,
        mamba_block_size=None,
        user_specified_mamba_block_size=False,
        mamba_page_size_padded=None,
        kv_cache_dtype_skip_layers=[],
        kv_cache_layout=layout_name,
        get_resolved_kv_cache_layout=lambda: layout,
    )
    config = SimpleNamespace(
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
            use_mla=False,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", indexer_compress_ratio=4),
            architecture="Qwen4ExpForConditionalGeneration",
            dtype=torch.bfloat16,
            get_num_kv_heads=lambda cfg: 2,
            get_head_size=lambda: 256,
            get_mamba_chunk_size=lambda: 64,
        ),
        cache_config=cache,
        speculative_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
        attention_config=SimpleNamespace(hisparse_config=None),
        quant_config=None,
    )
    monkeypatch.setattr(
        NPUPlatform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, cfg: [AscendQSAIndexerBackend, AscendQSABackend]),
    )
    NPUPlatform._align_hybrid_block_size(config, AscendQSAIndexerBackend)
    assert cache.block_size == expected_block_size
    assert cache.mamba_page_size_padded == expected_block_size * expected_per_token

    layer = SimpleNamespace(qsa_kv_format=getattr(QSAKVCacheFormat, kv_format), num_kv_heads=2, head_dim=256)
    main_spec = AscendQwen4ExpQSAAttention.get_kv_cache_spec(layer, config)
    assert main_spec.page_size_bytes == cache.mamba_page_size_padded
    compressed_spec = MLAAttentionSpec(
        block_size=cache.block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    raw_spec = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    specs = {
        "model.layers.0.linear_attn": replace(
            gdn_base,
            block_size=cache.block_size,
            page_size_padded=cache.mamba_page_size_padded,
        ),
        "model.layers.11.self_attn.attn": main_spec,
        "model.layers.11.self_attn.indexer.compressed_key_cache": compressed_spec,
        "model.layers.11.self_attn.indexer.raw_key_cache": raw_spec,
    }
    if include_skipped_bf16_target:
        bf16_spec = AttentionSpec(
            block_size=cache.block_size,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.bfloat16,
        )
        specs.update(
            {
                "model.layers.23.self_attn.attn": bf16_spec,
                "model.layers.23.self_attn.indexer.compressed_key_cache": compressed_spec,
                "model.layers.23.self_attn.indexer.raw_key_cache": raw_spec,
            }
        )
    builder = AscendKVCacheConfigBuilder()
    if vllm_version_is("0.34.0"):
        groups = builder.get_kv_cache_groups(config, specs)
    else:
        from tests.ut.kvpp_utils import make_layer_cache_configs

        groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(specs))
    layer_layouts = {}
    for group in groups:
        layer_layouts.update(group.kv_cache_specs)
    assert layer_layouts["model.layers.11.self_attn.attn"].page_size_bytes == main_spec.page_size_bytes
    assert layer_layouts["model.layers.11.self_attn.attn"].page_size_padded is None
    assert (
        layer_layouts["model.layers.11.self_attn.indexer.compressed_key_cache"].page_size_bytes
        == compressed_spec.page_size_bytes
    )
    assert layer_layouts["model.layers.11.self_attn.indexer.compressed_key_cache"].page_size_padded is None
    assert layer_layouts["model.layers.11.self_attn.indexer.raw_key_cache"].page_size_bytes == raw_spec.page_size_bytes
    assert layer_layouts["model.layers.0.linear_attn"].page_size_padded is None
    assert layer_layouts["model.layers.0.linear_attn"].page_size_bytes == gdn_base.real_page_size_bytes
    if include_skipped_bf16_target:
        assert layer_layouts["model.layers.23.self_attn.attn"].page_size_bytes == bf16_spec.page_size_bytes
        assert layer_layouts["model.layers.23.self_attn.attn"].page_size_padded is None
        assert (
            layer_layouts["model.layers.23.self_attn.indexer.compressed_key_cache"].page_size_bytes
            == compressed_spec.page_size_bytes
        )


def test_large_ple_uses_one_private_bank_without_expanding_shared_slots() -> None:
    groups = _groups()
    groups[4] = make_cache_group(
        ["model.ple"], replace(first_layout(groups[4]), shapes=((20001,),), page_size_padded=65536)
    )
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
        ),
        groups,
        num_blocks=3,
    )
    assert config is not None
    ple = next(tensor for tensor in config.kv_cache_tensors if tensor.layers == ["model.ple"])
    main = next(tensor for tensor in config.kv_cache_tensors if tensor.layers == [groups[0].layer_names[0]])
    assert ple.offset >= main.offset + 3 * main.block_stride
    assert ple.block_stride == first_layout(groups[4]).page_size_bytes
    assert main.block_stride == first_layout(groups[0]).page_size_bytes


def test_public_qwen4_grouping_and_pool_charge_match_physical_backing() -> None:
    specs = _ungrouped_qwen_specs()
    original_specs = dict(specs)
    original_groups = [make_cache_group([name], spec) for name, spec in specs.items()]
    calls = []

    def upstream(config, input_specs):
        calls.append((config, {name: layer.spec for name, layer in input_specs.items()}))
        return original_groups

    config = object()
    groups = get_qwen4_exp_kv_cache_groups(config, make_layer_cache_configs(specs), upstream)
    assert specs == original_specs
    assert list(specs) == list(original_specs)
    assert calls == [
        (
            config,
            {
                name: (
                    replace(spec, page_size_padded=65536)
                    if isinstance(spec, (AttentionSpec, MambaSpec)) and spec.page_size_bytes < 65536
                    else spec
                )
                for name, spec in original_specs.items()
            },
        )
    ]
    assert groups is not None
    assert len(groups) == 6
    assert sorted(name for group in groups for name in group.layer_names) == sorted(specs)
    expected_page_bytes = sum(spec.page_size_bytes for name, spec in specs.items() if not name.endswith(".linear_attn"))
    assert _qwen_block_bytes(groups) == expected_page_bytes


def test_qsa_hisparse_publishes_transfer_metadata_without_pool_planning(monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner
    from vllm_ascend.hisparse import host_pool

    runtime = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
        model_config=cache_model_config(Qwen4ExpCacheMixin, hf_config=SimpleNamespace(model_type="qwen4_exp")),
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
    )
    placed = SimpleNamespace()

    def unexpected_pool(*args, **kwargs):
        pytest.fail("QSA HiSparse must bypass shared host pooling and layerwise reuse")

    monkeypatch.setattr(host_pool, "plan_shared_host_pool", unexpected_pool)
    monkeypatch.setattr(cache_planner, "plan_layerwise_cache_reuse", unexpected_pool)
    monkeypatch.setattr(planning.DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", lambda *args: placed)
    result = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(runtime, _groups(), 8)
    assert result is placed
    assert result.kv_transfer_config is runtime.kv_transfer_config
    assert result.scheduler_metadata_fields == ("kv_transfer_config",)


def test_platform_builder_uses_qwen_pool_accounting() -> None:
    pytest.importorskip("vllm.v1.core.kv_cache_planning")

    groups = _groups()
    expected = _qwen_block_bytes(groups)
    assert expected is not None
    runtime = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
        model_config=cache_model_config(Qwen4ExpCacheMixin, hf_config=SimpleNamespace(model_type="qwen4_exp")),
    )
    assert cache_block_bytes(runtime, groups) == expected


def test_qwen4_exp_worker_without_qsa_uses_unified_allocation(monkeypatch) -> None:
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend

    runtime = SimpleNamespace(
        additional_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        kv_transfer_config=None,
    )
    gdn_group = next(
        group
        for group in _groups()
        if isinstance(first_layout(group), MambaSpec) and not first_layout(group).tp_replicated
    )
    second_gdn_group = make_cache_group(
        [f"model.layers.{index + 2}.linear_attn" for index in range(len(gdn_group.layer_names))],
        first_layout(gdn_group),
    )
    groups = [gdn_group, second_gdn_group]

    assert _qwen_block_bytes(groups) is None
    assert get_qwen4_exp_kv_cache_config(runtime, groups, num_blocks=1) is None

    builder = AscendKVCacheConfigBuilder()
    default_builder = planning.DefaultKVCacheConfigBuilder()
    pool_bytes = cache_block_bytes(runtime, groups)
    expected_pool_bytes = planning._pool_bytes_per_block_from_builder(default_builder, runtime, groups)
    assert pool_bytes == expected_pool_bytes
    expected_block_bytes = len(gdn_group.layer_names) * first_layout(gdn_group).page_size_bytes
    if pool_bytes is not None:
        assert pool_bytes == expected_block_bytes

    config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    expected_config = default_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert config.num_blocks == expected_config.num_blocks == 3
    assert config.kv_cache_tensors == expected_config.kv_cache_tensors
    assert {tensor.size for tensor in config.kv_cache_tensors} == {3 * expected_block_bytes}
    layer_starts = {
        name: tensor.offset + index * tensor.layer_stride
        for tensor in config.kv_cache_tensors
        for index, name in enumerate(tensor.layers)
    }
    first_group_starts = [layer_starts[name] for name in gdn_group.layer_names]
    second_group_starts = [layer_starts[name] for name in second_gdn_group.layer_names]
    assert min(first_group_starts) == min(second_group_starts) == 0
    assert first_group_starts == second_group_starts

    all_names = [name for group in groups for name in group.layer_names]
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendGDNAttentionBackend) for name in all_names}
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)

    caches = cache_storage.allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, [128, 128], shared_layers={}
    )

    assert set(caches) == set(all_names)
    first, second = (caches[name][0] for name in gdn_group.layer_names)
    other_first, other_second = (caches[name][0] for name in second_gdn_group.layer_names)
    assert first.shape == second.shape == other_first.shape == other_second.shape == (3, 64, 4)
    assert len({tensor.untyped_storage().data_ptr() for tensor in (first, second, other_first, other_second)}) == 1
    assert first.data_ptr() != second.data_ptr()
    assert other_first.data_ptr() != other_second.data_ptr()
    assert first.data_ptr() == other_first.data_ptr()
    assert second.data_ptr() == other_second.data_ptr()


def _plan_qsa_runtime_cache(monkeypatch, text_model_type, outer_model_type, manager_block_size, indexer_dtype):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.gpu.attn_utils import prepare_kernel_block_sizes

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend

    runtime = SimpleNamespace(
        additional_config=None,
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
            hf_config=SimpleNamespace(model_type=outer_model_type),
            hf_text_config=SimpleNamespace(model_type=text_model_type),
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
    )
    specs = {}
    layers = {}
    for group in _groups():
        spec = first_layout(group)
        if isinstance(spec, HiddenStateCacheSpec):
            backend = CacheOnlyAttentionBackend
        elif isinstance(spec, MambaSpec):
            backend = PleShortConvAttentionBackend if spec.tp_replicated else AscendGDNAttentionBackend
            if spec.tp_replicated:
                spec = replace(spec, shapes=((3, 5),), page_size_padded=4096)
            else:
                spec = replace(spec, page_size_padded=100000)
        elif isinstance(spec, CircularBufferSpec):
            backend = AscendQSAIndexerBackend
            spec = replace(spec, head_size=44, page_size_padded=1024)
        elif isinstance(spec, MLAAttentionSpec):
            backend = AscendQSAIndexerBackend
            spec = replace(spec, block_size=manager_block_size, dtype=indexer_dtype, page_size_padded=16384)
        else:
            backend = AscendQSABackend
            spec = AscendQSABackend.customize_spec(
                replace(spec, block_size=manager_block_size, page_size_padded=100000)
            )
        for name in group.layer_names:
            specs[name] = spec
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)

    builder = AscendKVCacheConfigBuilder()
    if vllm_version_is("0.34.0"):
        groups = builder.get_kv_cache_groups(runtime, specs)
    else:
        from tests.ut.kvpp_utils import make_layer_cache_configs

        groups = builder.get_kv_cache_groups(runtime, make_layer_cache_configs(specs))
    num_blocks = 3
    config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks)
    cost = cache_block_bytes(runtime, groups)
    descriptors = config.kv_cache_tensors
    assert len(descriptors) == len(specs)
    assert {tensor.size for tensor in descriptors} == {num_blocks * cost}
    slots = sorted({(tensor.offset, tensor.block_stride) for tensor in descriptors})
    assert all(offset % 16 == 0 for offset, _ in slots)
    for (offset, stride), (following, _) in zip(slots, slots[1:], strict=False):
        assert offset + num_blocks * stride <= following

    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    attn_groups: list[list[Any]] = [[] for _ in groups]
    for group in cache_storage.cache_groups(config, layers, {}):
        attn_groups[group.kv_cache_group_id].append(group)
    kernel_sizes = prepare_kernel_block_sizes(config, attn_groups)
    return runtime, config, kernel_sizes


@pytest.mark.parametrize(
    ("text_model_type", "outer_model_type", "manager_block_size", "indexer_dtype"),
    [
        ("qwen4_exp_text", "qwen4_exp", 384, torch.float8_e4m3fn),
        ("qwen4_exp", "qwen4_exp", 128, torch.bfloat16),
        ("qwen4_exp_mtp", "qwen4_exp", 256, torch.bfloat16),
    ],
)
def test_qsa_unified_allocation_preserves_runtime_views(
    monkeypatch, text_model_type, outer_model_type, manager_block_size, indexer_dtype
) -> None:
    _, config, kernel_sizes = _plan_qsa_runtime_cache(
        monkeypatch, text_model_type, outer_model_type, manager_block_size, indexer_dtype
    )
    num_blocks = config.num_blocks
    caches = cache_storage.allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, kernel_sizes, shared_layers={}
    )
    source = "model.layers.11.self_attn"
    keys, values = caches[f"{source}.attn"]
    raw = caches[f"{source}.indexer.raw_key_cache"]
    compressed = caches[f"{source}.indexer.compressed_key_cache"]
    conv, ssm = caches["model.layers.0.linear_attn"]
    ple_spec = next(g.kv_cache_specs["model.ple"] for g in config.kv_cache_groups if "model.ple" in g.kv_cache_specs)
    (ple,) = cache_storage.split_mamba_states(ple_spec, caches["model.ple"])
    hidden = caches["model.cache_only_layers.0"]
    kernel_pages = num_blocks * (manager_block_size // 128)
    assert keys.shape == values.shape == (kernel_pages, 128, 1, 64)
    assert values.data_ptr() - keys.data_ptr() == keys[0].nbytes
    assert keys.stride(0) * keys.element_size() == 2 * keys[0].nbytes
    assert raw.shape == (num_blocks, 8, 1, 44) and raw.is_contiguous()
    assert compressed.shape == (kernel_pages, 32, 1, 32) and compressed.is_contiguous()
    assert compressed.dtype == indexer_dtype
    assert conv.shape == (num_blocks, 64, 4) and ssm.shape == (num_blocks, 128, 128)
    assert ple.shape == (num_blocks, 3, 5) and ple.is_contiguous()
    ple_tensor = next(tensor for tensor in config.kv_cache_tensors if tensor.layers == ["model.ple"])
    assert ple_tensor.block_stride == 3 * 5 * 2
    hidden_group = next(
        i for i, group in enumerate(config.kv_cache_groups) if "model.cache_only_layers.0" in group.layer_names
    )
    hidden_kernel = kernel_sizes[hidden_group]
    assert 128 % hidden_kernel == 0
    assert hidden.shape == (num_blocks * (128 // hidden_kernel), 1, hidden_kernel, 64)
    components = (keys, values, raw, compressed, conv, ssm, ple, hidden)
    assert len({component.untyped_storage().data_ptr() for component in components}) == 1

    if manager_block_size == 128:
        assert conv.data_ptr() != keys.data_ptr()
    else:
        assert conv.data_ptr() == keys.data_ptr()
        assert conv.stride(0) * conv.element_size() == manager_block_size // 128 * 2 * keys[0].nbytes
        conv[1].fill_(3)
        assert torch.count_nonzero(keys[: manager_block_size // 128]) == 0
        assert torch.count_nonzero(keys[manager_block_size // 128 :]) > 0
        conv[1].zero_()

    keys[0].fill_(7)
    raw[1, ..., 32:].view(torch.int64).fill_(42)
    assert torch.all(keys[0] == 7) and torch.count_nonzero(keys[1:]) == 0
    for component in (values, compressed, conv[1:], ssm[1:], ple, hidden):
        assert torch.count_nonzero(component.view(torch.int8)) == 0


def _qsa_page_test_config(manager_block_size, *, user_specified_block_size=False, kv_transfer_config=None):
    groups = [
        make_cache_group(
            group.layer_names,
            first_layout(group)
            if isinstance(first_layout(group), CircularBufferSpec)
            else replace(first_layout(group), block_size=manager_block_size),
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
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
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
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            max_dcp_size=1,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        speculative_config=None,
        num_speculative_tokens=0,
        use_v2_model_runner=True,
    )
    return groups, runtime_config


def _create_qsa_metadata_builders(group, cache_group, runtime_config, device, kernel_block_size):
    kwargs = {}
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        from tests.ut.kvpp_utils import make_layer_cache_configs

        kwargs["kv_cache_group"] = KVCacheGroup.from_layers(make_layer_cache_configs(cache_group.kv_cache_specs))
    group.create_metadata_builders(runtime_config, device, kernel_block_size=kernel_block_size, **kwargs)


def _qsa_page_test_layers(specs, runtime_config, compressed_cache_cls=None):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.models.qwen4_exp import qsa

    compressed_cls = compressed_cache_cls or qsa.AscendQSACompressedKeyCache
    layers = {}
    for name, spec in specs.items():
        if isinstance(spec, HiddenStateCacheSpec):
            backend = CacheOnlyAttentionBackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
        elif isinstance(spec, MambaSpec):
            backend = PleShortConvAttentionBackend if spec.tp_replicated else AscendGDNAttentionBackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
        elif isinstance(spec, CircularBufferSpec):
            layers[name] = SimpleNamespace(get_attn_backend=lambda: qsa.AscendQSAIndexerBackend)
        elif isinstance(spec, MLAAttentionSpec):
            layers[name] = compressed_cls(
                head_size=spec.head_size,
                dtype=spec.dtype,
                prefix=name,
                cache_config=runtime_config.cache_config,
                compress_ratio=4,
                vllm_config=runtime_config,
            )
        else:
            layers[name] = SimpleNamespace(get_attn_backend=lambda: qsa.AscendQSABackend)
    return layers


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

    runtime_config, config, kernel_sizes = _plan_qsa_runtime_cache(
        monkeypatch, "qwen4_exp_text", "qwen4_exp", 256, torch.bfloat16
    )
    runtime_config.cache_config.cache_dtype = "auto"
    runtime_config.cache_config.block_size = 256
    runtime_config.__dict__.update(compilation_config=SimpleNamespace(static_forward_context={}))
    caches = cache_storage.allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, kernel_sizes, shared_layers={}
    )
    raw_name = next(
        name for group in config.kv_cache_groups for name in group.layer_names if name.endswith(".raw_key_cache")
    )
    raw_tensor = caches[raw_name]
    raw_layer = qsa.AscendQSARawKeyCache(
        head_size=32,
        dtype=raw_tensor.dtype,
        prefix=raw_name,
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        cache_rope_positions=True,
        vllm_config=runtime_config,
    )
    bind_kv_cache_to_layers({raw_name: caches[raw_name]}, {raw_name: raw_layer})
    assert raw_layer.key_cache.shape == (3, 8, 1, 32)
    assert raw_layer.rope_position_cache.shape == (3, 8, 1, 3)
    assert raw_layer.key_cache.untyped_storage().data_ptr() == raw_tensor.untyped_storage().data_ptr()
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


@pytest.mark.parametrize("manager_block_size", [512, 1024])
def test_qsa_pcp_negotiates_shared_pages_and_keeps_large_indexer_pages(manager_block_size):
    from vllm.v1.worker.utils import select_common_block_size

    from vllm_ascend.models.qwen4_exp import qsa

    main = qsa.AscendQSABackend
    indexer = qsa.AscendPCPQSACompressedKeyBackend
    # Core checks for a common size before the hook restores the manager size.
    assert select_common_block_size(manager_block_size, [main, indexer]) == qsa.GBSA_PAGE_SIZE
    assert select_common_block_size(manager_block_size, [indexer]) == qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE


def test_qsa_hisparse_dense_mtp_draft_preserves_blnhc_layout():
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts

    from vllm_ascend.models.qwen4_exp import hisparse, qsa

    assert list(
        get_supported_kv_cache_layouts(
            [
                hisparse.AscendQSAHiSparseBackend,
                qsa.AscendQSAHiSparseDraftBackend,
                qsa.AscendQSAIndexerBackend,
                qsa.AscendQSACompressedKeyBackend,
            ]
        )
    ) == [KVCacheLayout.BLNHC]


@pytest.mark.parametrize(
    ("manager_block_size", "kernel_block_size"),
    [(256, 128), (384, 128), (768, 128), (512, 512)],
)
def test_compressed_qsa_builder_and_cache_use_matching_pages(monkeypatch, manager_block_size, kernel_block_size):
    from vllm.v1.worker.gpu.attn_utils import prepare_kernel_block_sizes
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa

    groups, runtime_config = _qsa_page_test_config(manager_block_size)
    config = get_qwen4_exp_kv_cache_config(runtime_config, groups, num_blocks=3)
    assert config is not None
    specs = {name: spec for group in groups for name, spec in group.kv_cache_specs.items()}
    layers = _qsa_page_test_layers(specs, runtime_config)
    compressed_group = groups[2]
    spec = first_layout(compressed_group)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime_config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    name = compressed_group.layer_names[0]
    layer = layers[name]
    pcp_layer = qsa.AscendPCPQSACompressedKeyCache(
        head_size=spec.head_size,
        dtype=spec.dtype,
        prefix=f"{name}.pcp",
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        vllm_config=runtime_config,
    )
    attn_groups = cache_storage.cache_groups(config, layers, {})
    grouped: list[list[AttentionGroup]] = [[] for _ in config.kv_cache_groups]
    for attn_group in attn_groups:
        grouped[attn_group.kv_cache_group_id].append(attn_group)
    group = grouped[2][0]
    block_sizes = prepare_kernel_block_sizes(config, grouped)
    if kernel_block_size == 512:
        assert group.backend is qsa.AscendQSACompressedKeyBackend
        assert pcp_layer.get_attn_backend() is qsa.AscendPCPQSACompressedKeyBackend
        assert block_sizes[2] == manager_block_size
    else:
        assert group.backend is qsa.AscendQSAIndexerBackend
        assert pcp_layer.get_attn_backend() is qsa.AscendPCPQSAIndexerBackend
    # The MRV2 metadata factory refines the manager size using this backend.
    _create_qsa_metadata_builders(group, config.kv_cache_groups[2], runtime_config, torch.device("cpu"), block_sizes[2])
    builder = group.get_metadata_builder(0)
    caches = cache_storage.allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, block_sizes, attn_groups=attn_groups, shared_layers={}
    )
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    compressed_tensor = caches[name]
    bind_kv_cache_to_layers({name: caches[name]}, {name: layer})
    assert layer.kv_cache is compressed_tensor
    keys_per_page = kernel_block_size // 4
    factor = manager_block_size // kernel_block_size
    assert layer.kv_cache.shape == (3 * factor, keys_per_page, 1, spec.head_size)
    assert builder.storage_block_size == keys_per_page
    assert layer.kv_cache.untyped_storage().data_ptr() == compressed_tensor.untyped_storage().data_ptr()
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
    spec = first_layout(groups[2])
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
        else (qsa.AscendQSAIndexerBackend, qsa.AscendPCPQSAIndexerBackend)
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
    ("cache_cls", "initial_backend", "aligned_backend"),
    [
        ("AscendQSACompressedKeyCache", "AscendQSAIndexerBackend", "AscendQSACompressedKeyBackend"),
        ("AscendPCPQSACompressedKeyCache", "AscendPCPQSAIndexerBackend", "AscendPCPQSACompressedKeyBackend"),
    ],
)
def test_compressed_key_cache_follows_aligned_runtime_block_size(
    cache_cls: str, initial_backend: str, aligned_backend: str
) -> None:
    """Draft MTP compressed-key caches must adopt hybrid-aligned runtime block_size."""
    from vllm_ascend.models.qwen4_exp import qsa

    draft_config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp4", block_size=1280),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    aligned_runtime_config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp4", block_size=2560),
    )
    cache = getattr(qsa, cache_cls)(
        head_size=72,
        dtype=torch.uint8,
        prefix=f"mtp.layers.40.self_attn.indexer.compressed_key_cache.{cache_cls}",
        cache_config=draft_config.cache_config,
        compress_ratio=4,
        vllm_config=draft_config,
    )
    assert cache.get_attn_backend() is getattr(qsa, initial_backend)
    layer_cfg = cache.get_kv_cache_config(aligned_runtime_config)
    assert layer_cfg.spec.block_size == 2560
    assert cache.get_attn_backend() is getattr(qsa, aligned_backend)


@pytest.mark.parametrize(("pcp", "draft_tokens", "capacity"), [(False, 0, 4), (True, 3, 8)])
def test_qsa_raw_ring_keeps_native_capacity_through_grouping_and_kernel_selection(pcp, draft_tokens, capacity):
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
    from vllm.v1.worker.utils import customize_layer_config, select_common_block_size

    from vllm_ascend.models.qwen4_exp import qsa

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        num_speculative_tokens=draft_tokens,
    )
    name = "model.layers.11.self_attn.indexer.raw_key_cache"
    cls = qsa.AscendPCPQSARawKeyCache if pcp else qsa.AscendQSARawKeyCache
    cache = cls(
        head_size=128,
        cache_rope_positions=True,
        dtype=torch.bfloat16,
        prefix=name,
        cache_config=SimpleNamespace(block_size=256),
        compress_ratio=4,
        vllm_config=config,
    )
    backend = cache.get_attn_backend()
    layer = customize_layer_config(backend, cache.get_kv_cache_config(config), name)
    specs = _ungrouped_qwen_specs()
    specs[name] = layer.spec
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None and name in owners[2]
    assert layer.manager_cls is CircularBufferManager
    assert select_common_block_size(layer.spec.block_size, [backend], [layer.spec]) == capacity


def _allocate_qsa_composite_cache(monkeypatch, groups, runtime_config, compressed_cache_cls):
    from vllm.v1.worker.gpu.attn_utils import prepare_kernel_block_sizes
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa

    specs = {name: spec for group in groups for name, spec in group.kv_cache_specs.items()}
    owners = _prepare_qsa_composite_groups(specs)
    assert owners is not None
    main_names, compressed_names, _ = owners
    merged_groups = _merge_qsa_composite_groups(groups, specs, *owners)
    config = get_qwen4_exp_kv_cache_config(runtime_config, merged_groups, num_blocks=3)
    assert config is not None
    assert set(config.kv_cache_groups[0].layer_names) == main_names | compressed_names

    from vllm.v1.worker.utils import select_common_block_size

    layers = _qsa_page_test_layers(specs, runtime_config, compressed_cache_cls=compressed_cache_cls)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime_config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata", qsa.qsa_indexer._build_qsa_metadata_torch)
    device = torch.device("cpu")

    attn_groups = cache_storage.cache_groups(config, layers, {})
    grouped: list[list[AttentionGroup]] = [[] for _ in config.kv_cache_groups]
    # Match Core's backend/spec/query-head grouping for the composite pool.
    by_key: dict[tuple[int, type, object, int], AttentionGroup] = {}
    for group in attn_groups:
        name = group.layer_names[0]
        key = (group.kv_cache_group_id, group.backend, group.kv_cache_spec, getattr(layers[name], "num_heads", 0))
        if key in by_key:
            by_key[key].layer_names.append(name)
        else:
            by_key[key] = group
            grouped[group.kv_cache_group_id].append(group)
    attn_groups = list(by_key.values())
    block_sizes = prepare_kernel_block_sizes(config, grouped)
    for group in attn_groups:
        kernel_size = select_common_block_size(
            block_sizes[group.kv_cache_group_id], [group.backend], [group.kv_cache_spec], [group.layer_names]
        )
        if kernel_size != group.kv_cache_spec.block_size:
            group.kernel_block_size = kernel_size
    import math

    from vllm.v1.kv_cache_interface import compute_layer_kv_cache_shape_bytes
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

    slots = torch.arange(len(config.kv_cache_groups) * 8).reshape(-1, 8)
    per_layer = build_slot_mappings_by_layer(slots, config)
    for name in main_names:
        g = config.kv_cache_groups[0]
        spec = g.kv_cache_specs[name]
        assert g.uses_slot_mapping and spec.uses_slot_mapping and spec.tokens_per_state == 1
        assert per_layer[name].data_ptr() == slots[0].data_ptr()
        shape = compute_layer_kv_cache_shape_bytes(spec, 1, block_sizes[0])
        assert math.prod(shape) == spec.page_size_bytes, (shape, spec.page_size_bytes)
    caches = cache_storage.allocate_cache(
        config, device, KVCacheLayout.LBNHC, block_sizes, attn_groups=attn_groups, shared_layers={}
    )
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
        qsa.AscendQSACompressedKeyBackend if manager_block_size % 512 == 0 else qsa.AscendQSAIndexerBackend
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
    config.parallel_config.max_dcp_size = 2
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
    groups[0] = make_cache_group(
        groups[0].layer_names,
        replace(first_layout(groups[0]), block_size=896, num_kv_heads=2, head_size=128, head_size_v=128),
    )
    groups[2] = make_cache_group(groups[2].layer_names, replace(first_layout(groups[2]), block_size=896))
    groups[3] = make_cache_group(
        groups[3].layer_names,
        replace(
            first_layout(groups[3]),
            block_size=896,
            shapes=((6, 2560), (12, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
        ),
    )
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
        ),
        groups,
        num_blocks=3,
    )
    assert config is not None
    descriptors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    main_desc = descriptors[groups[0].layer_names[0]]
    gdn_desc = descriptors[groups[3].layer_names[0]]
    assert main_desc.offset == gdn_desc.offset == 0
    assert main_desc.block_stride == gdn_desc.block_stride == 896 * 1024
    backing = torch.zeros(main_desc.size, dtype=torch.int8)
    slot = backing[: 3 * main_desc.block_stride]
    (qsa,) = create_cache_component_views(slot, ((3, 896, 2, 256),), (torch.bfloat16,), main_desc.block_stride)
    gdn_conv, gdn_ssm = create_cache_component_views(
        slot, ((3, 6, 2560), (3, 12, 128, 128)), (torch.bfloat16, torch.float32), gdn_desc.block_stride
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


def test_qwen4_exp_planner_is_identical_and_pure_across_raw_and_aligned_specs() -> None:
    base_specs = _ungrouped_qwen_specs()
    main_page = max(
        spec.page_size_bytes
        for name, spec in base_specs.items()
        if name.endswith(".attn") and isinstance(spec, AttentionSpec)
    )
    raw_specs = {
        name: replace(spec, page_size_padded=main_page) if isinstance(spec, MambaSpec) else spec
        for name, spec in base_specs.items()
    }
    aligned_specs = {
        name: (
            replace(spec, page_size_padded=main_page)
            if isinstance(spec, (AttentionSpec, CircularBufferSpec, MLAAttentionSpec))
            and spec.page_size_bytes < main_page
            else spec
        )
        for name, spec in raw_specs.items()
    }

    vllm_config = SimpleNamespace(
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
            max_model_len=135168,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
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


def _record_private_gdn_warnings(monkeypatch) -> list[tuple]:
    from vllm_ascend.models.qwen4_exp import cache_config as qwen4_cache_config

    calls: list[tuple] = []
    monkeypatch.setattr(qwen4_cache_config.logger, "warning_once", lambda _msg, *args, **_kwargs: calls.append(args))
    return calls


def test_standard_layout_does_not_warn_about_private_gdn_slots(monkeypatch) -> None:
    warnings = _record_private_gdn_warnings(monkeypatch)
    assert _qwen_block_bytes(_groups()) is not None
    assert warnings == []


def test_oversized_gdn_falls_back_to_private_slot_in_shared_backing(monkeypatch) -> None:
    warnings = _record_private_gdn_warnings(monkeypatch)
    groups = _groups()
    # Shrink main block_size to 128 (page_size = 32 KiB) while making GDN SSM
    # exceed one main page (64 KiB + conv). Unified planning must allocate a
    # private slot in the shared backing instead of raising legacy slab errors.
    groups[0] = make_cache_group(groups[0].layer_names, replace(first_layout(groups[0]), block_size=128))
    groups[2] = make_cache_group(groups[2].layer_names, replace(first_layout(groups[2]), block_size=128))
    groups[3] = make_cache_group(
        groups[3].layer_names,
        replace(first_layout(groups[3]), shapes=((64, 4), (256, 128)), dtypes=(torch.bfloat16, torch.bfloat16)),
    )
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        ),
        groups,
        num_blocks=3,
    )
    assert config is not None
    assert config.num_blocks == 3
    tensors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    assert {tensor.size for tensor in tensors.values()} == {3 * _qwen_block_bytes(groups)}
    main_offsets = {tensors[name].offset for name in groups[0].layer_names}
    for gdn_name in groups[3].layer_names:
        assert tensors[gdn_name].offset not in main_offsets
        assert tensors[gdn_name].block_stride == first_layout(groups[3]).page_size_bytes
    slots = sorted({(tensor.offset, tensor.block_stride) for tensor in config.kv_cache_tensors})
    for (offset, stride), (following, _) in zip(slots, slots[1:], strict=False):
        assert offset + 3 * stride <= following
    assert warnings
    assert all(args[0] == len(groups[3].layer_names) for args in warnings)
    assert all(args[1] == first_layout(groups[3]).page_size_bytes for args in warnings)
    assert all(args[2] == first_layout(groups[0]).page_size_bytes for args in warnings)


def test_pp_overflow_gdn_layers_allocate_extra_private_slots(monkeypatch) -> None:
    warnings = _record_private_gdn_warnings(monkeypatch)
    groups = _groups()
    # Four GDN layers in one group exceed the three QSA main slots; the first
    # three reuse main slots while the fourth falls back to its own slot.
    groups[3] = make_cache_group(
        [f"model.layers.{index}.linear_attn" for index in range(4)],
        first_layout(groups[3]),
    )
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        ),
        groups,
        num_blocks=3,
    )
    assert config is not None
    tensors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    main_offsets = {tensors[name].offset for name in groups[0].layer_names}
    reused = [name for name in groups[3].layer_names if tensors[name].offset in main_offsets]
    private = [name for name in groups[3].layer_names if tensors[name].offset not in main_offsets]
    assert len(reused) == 3
    assert len(private) == 1
    assert len({tensors[name].offset for name in groups[3].layer_names}) == 4
    assert tensors[private[0]].block_stride == first_layout(groups[3]).page_size_bytes
    assert warnings
    assert all(args[0] == 1 for args in warnings)


def test_hidden_state_cache_views_support_zero_layer_stride() -> None:
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    names = ["model.cache_only_layers.0", "model.cache_only_layers.1"]
    num_blocks = 3
    spec = HiddenStateCacheSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
    offset = 64
    block_stride = spec.page_size_bytes
    backing_size = offset + num_blocks * block_stride
    # Layerwise cache reuse aliases layers in one slot using layer_stride == 0.
    descriptor = KVCacheTensor(
        size=backing_size,
        layers=names,
        layer_stride=0,
        block_stride=block_stride,
        offset=offset,
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[descriptor],
        kv_cache_groups=[make_cache_group(layer_names=names, kv_cache_spec=spec)],
    )
    from vllm_ascend.worker.kv_cache_placement import expand_layerwise_aliases

    config.kv_cache_tensors = expand_layerwise_aliases(config)
    layers = {name: SimpleNamespace(get_attn_backend=lambda: CacheOnlyAttentionBackend) for name in names}
    backing = torch.zeros(backing_size, dtype=torch.int8)
    attn_groups = cache_storage.cache_groups(config, layers, {})

    caches = cache_storage.create_kv_cache_runtime_views(
        config,
        backing,
        attn_groups,
        [spec.block_size],
        {},
    )

    first, second = caches[names[0]], caches[names[1]]
    assert first.shape == second.shape == (num_blocks, 2, 16, 8)
    assert first.dtype == second.dtype == torch.bfloat16
    assert first.stride() == second.stride() == (block_stride // first.element_size(), 8, 2 * 8, 1)
    assert first.data_ptr() == second.data_ptr() == backing.data_ptr() + offset
    first[1, 1, 3].fill_(5)
    assert torch.all(second[1, 1, 3] == 5)


def test_qsa_only_pp_rank_or_mtp_plans_without_gdn() -> None:
    qsa_only_specs = {
        name: first_layout(group)
        for group in _groups()
        if not isinstance(first_layout(group), MambaSpec)
        for name in group.layer_names
    }
    qsa_only_groups = get_qwen4_exp_kv_cache_groups(
        SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")),
        ),
        make_layer_cache_configs(qsa_only_specs),
        lambda _config, layers: [KVCacheGroup.from_layers({name: layer}) for name, layer in layers.items()],
    )
    assert qsa_only_groups is not None
    assert sorted(name for group in qsa_only_groups for name in group.layer_names) == sorted(qsa_only_specs)
    pool_bytes = _qwen_block_bytes(qsa_only_groups)
    assert pool_bytes is not None

    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        ),
        qsa_only_groups,
        num_blocks=3,
    )
    assert config is not None
    assert config.num_blocks == 3
    expected_layers = {name for group in qsa_only_groups for name in group.layer_names}
    tensors = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    assert set(tensors) == expected_layers
    assert {tensor.size for tensor in tensors.values()} == {3 * pool_bytes}
    slots = sorted((tensor.offset, tensor.block_stride) for tensor in config.kv_cache_tensors)
    for (offset, stride), (following, _) in zip(slots, slots[1:], strict=False):
        assert offset + 3 * stride <= following


@pytest.mark.parametrize("override", [None, 7])
@pytest.mark.parametrize("use_subclass", [False, True])
def test_platform_builder_preserves_private_draft_pool_accounting(override, use_subclass) -> None:
    groups = _groups()
    layer = "model.layers.48.self_attn.attn"
    attention = dict(block_size=256, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    class CustomDFlashManager(DFlashSlidingWindowManager):
        pass

    spec = AttentionSpec(**attention)
    draft_manager = CustomDFlashManager if use_subclass else DFlashSlidingWindowManager
    draft = KVCacheGroup.from_layers({layer: draft_manager.layer_config(spec, sliding_window=1024)})
    target = KVCacheGroup.from_layers({layer: SlidingWindowManager.layer_config(spec, sliding_window=1024)})

    with pytest.raises(ValueError, match="one-to-one source-layer mapping"):
        _qwen_block_bytes([*groups, target])
    groups.append(draft)
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=cache_model_config(Qwen4ExpCacheMixin, hf_config=SimpleNamespace(model_type="qwen4_exp")),
        cache_config=SimpleNamespace(num_gpu_blocks_override=override, prefix_cache_retention_interval=None),
    )
    builder = AscendKVCacheConfigBuilder()
    pool_bytes = _qwen_block_bytes(groups)
    assert pool_bytes is not None
    assert cache_block_bytes(config, groups) == pool_bytes
    # On main, Core passes the settled block count to the materializer.
    expected_blocks = override if override is not None else 3
    result = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=expected_blocks)
    expected = get_qwen4_exp_kv_cache_config(config, groups, num_blocks=expected_blocks)
    assert result.num_blocks == expected_blocks
    assert result.kv_cache_tensors == expected.kv_cache_tensors
    assert any(tensor.layers == [layer] for tensor in result.kv_cache_tensors)


def _draft_attention_group(specs, *, sliding=False):
    manager = SlidingWindowManager.config(sliding_window=1024) if sliding else None
    layers = make_layer_cache_configs(specs, draft_names=specs.keys(), manager_config=manager)
    return _annotate_dspark_groups([KVCacheGroup.from_layers(layers)], layers)[0]


@pytest.mark.parametrize("sliding", [False, True])
def test_external_draft_attention_has_private_descriptor_pages(sliding):
    groups = _groups()
    draft_spec = first_layout(groups[0])
    name = "draft.model.layers.0.self_attn.attn"
    native = groups
    native.append(_draft_attention_group({name: draft_spec}, sliding=sliding))
    config = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
    )
    plan = get_qwen4_exp_kv_cache_config(config, native, num_blocks=3)
    assert plan is not None
    descriptors = {owner: tensor for tensor in plan.kv_cache_tensors for owner in tensor.layers}
    draft = descriptors[name]
    assert draft.block_stride == draft_spec.page_size_bytes
    draft_end = draft.offset + 3 * draft.block_stride
    for owner, target in descriptors.items():
        if owner == name:
            continue
        target_end = target.offset + 3 * target.block_stride
        assert draft_end <= target.offset or target_end <= draft.offset


def test_mtp_qsa_owner_keeps_its_main_role_when_marked_draft():
    groups = _groups()
    # A target-model MTP QSA has a matching raw/compressed pair and must
    # remain distinct from an external DSpark/DFlash attention owner.
    groups[0] = _draft_attention_group(groups[0].kv_cache_specs)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
    )
    assert get_qwen4_exp_kv_cache_config(config, groups, num_blocks=3) is not None


@pytest.mark.parametrize("sliding", [False, True])
def test_qwen_grouping_removes_draft_padding_without_mutating_input(sliding):
    fixtures = _groups()
    specs = {name: first_layout(group) for group in fixtures for name in group.layer_names}
    name = "draft.model.layers.0.self_attn.attn"
    specs[name] = replace(first_layout(fixtures[0]), page_size_padded=2**20)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")))

    def group_layers(_, layers):
        return [KVCacheGroup.from_layers({owner: layer}) for owner, layer in layers.items()]

    layers = make_layer_cache_configs(specs, draft_names=[name])
    if sliding:
        layers[name] = replace(SlidingWindowManager.layer_config(specs[name], sliding_window=1024), is_draft=True)
    groups = get_qwen4_exp_kv_cache_groups(config, layers, group_layers)
    assert groups is not None
    draft = next(group for group in groups if name in group.layer_names)
    assert draft.layer_names == [name]
    assert draft.kv_cache_specs[name].page_size_padded is None
    assert specs[name].page_size_padded == 2**20
    # Native specs can carry no draft marker. DSpark retains it on the projected group.
    plan = _annotate_dspark_groups(groups, layers)
    assert _qwen_block_bytes(plan) == _qwen_block_bytes([g for g in plan if name not in g.layer_names]) + (
        draft.kv_cache_specs[name].page_size_bytes
    )


def test_qsa_indexer_uses_contiguous_components_only_for_quantized_compressed() -> None:
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSACompressedKeyBackend, AscendQSAIndexerBackend

    raw_spec = CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=32, head_size_v=0, dtype=torch.bfloat16)
    bf16_compressed = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=32, dtype=torch.bfloat16, tokens_per_state=4
    )
    quant_compressed = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=132, dtype=torch.uint8, tokens_per_state=4
    )

    for backend in (AscendQSAIndexerBackend, AscendQSACompressedKeyBackend):
        assert not backend.uses_contiguous_cache_components(raw_spec)
        assert not backend.uses_contiguous_cache_components(bf16_compressed)
        assert backend.uses_contiguous_cache_components(quant_compressed)

    # Layerwise cross-group reuse of single-component raw or BF16 compressed
    # caches must stay on the unified allocation path rather than tripping
    # _has_contiguous_cache_in_cross_group_slot.
    from vllm_ascend.attention.kv_cache_layout import uses_contiguous_cache_components

    assert not uses_contiguous_cache_components(AscendQSAIndexerBackend, raw_spec)
    assert not uses_contiguous_cache_components(AscendQSACompressedKeyBackend, bf16_compressed)


def test_unified_allocation_materializes_three_state_gdn_views_without_aliasing(monkeypatch) -> None:
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend
    from vllm.v1.worker.gpu.attn_utils import prepare_kernel_block_sizes

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend

    groups = _groups()
    gdn = first_layout(groups[3])
    assert isinstance(gdn, MambaSpec)
    replay_shape = (1, 4, sum(gdn.shapes[1]) + 1)
    three_state = replace(
        gdn,
        shapes=(*gdn.shapes, replay_shape),
        dtypes=(*gdn.dtypes, torch.float32),
    )
    groups[3] = make_cache_group(groups[3].layer_names, three_state)

    runtime = SimpleNamespace(
        additional_config=None,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
            supports_kv_cache_grouping=False,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
    )
    num_blocks = 3
    config = get_qwen4_exp_kv_cache_config(runtime, groups, num_blocks=num_blocks)
    assert config is not None

    layers: dict[str, Any] = {}
    for group in groups:
        spec = first_layout(group)
        backend: Any
        if isinstance(spec, HiddenStateCacheSpec):
            backend = CacheOnlyAttentionBackend
        elif isinstance(spec, MambaSpec):
            backend = PleShortConvAttentionBackend if spec.tp_replicated else AscendGDNAttentionBackend
        elif isinstance(spec, (CircularBufferSpec, MLAAttentionSpec)):
            backend = AscendQSAIndexerBackend
        else:
            backend = AscendQSABackend
        for name in group.layer_names:
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)

    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    attn_groups: list[list[Any]] = [[] for _ in config.kv_cache_groups]
    for group in cache_storage.cache_groups(config, layers, {}):
        attn_groups[group.kv_cache_group_id].append(group)
    kernel_sizes = prepare_kernel_block_sizes(config, attn_groups)

    caches = cache_storage.allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, kernel_sizes, shared_layers={}
    )
    layer_name = groups[3].layer_names[0]
    views = caches[layer_name]
    assert len(views) == 3
    assert [view.shape for view in views] == [(num_blocks, *shape) for shape in three_state.shapes]
    assert [view.dtype for view in views] == list(three_state.dtypes)

    descriptor = next(tensor for tensor in config.kv_cache_tensors if layer_name in tensor.layers)
    base_ptr = views[0].data_ptr()
    prev_end = base_ptr
    for view in views:
        assert view.stride(0) * view.element_size() == descriptor.block_stride
        assert view.data_ptr() % view.element_size() == 0
        assert view.data_ptr() >= prev_end
        prev_end = view.data_ptr() + view[0].nbytes
    assert prev_end - base_ptr <= descriptor.block_stride

    for block_id in range(num_blocks):
        for view_id, view in enumerate(views):
            view[block_id].fill_(float(block_id * 10 + view_id + 1))
    for block_id in range(num_blocks):
        for view_id, view in enumerate(views):
            torch.testing.assert_close(
                view[block_id], torch.full_like(view[block_id], float(block_id * 10 + view_id + 1))
            )


@pytest.mark.parametrize("fmt", ["bf16", "mx8", "mx4", "int8"])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
@pytest.mark.parametrize("block", [512, 1024])
def test_qsa_manager_page_matches_native_kernel_view(fmt, layout, block):
    from types import SimpleNamespace

    from vllm.v1.kv_cache_interface import KVCacheTensor, create_kv_cache_views
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.attention.kv_cache_layout import manager_cache_pages
    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAInt8C8Spec, QSAMXFP4Spec, QSAMXFP8Spec, QSAPageSpec

    typ, dtype = {
        "bf16": (AttentionSpec, torch.bfloat16),
        "mx8": (QSAMXFP8Spec, torch.float8_e4m3fn),
        "mx4": (QSAMXFP4Spec, torch.uint8),
        "int8": (QSAInt8C8Spec, torch.int8),
    }[fmt]
    orig = qsa.AscendQSABackend.customize_spec(
        typ(block_size=block, num_kv_heads=2, head_size=128, head_size_v=128, dtype=dtype)
    )
    resolve = qsa.AscendQSABackend.resolve_allocation_spec
    assert resolve is not None
    spec = resolve(orig, block)
    assert resolve(spec, block) == spec
    split_spec = resolve(spec, 128)
    assert split_spec.num_heads == orig.num_heads
    assert split_spec.page_size_bytes == orig.page_size_bytes
    n = 3
    assert spec.page_size_bytes == orig.page_size_bytes and spec.uses_slot_mapping and spec.tokens_per_state == 1
    size = spec.page_size_bytes * n
    raw = torch.zeros(size, dtype=torch.int8)
    tensor = KVCacheTensor(size=size, offset=0, layer_stride=size, block_stride=spec.page_size_bytes, layers=["a"])
    (page,) = create_kv_cache_views(raw, spec, n, layout, tensor, block)
    g = AttentionGroup(qsa.AscendQSABackend, ["a"], spec, 0)
    g.kernel_block_size = 128
    assert g.map_kv_cache_to_kernel_blocks(page) is page
    assert page.nbytes == size
    pages, _ = manager_cache_pages(spec, page, SimpleNamespace(num_blocks=n))
    expected = QSAPageSpec(orig).split(raw.view(n, -1), 128, layout)
    actual = QSAPageSpec(spec).split(pages, 128, layout)
    for x, y in zip(expected, actual, strict=True):
        assert (x.shape, x.dtype, x.stride(), x.data_ptr()) == (y.shape, y.dtype, y.stride(), y.data_ptr())
    assert spec.copy_with_new_block_size(128).page_size_bytes * (block // 128) == spec.page_size_bytes


def test_qwen4_dspark_draft_groups_use_private_slots_and_preserve_qsa_owners() -> None:
    """DSpark draft_prefix_only groups keep private slots, MTP QSA stays in target, draft ring rejects."""
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager

    target_configs = make_layer_cache_configs(_ungrouped_qwen_specs())
    # Mark a target QSA main owner as draft (MTP QSA) to verify it stays paired with its QSA group.
    target_configs["model.layers.3.self_attn.attn"] = replace(
        target_configs["model.layers.3.self_attn.attn"], is_draft=True
    )
    draft_specs: dict[str, AttentionSpec] = {
        "draft_model.layers.0.self_attn.attn": AttentionSpec(
            block_size=128, num_kv_heads=1, head_size=64, head_size_v=64, dtype=torch.bfloat16
        ),
        "draft_model.layers.1.self_attn.attn": AttentionSpec(
            block_size=256, num_kv_heads=2, head_size=128, head_size_v=128, dtype=torch.bfloat16
        ),
    }
    draft_configs = {
        "draft_model.layers.0.self_attn.attn": replace(
            SlidingWindowManager.layer_config(draft_specs["draft_model.layers.0.self_attn.attn"], sliding_window=2048),
            is_draft=True,
        ),
        "draft_model.layers.1.self_attn.attn": replace(
            FullAttentionManager.layer_config(draft_specs["draft_model.layers.1.self_attn.attn"]),
            is_draft=True,
        ),
    }
    runtime = SimpleNamespace(
        additional_config=None,
        model_config=cache_model_config(
            Qwen4ExpCacheMixin,
            max_model_len=135168,
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            num_gpu_blocks_override=3,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        max_in_flight_tokens=4096,
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=SimpleNamespace(method="dspark"),
        kv_transfer_config=None,
    )
    builder = AscendKVCacheConfigBuilder()
    target_groups = builder.get_kv_cache_groups(runtime, target_configs)
    groups = builder.get_kv_cache_groups(runtime, {**target_configs, **draft_configs})
    draft_gids = tuple(i for i, g in enumerate(groups) if any(n in draft_specs for n in g.layer_names))
    assert len(draft_gids) == 2
    assert all(getattr(groups[gid], "draft_prefix_only", False) for gid in draft_gids)
    assert all("model.ple" not in groups[gid].layer_names for gid in draft_gids)
    expected_extra = sum(spec.page_size_bytes for spec in draft_specs.values())
    assert cache_block_bytes(builder, runtime, groups) == (
        cache_block_bytes(builder, runtime, target_groups) + expected_extra
    )

    plan = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert plan.dspark_draft_only_group_ids == draft_gids
    descriptors = {owner: tensor for tensor in plan.kv_cache_tensors for owner in tensor.layers}
    main_offsets = {descriptors[n].offset for n in target_configs if n.endswith(".attn")}
    for name, spec in draft_specs.items():
        desc = descriptors[name]
        assert desc.block_stride == spec.page_size_bytes and desc.offset not in main_offsets

    ring_spec = CircularBufferSpec(block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    ring_group = KVCacheGroup.from_layers(
        {"draft.ring": replace(CircularBufferManager.layer_config(ring_spec), is_draft=True)}
    )
    ring_group.draft_prefix_only = True
    with pytest.raises(ValueError, match="unsupported=.*draft.ring"):
        _qwen_block_bytes([*_groups(), ring_group])
