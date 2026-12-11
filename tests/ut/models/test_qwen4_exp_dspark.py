# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.config import AttentionConfig, KVTransferConfig
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, MLAAttentionSpec
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    apply_layerwise_kv_cache_plan,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    DRAFT,
    DRAFT_PRIVATE,
    QSA_MAIN,
    build_qwen4_kv_cache_layout,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_kv_cache_groups,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.models.qwen4_exp.cache_reuse import QWEN4_EXP_CACHE_REUSE_POLICY
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAMetadataBuilder
from vllm_ascend.utils import get_kv_cache_tensor_layers, vllm_version_is
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.pp_transport import resolve_spec_pp_support


def _qwen4_dspark_specs(
    draft_spec: KVCacheSpec | None,
    *,
    num_qsa_layers: int = 5,
    num_draft_layers: int = 5,
    include_ple: bool = True,
    gdn_layer_ids: tuple[int, ...] = (0,),
) -> dict[str, KVCacheSpec]:
    main = FullAttentionSpec(block_size=640, num_kv_heads=1, head_size=256, head_size_v=256, dtype=torch.bfloat16)
    raw = CircularBufferSpec(block_size=16, num_kv_heads=1, head_size=128, head_size_v=0, dtype=torch.bfloat16)
    compressed = MLAAttentionSpec(
        block_size=640, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4
    )
    gdn = LegacyMambaSpec(
        block_size=640,
        shapes=((2048, 3), (8, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
        num_speculative_blocks=0,
    )
    ple = LegacyMambaSpec(
        block_size=640,
        shapes=((8192, 6),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
        tp_replicated=True,
    )
    specs: dict[str, KVCacheSpec] = {}
    for layer_idx in range(num_qsa_layers):
        qsa_layer = 3 + 4 * layer_idx
        specs[f"language_model.model.layers.{qsa_layer}.self_attn.attn"] = main
        specs[f"language_model.model.layers.{qsa_layer}.self_attn.indexer.raw_key_cache"] = raw
        specs[f"language_model.model.layers.{qsa_layer}.self_attn.indexer.compressed_key_cache"] = compressed
    for gdn_layer in gdn_layer_ids:
        specs[f"language_model.model.layers.{gdn_layer}.linear_attn"] = gdn
    if include_ple:
        specs["language_model.model.layers.2.ple"] = ple
    if draft_spec is not None:
        for idx in range(num_draft_layers):
            specs[f"model.layers.{40 + idx}.self_attn.attn"] = draft_spec
    return specs


def _stub_vllm_config(*, kv_transfer_config: Any = None, total_layers: int = 40):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
            get_num_layers=lambda _pc=None: total_layers,
            get_total_num_hidden_layers=lambda: total_layers,
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            num_gpu_blocks_override=None,
            enable_prefix_caching=False,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
        additional_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def _to_builder_groups(groups: list[KVCacheGroupSpec]) -> list[Any]:
    if vllm_version_is("0.34.0"):
        return groups
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

    from vllm_ascend.core.kv_cache_compat import legacy_manager_config

    return [
        KVCacheGroup.from_layers(
            {
                name: KVCacheLayerConfig(spec=spec, manager_config=legacy_manager_config(spec))
                for name, spec in g.kv_cache_specs.items()
            }
        )
        for g in groups
    ]


class _FakeDraftAttentionBackend:
    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ):
        del cache_dtype_str
        return (2, num_blocks, block_size, num_kv_heads, head_size)


def _group_by_spec(_cfg: Any, layer_specs: dict[str, KVCacheSpec]) -> list[KVCacheGroupSpec]:
    by_spec: dict[KVCacheSpec, list[str]] = {}
    for name, spec in layer_specs.items():
        by_spec.setdefault(spec, []).append(name)
    return [KVCacheGroupSpec(names, spec) for spec, names in by_spec.items()]


@pytest.mark.parametrize(
    ("draft_spec", "num_qsa_layers", "expect_shared_r0"),
    [
        (
            SlidingWindowSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                head_size_v=128,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            5,
            True,
        ),
        (
            SlidingWindowSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            5,
            True,
        ),
        (
            FullAttentionSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
            ),
            5,
            True,
        ),
        (
            FullAttentionSpec(
                block_size=640,
                num_kv_heads=2,
                head_size=128,
                head_size_v=128,
                dtype=torch.bfloat16,
            ),
            5,
            True,
        ),
        # Late PP rank with fewer QSA slots than draft layers falls back without bloating slabs.
        (
            SlidingWindowSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            1,
            False,
        ),
    ],
)
def test_qwen4_dspark_grouping_layout_and_builder_isolation(
    draft_spec: KVCacheSpec,
    num_qsa_layers: int,
    expect_shared_r0: bool,
) -> None:
    specs = _qwen4_dspark_specs(draft_spec, num_qsa_layers=num_qsa_layers)
    specs_before = dict(specs)
    vllm_config = _stub_vllm_config()

    groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, _group_by_spec)
    assert groups is not None
    assert specs == specs_before
    draft_names = [f"model.layers.{40 + idx}.self_attn.attn" for idx in range(5)]
    draft_group = next(g for g in groups if g.layer_names == draft_names)
    assert draft_group.kv_cache_spec == draft_spec
    assert draft_group.kv_cache_spec.page_size_padded is None

    layout = build_qwen4_kv_cache_layout(groups, num_blocks=1)
    assert layout is not None
    assert layout.owner("language_model.model.layers.3.self_attn.attn").role == QSA_MAIN
    expected_role = DRAFT if expect_shared_r0 else DRAFT_PRIVATE
    for slot_idx, name in enumerate(draft_names):
        owner = layout.owner(name)
        assert owner.role == expected_role
        if expect_shared_r0:
            assert owner.slot == slot_idx
            assert name in layout.slot_shared_by(slot_idx)
        else:
            assert name not in layout.slot_shared_by(0)

    ple_bytes = layout.owner("language_model.model.layers.2.ple").spec.real_page_size_bytes
    expected_draft_private = 0 if expect_shared_r0 else 5 * draft_spec.page_size_bytes
    expected_pool = layout.slot_count * layout.slot_backing_size + ple_bytes + expected_draft_private
    assert get_qwen4_exp_pool_bytes_per_block(groups) == expected_pool

    builder = AscendKVCacheConfigBuilder()
    builder_groups = _to_builder_groups(groups)
    assert builder._get_native_pool_bytes_per_block(vllm_config, builder_groups) == expected_pool
    kv_cfg = builder.get_kv_cache_config_from_groups(vllm_config, builder_groups, num_blocks=4)

    if expect_shared_r0:
        layout_4 = build_qwen4_kv_cache_layout(groups, num_blocks=4)
        assert layout_4 is not None
        draft_tensors = [t for t in kv_cfg.kv_cache_tensors if get_kv_cache_tensor_layers(t) == draft_names]
        assert len(draft_tensors) == 1
        assert draft_tensors[0].size == layout_4.slot_count * layout_4.slot_backing_size
        assert draft_tensors[0].block_stride == layout_4.region("r0").block_stride
        assert draft_tensors[0].offset == 0
    else:
        draft_tensors = [t for t in kv_cfg.kv_cache_tensors if get_kv_cache_tensor_layers(t) == [draft_names[0]]]
        assert len(draft_tensors) == 1
        assert draft_tensors[0].size == 4 * draft_spec.page_size_bytes
        assert draft_tensors[0].block_stride == draft_spec.page_size_bytes


@pytest.mark.parametrize(
    ("draft_spec", "num_qsa_layers", "expect_shared_r0", "expected_shape"),
    [
        (
            SlidingWindowSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                head_size_v=128,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            5,
            True,
            (2, 128, 1, 128),
        ),
        (
            SlidingWindowSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            5,
            True,
            (10, 128, 1, 256),
        ),
        (
            SlidingWindowSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            1,
            False,
            (10, 128, 1, 256),
        ),
    ],
)
def test_qwen4_dspark_draft_allocation_and_kernel_block_reshape(
    monkeypatch: pytest.MonkeyPatch,
    draft_spec: KVCacheSpec,
    num_qsa_layers: int,
    expect_shared_r0: bool,
    expected_shape: tuple[int, ...],
) -> None:
    specs = _qwen4_dspark_specs(draft_spec, num_qsa_layers=num_qsa_layers)
    vllm_config = _stub_vllm_config()
    groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, _group_by_spec)
    assert groups is not None
    kv_cfg = get_qwen4_exp_kv_cache_config(vllm_config, groups, available_memory=0, num_blocks=2)
    assert isinstance(kv_cfg, KVCacheConfig)
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "is_c8_mxfp_kv_quant", lambda _cfg: False)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _cfg: False)
    monkeypatch.setattr(attn_utils_v2, "enable_fa_quant", lambda _cfg: False)
    raw = attn_utils_v2._allocate_kv_cache(kv_cfg, {}, torch.device("cpu"))
    draft_layer = "model.layers.40.self_attn.attn"
    qsa_raw = raw["language_model.model.layers.3.self_attn.attn"]
    assert isinstance(qsa_raw, torch.Tensor)
    if expect_shared_r0:
        assert raw[draft_layer] is qsa_raw
    else:
        draft_raw = raw[draft_layer]
        assert isinstance(draft_raw, torch.Tensor)
        assert draft_raw.numel() == 2 * draft_spec.page_size_bytes
        assert draft_raw.data_ptr() != qsa_raw.data_ptr()

    draft_group_id = next(i for i, g in enumerate(kv_cfg.kv_cache_groups) if draft_layer in g.layer_names)
    attn_group = AttentionGroup(
        backend=_FakeDraftAttentionBackend,  # type: ignore[arg-type]
        layer_names=[draft_layer],
        kv_cache_spec=draft_spec,
        kv_cache_group_id=draft_group_id,
    )
    reshaped = attn_utils_v2._reshape_kv_cache_v2(
        [attn_group],
        raw,
        "auto",
        [128] * len(kv_cfg.kv_cache_groups),
        {},
        kv_cache_config=kv_cfg,
    )
    k_cache, v_cache = reshaped[draft_layer]
    assert tuple(k_cache.shape) == expected_shape
    assert tuple(v_cache.shape) == expected_shape
    assert k_cache[0].is_contiguous() and v_cache[0].is_contiguous()
    if expect_shared_r0:
        assert isinstance(qsa_raw, torch.Tensor)
        assert k_cache.untyped_storage().data_ptr() == qsa_raw.untyped_storage().data_ptr()
        assert v_cache.untyped_storage().data_ptr() == qsa_raw.untyped_storage().data_ptr()
        layout = build_qwen4_kv_cache_layout(kv_cfg.kv_cache_groups, num_blocks=2)
        assert layout is not None
        r0 = layout.region("r0")
        raw_before = qsa_raw.clone()
        k_cache.fill_(3.0)
        v_cache.fill_(-5.0)
        torch.testing.assert_close(qsa_raw[r0.end :], raw_before[r0.end :])
    else:
        draft_raw = raw[draft_layer]
        assert isinstance(draft_raw, torch.Tensor)
        assert k_cache.untyped_storage().data_ptr() == draft_raw.untyped_storage().data_ptr()
        assert v_cache.untyped_storage().data_ptr() == draft_raw.untyped_storage().data_ptr()
        k_cache.fill_(3.0)
        v_cache.fill_(-5.0)
        assert torch.all(k_cache == 3.0)
        assert torch.all(v_cache == -5.0)


def test_qwen4_dspark_reuse_pp_and_adaptive_sync() -> None:
    assert QWEN4_EXP_CACHE_REUSE_POLICY.spec_reuse_rules[SlidingWindowSpec] is False

    query_start_loc_np = np.array([0, 8, 16, 16], dtype=np.int32)
    reallocated = torch.tensor([0, 3, 5, 5], dtype=torch.int32)
    NPUModelRunner._sync_adaptive_fia_query_start_loc(query_start_loc_np, reallocated, 2, 14, 3)
    assert query_start_loc_np.tolist() == [0, 3, 5, 5]

    # Full/zero budgets must keep compact_batch boundaries while still clamping padding tails.
    non_partial_np = np.array([0, 4, 8, 99], dtype=np.int32)
    NPUModelRunner._sync_adaptive_fia_query_start_loc(non_partial_np, reallocated, 2, 14, 14)
    assert non_partial_np.tolist() == [0, 4, 8, 8]


@pytest.mark.parametrize("method", ["dspark", "dflash"])
@pytest.mark.parametrize("architecture", ["Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"])
@pytest.mark.parametrize("pp_size", [1, 2])
def test_qwen4_spec_pp_support_registration(method: str, architecture: str, pp_size: int) -> None:
    pp_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(architecture=architecture),
    )
    support = resolve_spec_pp_support(pp_cfg)
    if pp_size == 1:
        assert support is None
    else:
        assert support is not None
        assert support.needs_aux_hidden_states is True
    unrelated = SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=SimpleNamespace(architecture="UnsupportedForPP"),
    )
    assert resolve_spec_pp_support(unrelated) is None


@pytest.mark.parametrize(
    ("stage_kind", "num_qsa_layers", "num_draft_layers", "expect_role"),
    [
        ("non_last_stage", 2, 0, None),
        ("last_stage_shared_draft", 5, 5, DRAFT),
        ("last_stage_overflow_draft", 2, 5, DRAFT_PRIVATE),
    ],
)
def test_qwen4_pp_stage_kv_cache_layout_allocation_and_reshape(
    monkeypatch: pytest.MonkeyPatch,
    stage_kind: str,
    num_qsa_layers: int,
    num_draft_layers: int,
    expect_role: str | None,
) -> None:
    del stage_kind
    draft_spec = (
        SlidingWindowSpec(
            block_size=640,
            num_kv_heads=1,
            head_size=256,
            head_size_v=256,
            dtype=torch.bfloat16,
            sliding_window=2048,
        )
        if num_draft_layers > 0
        else None
    )
    # Non-first PP stages do not own PLE; non-last stages also omit draft layers.
    specs = _qwen4_dspark_specs(
        draft_spec,
        num_qsa_layers=num_qsa_layers,
        num_draft_layers=num_draft_layers,
        include_ple=False,
        gdn_layer_ids=(0, 1),
    )
    vllm_config = _stub_vllm_config()
    groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, _group_by_spec)
    assert groups is not None
    builder = AscendKVCacheConfigBuilder()
    kv_cfg = builder.get_kv_cache_config_from_groups(vllm_config, _to_builder_groups(groups), num_blocks=2)

    layout = build_qwen4_kv_cache_layout(kv_cfg.kv_cache_groups, num_blocks=2)
    assert layout is not None
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "is_c8_mxfp_kv_quant", lambda _cfg: False)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _cfg: False)
    monkeypatch.setattr(attn_utils_v2, "enable_fa_quant", lambda _cfg: False)
    raw = attn_utils_v2._allocate_kv_cache(kv_cfg, {}, torch.device("cpu"))

    qsa_layer = "language_model.model.layers.3.self_attn.attn"
    qsa_group_id = next(i for i, g in enumerate(kv_cfg.kv_cache_groups) if qsa_layer in g.layer_names)
    if expect_role is None:
        qsa_group = AttentionGroup(
            backend=_FakeDraftAttentionBackend,  # type: ignore[arg-type]
            layer_names=[qsa_layer],
            kv_cache_spec=specs[qsa_layer],
            kv_cache_group_id=qsa_group_id,
        )
        reshaped = attn_utils_v2._reshape_kv_cache_v2(
            [qsa_group],
            raw,
            "auto",
            [128] * len(kv_cfg.kv_cache_groups),
            {},
            kv_cache_config=kv_cfg,
        )
        k_qsa, v_qsa = reshaped[qsa_layer]
        assert tuple(k_qsa.shape) == (10, 128, 1, 256)
        assert tuple(v_qsa.shape) == (10, 128, 1, 256)
        return

    assert draft_spec is not None
    draft_names = [f"model.layers.{40 + idx}.self_attn.attn" for idx in range(num_draft_layers)]
    for name in draft_names:
        assert layout.owner(name).role == expect_role
        assert isinstance(raw[name], torch.Tensor)
    draft_group_id = next(i for i, g in enumerate(kv_cfg.kv_cache_groups) if draft_names[0] in g.layer_names)
    draft_group = AttentionGroup(
        backend=_FakeDraftAttentionBackend,  # type: ignore[arg-type]
        layer_names=draft_names,
        kv_cache_spec=draft_spec,
        kv_cache_group_id=draft_group_id,
    )
    reshaped = attn_utils_v2._reshape_kv_cache_v2(
        [draft_group],
        raw,
        "auto",
        [128] * len(kv_cfg.kv_cache_groups),
        {},
        kv_cache_config=kv_cfg,
    )
    for idx, name in enumerate(draft_names):
        k_cache, v_cache = reshaped[name]
        assert tuple(k_cache.shape) == (10, 128, 1, 256)
        assert tuple(v_cache.shape) == (10, 128, 1, 256)
        assert k_cache[0].is_contiguous() and v_cache[0].is_contiguous()
        k_cache.fill_(float(idx + 1))
        v_cache.fill_(float(-(idx + 1)))
    for idx, name in enumerate(draft_names):
        k_cache, v_cache = reshaped[name]
        assert torch.all(k_cache == float(idx + 1))
        assert torch.all(v_cache == float(-(idx + 1)))


@pytest.mark.parametrize(
    ("draft_spec", "num_qsa_layers", "expect_role", "expected_shape"),
    [
        (
            SlidingWindowSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                head_size_v=128,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            10,
            DRAFT,
            (2, 128, 1, 128),
        ),
        (
            FullAttentionSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
            ),
            10,
            DRAFT,
            (10, 128, 1, 256),
        ),
        (
            SlidingWindowSpec(
                block_size=640,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            4,
            DRAFT_PRIVATE,
            (10, 128, 1, 256),
        ),
    ],
)
def test_qwen4_prefill_offload_layerwise_reuse_keeps_draft_resident(
    monkeypatch: pytest.MonkeyPatch,
    draft_spec: KVCacheSpec,
    num_qsa_layers: int,
    expect_role: str,
    expected_shape: tuple[int, ...],
) -> None:
    specs = _qwen4_dspark_specs(
        draft_spec,
        num_qsa_layers=num_qsa_layers,
        num_draft_layers=5,
        include_ple=True,
        gdn_layer_ids=(0, 1, 4, 5, 8, 9, 12, 13),
    )
    transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "backend": "mooncake",
            "use_layerwise": True,
            "layerwise_num_shared_buffers": 2,
            "layerwise_independent_layers": [0],
        },
    )
    vllm_config = _stub_vllm_config(kv_transfer_config=transfer_config, total_layers=40)
    groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, _group_by_spec)
    assert groups is not None
    builder = AscendKVCacheConfigBuilder()
    builder_groups = _to_builder_groups(groups)
    native_bytes = builder._get_native_pool_bytes_per_block(vllm_config, builder_groups)
    reuse_bytes = builder._get_pool_bytes_per_block(vllm_config, builder_groups)
    assert native_bytes is not None and reuse_bytes is not None
    assert reuse_bytes < native_bytes

    kv_cfg = builder.get_kv_cache_config_from_groups(vllm_config, builder_groups, num_blocks=2)
    reuse_layout = plan_layerwise_cache_reuse(kv_cfg, vllm_config)
    assert reuse_layout is not None and reuse_layout.has_layer_reuse

    draft_names = [f"model.layers.{40 + idx}.self_attn.attn" for idx in range(5)]
    assert reuse_layout.draft_entry_names == frozenset(draft_names)
    assert reuse_layout.reused_cache_names.isdisjoint(draft_names)
    assert "language_model.model.layers.4.linear_attn" in reuse_layout.reused_cache_names

    worker_cfg = apply_layerwise_kv_cache_plan(kv_cfg, transfer_config, reuse_layout)
    layout = build_qwen4_kv_cache_layout(worker_cfg.kv_cache_groups, num_blocks=2)
    assert layout is not None
    for name in draft_names:
        assert layout.owner(name).role == expect_role

    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "is_c8_mxfp_kv_quant", lambda _cfg: False)
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _cfg: False)
    monkeypatch.setattr(attn_utils_v2, "enable_fa_quant", lambda _cfg: False)
    raw = attn_utils_v2._allocate_kv_cache(worker_cfg, {}, torch.device("cpu"))

    draft_group_id = next(i for i, g in enumerate(worker_cfg.kv_cache_groups) if draft_names[0] in g.layer_names)
    draft_group = AttentionGroup(
        backend=_FakeDraftAttentionBackend,  # type: ignore[arg-type]
        layer_names=draft_names,
        kv_cache_spec=draft_spec,
        kv_cache_group_id=draft_group_id,
    )
    reshaped = attn_utils_v2._reshape_kv_cache_v2(
        [draft_group],
        raw,
        "auto",
        [128] * len(worker_cfg.kv_cache_groups),
        {},
        kv_cache_config=worker_cfg,
    )
    for idx, name in enumerate(draft_names):
        k_cache, v_cache = reshaped[name]
        assert tuple(k_cache.shape) == expected_shape
        assert tuple(v_cache.shape) == expected_shape
        assert k_cache[0].is_contiguous() and v_cache[0].is_contiguous()
        k_cache.fill_(float(idx + 2))
        v_cache.fill_(float(-(idx + 2)))
    for idx, name in enumerate(draft_names):
        k_cache, v_cache = reshaped[name]
        assert torch.all(k_cache == float(idx + 2))
        assert torch.all(v_cache == float(-(idx + 2)))


@pytest.mark.parametrize(
    ("backend_type", "builder_flag", "is_draft_only", "expected_sync"),
    [
        ("qsa", None, False, True),
        ("custom", True, False, True),
        ("custom", False, False, False),
        # A draft-only group opting in must not enable target query boundary sync.
        ("custom", True, True, False),
    ],
)
def test_runner_aggregates_adaptive_host_query_boundary_capability(
    backend_type: str,
    builder_flag: bool | None,
    is_draft_only: bool,
    expected_sync: bool,
) -> None:
    assert AscendQSAMetadataBuilder.consumes_host_query_boundaries_after_draft_reallocation is True

    class _CustomBuilder:
        def __init__(self, flag: bool):
            self.consumes_host_query_boundaries_after_draft_reallocation = flag

    class _CustomBackend(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "CUSTOM_TEST_BACKEND"

        @staticmethod
        def get_impl_cls():
            return object

        @staticmethod
        def get_metadata_cls():
            return object

        @staticmethod
        def get_builder_cls():
            return _CustomBuilder

    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    layer_name = "model.layers.40.self_attn.attn" if is_draft_only else "language_model.model.layers.3.self_attn.attn"
    backend: type[AttentionBackend]
    builder: Any
    if backend_type == "qsa":
        backend = AscendQSABackend
        builder = object.__new__(AscendQSAMetadataBuilder)
    else:
        backend = _CustomBackend
        builder = _CustomBuilder(bool(builder_flag))
    attn_group = AttentionGroup(
        backend=backend,
        layer_names=[layer_name],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        metadata_builders=[builder],  # type: ignore[list-item]
    )

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.use_fia = False
    runner._target_uses_flashmla = False
    runner.pcp_manager = None
    runner.is_last_pp_rank = True
    runner.max_num_reqs = 4
    runner.kv_connector = None
    runner.shared_kv_cache_layers = {}
    runner.speculator = SimpleNamespace(draft_attn_layer_names={"model.layers.40.self_attn.attn"})
    runner.ascend_config = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(enabled=False, use_fused_copy_sfa=False)
    )
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.model_config = SimpleNamespace(architecture="Qwen4ExpForCausalLM", hf_config=SimpleNamespace())
    runner.model_state = SimpleNamespace(pcp_manager=None, kvpp_runtime=None, copy_state_after_kv_load=None)
    runner.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        compilation_config=runner.compilation_config,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        kv_transfer_config=None,
        model_config=runner.model_config,
        speculative_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )

    kv_cache_config = KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])

    def _super_init(self, cfg, kv_cache_allocation_context=None):
        del kv_cache_allocation_context
        self.kv_cache_config = cfg
        self.attn_groups = [[attn_group]]
        self.kernel_block_sizes = [128]
        self.block_tables = SimpleNamespace(
            block_tables=[SimpleNamespace(gpu=torch.zeros(1, 1, dtype=torch.int32))],
        )

    with (
        patch.object(GPUModelRunner, "initialize_kv_cache", _super_init),
        patch("vllm_ascend.worker.v2.model_runner.uses_a5_packed_cache", return_value=False),
        patch("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy"),
        patch("vllm_ascend.worker.v2.model_runner.initialize_kernel_block_table_buffers"),
        patch("vllm_ascend.worker.v2.model_runner.ModelAclGraphManager"),
        patch("vllm_ascend.worker.v2.model_runner.KVPPRuntime.create_from_kv_cache", return_value=None),
        patch.object(NPUModelRunner, "initialize_spec_cpu_length_sync"),
        patch.object(NPUModelRunner, "_fill_c8_mxfp_v_scale_caches"),
    ):
        runner.initialize_kv_cache(kv_cache_config)

    assert runner.use_fia is False
    assert runner._sync_adaptive_query_start_loc is expected_sync


def test_qwen4_descriptor_native_skips_mamba_padding_for_draft_layers(monkeypatch) -> None:
    """Draft sliding-window layers keep unpadded dense pages under Qwen4 QSA."""
    main_spec = FullAttentionSpec(block_size=1152, num_kv_heads=1, head_size=256, head_size_v=256, dtype=torch.bfloat16)
    draft_spec = SlidingWindowSpec(
        block_size=128, num_kv_heads=1, head_size=256, head_size_v=256, dtype=torch.bfloat16, sliding_window=2048
    )
    gdn_spec = LegacyMambaSpec(
        block_size=1152,
        shapes=((2048, 3), (8, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
        num_speculative_blocks=0,
        page_size_padded=main_spec.page_size_bytes,
    )

    class _FakeQSABackend:
        uses_descriptor_cache_view = True

    class _FakeDraftBackend:
        uses_descriptor_cache_view = False

    def _make_layer(spec, backend, *, is_draft: bool):
        layer = SimpleNamespace(
            is_draft_layer=is_draft,
            align_kv_cache_with_mamba=True,
            defer_hybrid_cache_alignment=False,
            get_attn_backend=lambda: backend,
            get_kv_cache_spec=lambda _cfg: spec,
        )
        if not vllm_version_is("0.34.0"):
            from vllm.v1.core.single_type_kv_cache_manager import (
                FullAttentionManager,
                MambaManager,
                SlidingWindowManager,
            )

            if isinstance(spec, SlidingWindowSpec):
                cfg = SlidingWindowManager.layer_config(spec, sliding_window=spec.sliding_window)
            elif isinstance(spec, FullAttentionSpec):
                cfg = FullAttentionManager.layer_config(spec)
            else:
                cfg = MambaManager.layer_config(spec, enable_prefix_caching=False)
            layer.get_kv_cache_config = lambda _cfg, c=cfg: c
        return layer

    layers = {
        "language_model.model.layers.3.self_attn.attn": _make_layer(main_spec, _FakeQSABackend, is_draft=False),
        "language_model.model.layers.0.linear_attn": _make_layer(gdn_spec, _FakeDraftBackend, is_draft=False),
        "model.layers.0.self_attn.attn": _make_layer(draft_spec, _FakeDraftBackend, is_draft=True),
    }
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda _cfg, _cls: layers)
    monkeypatch.setattr(attn_utils_v2, "is_c8_mxfp_kv_quant", lambda _cfg: False)
    if vllm_version_is("0.34.0"):
        monkeypatch.setattr(attn_utils_v2, "customize_attention_spec", lambda _backend, spec: spec)
    else:
        monkeypatch.setattr(attn_utils_v2, "customize_layer_config", lambda _backend, cfg, _name: cfg)

    vllm_config = _stub_vllm_config()
    specs = attn_utils_v2.get_kv_cache_spec(vllm_config)
    result_draft = specs["model.layers.0.self_attn.attn"]
    assert result_draft.page_size_padded is None
    assert result_draft.page_size_bytes == draft_spec.real_page_size_bytes == 128 * 1 * 512 * 2
    if not vllm_version_is("0.34.0"):
        layer_configs = attn_utils_v2.get_kv_cache_layer_configs(vllm_config)
        assert layer_configs["model.layers.0.self_attn.attn"].spec.page_size_padded is None
