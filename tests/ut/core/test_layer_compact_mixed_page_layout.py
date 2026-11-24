# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for mixed page sizes in layer-compact KV cache layouts."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import vllm.v1.core.kv_cache_planning as kv_cache_planning
import vllm.v1.core.single_type_kv_cache_manager as single_type_manager
import vllm.v1.kv_cache_interface as kv_cache_interface
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_ascend.core.kv_cache_config_builder as builder_mod
import vllm_ascend.patch.platform.patch_kv_cache_layout as patch_kv_cache_layout
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, register_ascend_kv_cache_specs
from vllm_ascend.utils import vllm_version_is


@pytest.fixture(autouse=True)
def _registered_kv_cache_specs() -> None:
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()


@dataclass(frozen=True)
class _FakeSpec:
    page_size_bytes: int
    alignment: int = 1
    dcp_sharded: bool = False
    block_size: int = 16

    def get_block_stride_alignment(self) -> int:
        return self.alignment

    def is_uniform_with_collection(self, specs: dict[str, Any]) -> bool:
        return all(isinstance(spec, _FakeSpec) for spec in specs.values())


def _make_group(
    specs_by_layer: dict[str, Any],
    *,
    legacy: bool,
    layer_names: list[str] | None = None,
    manager_config: Any = None,
) -> Any:
    projected = list(specs_by_layer) if layer_names is None else layer_names
    if legacy:
        unique = set(specs_by_layer.values())
        spec = next(iter(unique)) if len(unique) == 1 else UniformTypeKVCacheSpecs.from_specs(specs_by_layer)
        return KVCacheGroupSpec(layer_names=projected, kv_cache_spec=spec)
    projected_specs = {name: specs_by_layer[name] for name in projected}
    if not vllm_version_is("0.34.0") and manager_config is not None:
        first = next(iter(specs_by_layer.values()))
        return kv_cache_interface.KVCacheGroup(
            kv_cache_specs=projected_specs,
            manager_config=manager_config,
            block_size=first.block_size,
            dcp_sharded=first.dcp_sharded,
        )
    return SimpleNamespace(
        layer_names=projected,
        kv_cache_specs=projected_specs,
        manager_config=manager_config,
    )


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "native"])
def test_mixed_page_layout_grouping_stride_and_validation(legacy: bool) -> None:
    mla, idx, swa = _FakeSpec(4096), _FakeSpec(1024), _FakeSpec(4096)
    g_inter = _make_group(
        {"l0.mla": mla, "l0.idx": idx, "l1.mla": mla, "l1.idx": idx},
        legacy=legacy,
    )
    assert patch_kv_cache_layout.group_layers_by_spec(g_inter) == {
        mla: ["l0.mla", "l1.mla"],
        idx: ["l0.idx", "l1.idx"],
    }
    s2 = _make_group({"s0": swa, "s1": swa}, legacy=legacy)
    s3 = _make_group({"s0": swa, "s1": swa, "s2": swa}, legacy=legacy)
    assert patch_kv_cache_layout.overlaid_layers_match([g_inter, s2])
    assert not patch_kv_cache_layout.overlaid_layers_match([g_inter, s3])
    assert not patch_kv_cache_layout.overlaid_layers_match([_make_group({"i": idx, "m": mla}, legacy=legacy), s2])

    aligned_spec = _FakeSpec(3072, alignment=4096)
    assert patch_kv_cache_layout.get_layer_block_stride(aligned_spec) == 4096
    assert patch_kv_cache_layout.overlaid_layers_match(
        [_make_group({"a": aligned_spec}, legacy=False), _make_group({"b": swa}, legacy=False)]
    )
    g_2k = _make_group({"c": _FakeSpec(2048)}, legacy=False)
    g_2k_aligned = _make_group({"d": _FakeSpec(2048, 4096)}, legacy=False)
    assert not patch_kv_cache_layout.overlaid_layers_match([g_2k, g_2k_aligned])

    patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages(KVCacheLayout.LBHNC, [g_inter, s2])
    with pytest.raises(ValueError, match=r"LBNHC.*\[1024, 4096\]"):
        patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages(KVCacheLayout.LBNHC, [g_inter, s3])
    patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages(KVCacheLayout.BLHNC, [g_inter, s3])
    with pytest.raises(ValueError, match="LHBNC"):
        patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages(KVCacheLayout.LHBNC, [g_inter])

    empty_proj = _make_group({"r0": _FakeSpec(2048), "r1": _FakeSpec(512)}, legacy=True, layer_names=[])
    assert patch_kv_cache_layout.group_layers_by_spec(empty_proj) == {}
    patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages(
        KVCacheLayout.LHBNC,
        [_make_group({"l0": mla}, legacy=True), empty_proj],
    )


def test_apply_kv_cache_layout_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setattr(kv_cache_planning, "validate_kv_cache_layout", sentinel)
    monkeypatch.setattr(patch_kv_cache_layout, "vllm_version_is", lambda _v: False)
    assert patch_kv_cache_layout.apply_kv_cache_layout_patch() is False
    assert kv_cache_planning.validate_kv_cache_layout is sentinel

    monkeypatch.setattr(patch_kv_cache_layout, "vllm_version_is", lambda v: v == "0.34.0")
    assert patch_kv_cache_layout.apply_kv_cache_layout_patch() is True
    assert kv_cache_planning.validate_kv_cache_layout is patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages
    assert patch_kv_cache_layout.apply_kv_cache_layout_patch() is False


def test_replicated_draft_pools_empty_pp_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    mamba = kv_cache_interface.MambaSpec(block_size=16, shapes=((32, 16),), dtypes=(torch.bfloat16,))
    full_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    swa_spec = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        sliding_window=64,
    )
    mamba_act = _make_group({"l": mamba}, legacy=True)
    mamba_empty = _make_group({"l": mamba}, legacy=True, layer_names=[])
    swa_act = _make_group({"s": swa_spec}, legacy=True)
    draft_act = _make_group({"d": full_spec}, legacy=True)
    draft_empty = _make_group({"d": full_spec}, legacy=True, layer_names=[])
    assert builder_mod._get_replicated_draft_pools([mamba_act, draft_act]) == [[mamba_act], [draft_act]]
    assert builder_mod._get_replicated_draft_pools([mamba_act, draft_empty]) is None
    assert builder_mod._get_replicated_draft_pools([mamba_empty, draft_act]) is None
    assert builder_mod._get_replicated_draft_pools([mamba_empty, swa_act, draft_act]) is None

    if vllm_version_is("0.34.0"):
        return

    attn = kv_cache_interface.AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, dcp_sharded=False
    )
    mla = kv_cache_interface.MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, dcp_sharded=False
    )
    dcp = kv_cache_interface.AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, dcp_sharded=True
    )
    mamba_cfg = single_type_manager.MambaManager.config()
    full_cfg = single_type_manager.FullAttentionManager.config()
    swa_cfg = single_type_manager.SlidingWindowManager.config(sliding_window=64)
    chunk_cfg = single_type_manager.ChunkedLocalAttentionManager.config(attention_chunk_size=64)

    mamba_grp = _make_group({"l0": mamba}, legacy=False, manager_config=mamba_cfg)
    mamba_grp_empty = _make_group({"l0": mamba}, legacy=False, layer_names=[], manager_config=mamba_cfg)
    swa_grp = _make_group({"s": attn}, legacy=False, manager_config=swa_cfg)
    chunk_grp = _make_group({"c": attn}, legacy=False, manager_config=chunk_cfg)
    mla_grp = _make_group({"m": mla}, legacy=False, manager_config=full_cfg)
    dcp_grp = _make_group({"d": dcp}, legacy=False, manager_config=full_cfg)
    draft_grp = _make_group({"dr": attn}, legacy=False, manager_config=full_cfg)
    draft_grp_empty = _make_group({"dr": attn}, legacy=False, layer_names=[], manager_config=full_cfg)

    assert builder_mod._get_native_replicated_draft_pools([mamba_grp, swa_grp]) is None
    assert builder_mod._get_native_replicated_draft_pools([mamba_grp, chunk_grp]) is None
    assert builder_mod._get_native_replicated_draft_pools([mamba_grp, draft_grp_empty]) is None
    assert builder_mod._get_native_replicated_draft_pools([mamba_grp_empty, draft_grp]) is None
    assert builder_mod._get_native_replicated_draft_pools([mamba_grp_empty, swa_grp, draft_grp]) is None
    assert builder_mod._get_native_replicated_draft_pools([mamba_grp, swa_grp, mla_grp, dcp_grp, draft_grp]) == [
        [mamba_grp, swa_grp, mla_grp, dcp_grp],
        [draft_grp],
    ]

    runtime = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_next")),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
        speculative_config=None,
    )
    monkeypatch.setattr(
        kv_cache_planning.DefaultKVCacheConfigBuilder,
        "_get_pool_bytes_per_block",
        Mock(return_value=5120),
    )
    built_cfg = SimpleNamespace(kv_cache_groups=[mla_grp])
    default_build = Mock(return_value=built_cfg)
    monkeypatch.setattr(
        kv_cache_planning.DefaultKVCacheConfigBuilder,
        "get_kv_cache_config_from_groups",
        default_build,
    )
    monkeypatch.setattr(builder_mod, "plan_layerwise_cache_reuse", lambda *_a: None)
    builder = builder_mod.AscendKVCacheConfigBuilder()
    assert builder._get_pool_bytes_per_block(runtime, [mla_grp]) == 5120  # type: ignore[arg-type]
    built = builder.get_kv_cache_config_from_groups(runtime, [mla_grp], 8)  # type: ignore[arg-type]
    default_build.assert_called_once_with(runtime, [mla_grp], 8)
    assert built is built_cfg and built.kv_transfer_config is None


def _planning_vllm_config(layout: KVCacheLayout) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
        speculative_config=None,
    )


def test_real_get_kv_cache_config_from_groups_mixed_page_lbhnc_overlay() -> None:
    """Verify real mixed-page LBHNC planning across release patch and native main."""
    mla = kv_cache_interface.MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    idx = AscendSFAIndexerCacheSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16)
    if vllm_version_is("0.34.0"):
        patch_kv_cache_layout.apply_kv_cache_layout_patch()
        assert (
            kv_cache_planning.validate_kv_cache_layout is patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages
        )
        swa = SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, sliding_window=64)
        mixed_specs = {"l0.mla": mla, "l0.idx": idx, "l1.mla": mla, "l1.idx": idx}
        g_mixed: Any = KVCacheGroupSpec(
            layer_names=list(mixed_specs),
            kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(mixed_specs),
        )
        s2: Any = KVCacheGroupSpec(layer_names=["s0", "s1"], kv_cache_spec=swa)
        s3: Any = KVCacheGroupSpec(layer_names=["s0", "s1", "s2"], kv_cache_spec=swa)
    else:
        assert patch_kv_cache_layout.apply_kv_cache_layout_patch() is False
        assert (
            kv_cache_planning.validate_kv_cache_layout
            is not patch_kv_cache_layout.validate_kv_cache_layout_for_mixed_pages
        )
        swa = kv_cache_interface.AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
        full_cfg = single_type_manager.FullAttentionManager.config()
        swa_cfg = single_type_manager.SlidingWindowManager.config(sliding_window=64)
        mixed_specs = {"l0.mla": mla, "l0.idx": idx, "l1.mla": mla, "l1.idx": idx}
        g_mixed = _make_group(mixed_specs, legacy=False, manager_config=full_cfg)
        s2 = _make_group({"s0": swa, "s1": swa}, legacy=False, manager_config=swa_cfg)
        s3 = _make_group({"s0": swa, "s1": swa, "s2": swa}, legacy=False, manager_config=swa_cfg)
    assert (mla.page_size_bytes, idx.page_size_bytes, swa.page_size_bytes) == (4096, 1024, 4096)

    num_blocks = 4
    bytes_per_block = 2 * mla.page_size_bytes + 2 * idx.page_size_bytes
    total_bytes = num_blocks * bytes_per_block

    lbhnc_cfg = kv_cache_planning.get_kv_cache_config_from_groups(
        _planning_vllm_config(KVCacheLayout.LBHNC),
        [g_mixed, s2],
        total_bytes,
    )
    assert lbhnc_cfg.num_blocks == num_blocks
    assert lbhnc_cfg.kv_cache_tensors == [
        kv_cache_interface.KVCacheTensor(
            size=total_bytes,
            layers=["l0.mla", "l1.mla"],
            layer_stride=num_blocks * mla.page_size_bytes,
            block_stride=mla.page_size_bytes,
            offset=0,
        ),
        kv_cache_interface.KVCacheTensor(
            size=total_bytes,
            layers=["l0.idx", "l1.idx"],
            layer_stride=num_blocks * idx.page_size_bytes,
            block_stride=idx.page_size_bytes,
            offset=2 * num_blocks * mla.page_size_bytes,
        ),
        kv_cache_interface.KVCacheTensor(
            size=total_bytes,
            layers=["s0", "s1"],
            layer_stride=num_blocks * swa.page_size_bytes,
            block_stride=swa.page_size_bytes,
            offset=0,
        ),
    ]

    via_builder = builder_mod.AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        _planning_vllm_config(KVCacheLayout.LBHNC),
        [g_mixed, s2],
        num_blocks,
    )
    assert via_builder.num_blocks == num_blocks
    assert via_builder.kv_cache_tensors == lbhnc_cfg.kv_cache_tensors

    with pytest.raises(ValueError, match=r"LBHNC.*\[1024, 4096\]"):
        kv_cache_planning.get_kv_cache_config_from_groups(
            _planning_vllm_config(KVCacheLayout.LBHNC),
            [g_mixed, s3],
            num_blocks * (3 * swa.page_size_bytes),
        )

    blhnc_cfg = kv_cache_planning.get_kv_cache_config_from_groups(
        _planning_vllm_config(KVCacheLayout.BLHNC),
        [g_mixed, s3],
        num_blocks * (3 * swa.page_size_bytes),
    )
    assert blhnc_cfg.num_blocks == num_blocks
    assert all(tensor.block_stride == 3 * swa.page_size_bytes for tensor in blhnc_cfg.kv_cache_tensors)
