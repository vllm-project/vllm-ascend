# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU tests for MemCache token-interleaved MLA key isolation and GVA layout."""

from types import SimpleNamespace

import pytest
import torch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.test_layerwise_strided_roundtrip import addresses
from tests.ut.distributed.ascend_store.test_segmented_cache_transfer import make_database, make_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import (
    with_mla_cache_layout_namespace,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend


def _make_group(
    layer_names: list[str],
    *,
    block_size: int = 128,
    mla_cache_layout: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    kv_lora_rank: int | None = 512,
    qk_rope_head_dim: int | None = 64,
    dcp_sharded: bool = False,
):
    spec = SimpleNamespace(
        block_size=block_size,
        mla_cache_layout=mla_cache_layout,
        dtype=dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    return SimpleNamespace(
        kv_cache_specs=dict.fromkeys(layer_names, spec),
        block_size=block_size,
        dcp_sharded=dcp_sharded,
    )


def _bind(
    groups,
    *,
    global_groups=None,
    pp_size: int = 1,
    pcp_size: int = 2,
    dcp_size: int = 1,
    grouped_block_size: list[int] | None = None,
    loop_layers: int | None = None,
):
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(loop_physical_num_hidden_layers=loop_layers)),
        speculative_config=SimpleNamespace(method="mtp" if loop_layers is not None else "dspark"),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=list(groups),
        global_kv_cache_groups=tuple(global_groups) if global_groups is not None else (),
    )
    return MemcacheBackend.bind_layerwise_keys(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        model_name="ml4",
        use_hybrid=len(groups) > 1,
        grouped_block_size=grouped_block_size or [128] * len(groups),
    )


def test_component_major_and_non_mla_preserve_legacy_memcache_keys():
    sfa_group = _make_group(["model.layers.0.self_attn.attn"], mla_cache_layout=None, dtype=torch.float8_e4m3fn)
    fia_draft = _make_group(["model.layers.72.self_attn.attn"], mla_cache_layout="component_major")
    builder = _bind([sfa_group, fia_draft], grouped_block_size=[128, 128])
    assert builder.namespace == ""
    assert builder.make_full_key(0, "abcd", 0, 0) == "ml4@0@abcd@0"
    assert builder.make_hit_check_keys(1, "abcd", 1) == ["ml4@1@abcd@0"]
    single = _bind([fia_draft], grouped_block_size=[128])
    assert single.make_full_key(0, "abcd", 0, 0) == "ml4@abcd@0"


def test_token_interleaved_isolates_lookup_full_and_partial_keys():
    sfa_group = _make_group(["model.layers.0.self_attn.attn"], mla_cache_layout=None, dtype=torch.float8_e4m3fn)
    indexer_group = _make_group(["model.layers.0.self_attn.indexer"], mla_cache_layout=None, dtype=torch.float8_e4m3fn)
    fia_draft = _make_group(["model.layers.72.self_attn.attn"], mla_cache_layout="component_major")
    ti_draft = _make_group(["model.layers.72.self_attn.attn"], mla_cache_layout="token_interleaved")

    old = _bind([sfa_group, indexer_group, fia_draft], grouped_block_size=[128, 128, 128])
    scheduler = _bind([sfa_group, indexer_group, ti_draft], grouped_block_size=[128, 128, 128])
    worker = _bind([sfa_group, indexer_group, ti_draft], grouped_block_size=[128, 128, 128])

    assert scheduler.namespace == worker.namespace == "mla-ti-g2-n1-b128-bfloat16-512x64-v1"
    for group_id in range(3):
        full = worker.make_full_key(group_id, "abcd", 0, 0)
        assert scheduler.make_hit_check_keys(group_id, "abcd", 1) == [full]
        assert full not in old.make_hit_check_keys(group_id, "abcd", 1)
        partial = worker.make_partial_key("ml4", "req-1", group_id, 1, 80, 0)
        assert partial != old.make_partial_key("ml4", "req-1", group_id, 1, 80, 0)
        assert partial != full


def test_global_kv_cache_groups_align_pp_workers_and_scheduler():
    sfa_group = _make_group(["model.layers.0.self_attn.attn"], mla_cache_layout=None)
    ti_draft = _make_group(["model.layers.72.self_attn.attn"], mla_cache_layout="token_interleaved")
    global_groups = (sfa_group, ti_draft)

    scheduler = _bind(global_groups, global_groups=global_groups, pp_size=2, grouped_block_size=[128, 128])
    # PP stage 0 holds only target layers in local kv_cache_groups but shares global_kv_cache_groups.
    pp0_worker = _bind([sfa_group], global_groups=global_groups, pp_size=2, grouped_block_size=[128, 128])
    assert scheduler.namespace == pp0_worker.namespace == "mla-ti-g1-n1-b128-bfloat16-512x64-v1"
    assert pp0_worker.make_full_key(0, "abcd", 0, 0) in scheduler.make_hit_check_keys(0, "abcd", 1)


def test_namespace_distinguishes_dtype_block_size_composes_and_validates():
    bf16_128 = _make_group(["l0"], mla_cache_layout="token_interleaved", dtype=torch.bfloat16, block_size=128)
    fp8_128 = _make_group(["l0"], mla_cache_layout="token_interleaved", dtype=torch.float8_e4m3fn, block_size=128)
    bf16_256 = _make_group(["l0"], mla_cache_layout="token_interleaved", dtype=torch.bfloat16, block_size=256)

    ns_bf16_128 = with_mla_cache_layout_namespace(SimpleNamespace(kv_cache_groups=[bf16_128]), "")
    ns_fp8_128 = with_mla_cache_layout_namespace(SimpleNamespace(kv_cache_groups=[fp8_128]), "")
    ns_bf16_256 = with_mla_cache_layout_namespace(SimpleNamespace(kv_cache_groups=[bf16_256]), "")
    assert len({ns_bf16_128, ns_fp8_128, ns_bf16_256}) == 3

    composed = _bind([bf16_128], grouped_block_size=[128], loop_layers=8)
    assert composed.namespace == f"glm-loop-mtp-layer-order-v3:{ns_bf16_128}"

    malformed = _make_group(["l0"], mla_cache_layout="token_interleaved", kv_lora_rank=None)
    with pytest.raises(ValueError, match="kv_lora_rank"):
        with_mla_cache_layout_namespace(SimpleNamespace(kv_cache_groups=[malformed]), "")


def test_mixed_layout_group_distinguishes_layer_layout_assignments():
    ti_spec = SimpleNamespace(
        block_size=128,
        mla_cache_layout="token_interleaved",
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    fia_spec = SimpleNamespace(
        block_size=128,
        mla_cache_layout="component_major",
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    g_ti_fia = SimpleNamespace(kv_cache_specs={"l0": ti_spec, "l1": fia_spec}, block_size=128, dcp_sharded=False)
    g_fia_ti = SimpleNamespace(kv_cache_specs={"l0": fia_spec, "l1": ti_spec}, block_size=128, dcp_sharded=False)
    g_ti_ti = SimpleNamespace(kv_cache_specs={"l0": ti_spec, "l1": ti_spec}, block_size=128, dcp_sharded=False)
    g_ti_single = SimpleNamespace(kv_cache_specs={"l0": ti_spec}, block_size=128, dcp_sharded=False)

    tags = [
        with_mla_cache_layout_namespace(SimpleNamespace(kv_cache_groups=[group]), "")
        for group in (g_ti_fia, g_fia_ti, g_ti_ti, g_ti_single)
    ]
    assert len(set(tags)) == 4
    assert tags[2] == "mla-ti-g0-n2-b128-bfloat16-512x64-v1"
    assert tags[3] == "mla-ti-g0-n1-b128-bfloat16-512x64-v1"


@pytest.mark.parametrize("padding", [0, 64])
def test_gva_roundtrip_with_sfa_indexer_and_token_interleaved_dspark(padding):
    elems = 128 * 576
    page_bytes = elems * 2
    sfa_names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    indexer_names = [f"model.layers.{i}.self_attn.indexer" for i in range(4)]
    draft_names = [f"model.layers.{i}.self_attn.attn" for i in range(4, 7)]

    def build_pool(fill, gap):
        sfa = {name: torch.zeros(3, 128, 1, 576, dtype=torch.uint8) for name in sfa_names}
        indexer = {
            name: (torch.zeros(3, 128, 1, 128, dtype=torch.uint8), torch.zeros(3, 128, 1, 4, dtype=torch.uint8))
            for name in indexer_names
        }
        raw = [torch.full((3, elems + gap), fill, dtype=torch.bfloat16) for _ in draft_names]
        draft = {name: owner[:, :elems].view(3, 128, 1, 576) for name, owner in zip(draft_names, raw, strict=True)}
        worker = make_worker({**sfa, **indexer, **draft}, layerwise=True)
        db = make_database(worker, 1)
        db.block_size = [128]
        return raw, draft, db

    _, src, src_db = build_pool(-1, padding)
    dst_raw, dst, dst_db = build_pool(-9, padding * 2)
    prior_bytes = 4 * 128 * 576 + 4 * 128 * (128 + 4)

    for j, name in enumerate(draft_names):
        layer_id = 4 + j
        src[name][1].copy_(torch.arange(elems).reshape(128, 1, 576).remainder(191) + j)
        src_addrs, src_sizes, src_gva = addresses(src_db, "gva", 1, 128, layer_id=layer_id)
        dst_addrs, dst_sizes, dst_gva = addresses(dst_db, "gva", 1, 128, layer_id=layer_id)
        assert src_sizes == dst_sizes == [page_bytes]
        assert src_gva == dst_gva == [4096 + prior_bytes + j * page_bytes]
        assert src_addrs == [src[name][1].data_ptr()] and dst_addrs == [dst[name][1].data_ptr()]

        payload = src[name][1].view(torch.uint8).flatten().clone()
        offset = dst_addrs[0] - dst_raw[j].data_ptr()
        dst_raw[j].view(torch.uint8).flatten()[offset : offset + dst_sizes[0]].copy_(payload)
        assert torch.equal(src[name][1], dst[name][1])
        assert torch.all(dst_raw[j][[0, 2]] == -9)
        if padding > 0:
            assert torch.all(dst_raw[j][1, elems:] == -9)
