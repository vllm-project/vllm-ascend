# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for GLM-Next unified KV cache allocation and runtime views."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, KVCacheTensor, MambaSpec

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolTailBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendMLAAttentionSpec
from vllm_ascend.models.glm5next.cache_config import (
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers
from vllm_ascend.worker.v2 import attn_utils

MAIN = "model.layers.1.attn"
INDEXER = "model.layers.1.indexer.k_cache"
STATE = "model.layers.1.indexer.tail_cache"
MAMBA = "model.layers.0.linear_attn"


def _make_config(model_type: str = "glm5_next_text"):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64,
            hf_config=SimpleNamespace(model_type=model_type),
            hf_text_config=SimpleNamespace(model_type=model_type),
            get_num_layers=lambda _: 2,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        max_in_flight_tokens=8,
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            num_gpu_blocks_override=None,
            mamba_cache_mode="none",
            enable_prefix_caching=False,
            prefix_cache_retention_interval=0,
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                is_layer_compact=True,
                is_block_compact=True,
                is_block_outermost=False,
            ),
        ),
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(static_forward_context=None),
    )


def _make_specs(main_head_size: int = 4, block_size: int = 8):
    return {
        MAIN: AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=main_head_size,
            kv_lora_rank=main_head_size,
            qk_rope_head_dim=0,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
        INDEXER: AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
            tokens_per_state=2,
        ),
        STATE: AscendIndexerKPoolTailSpec(
            block_size=2,
            ring_capacity=2,
            sliding_window=2,
            compress_ratio=2,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
        MAMBA: MambaSpec(
            block_size=block_size,
            shapes=((2, 2), (1, 2, 2)),
            dtypes=(torch.bfloat16, torch.float32),
        ),
    }


def _make_layers(specs):
    backends = {
        MAIN: AscendSFABackend,
        INDEXER: AscendIndexerKPoolBackend,
        STATE: AscendIndexerKPoolTailBackend,
        MAMBA: GDNAttentionBackend,
    }
    return {
        name: SimpleNamespace(get_attn_backend=lambda b=backends[name]: b, num_heads=1)
        for name in specs
    }


def _make_plan(num_blocks: int = 3, main_head_size: int = 4, model_type: str = "glm5_next_text"):
    register_all_kvcache_specs(None)
    config = _make_config(model_type=model_type)
    specs = _make_specs(main_head_size)
    groups = get_glm5_next_kv_cache_groups(config, specs)
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=num_blocks)
    return config, specs, groups, plan


@pytest.mark.parametrize(
    ("use_layerwise", "independent_layers"),
    [(None, None), (False, None), (True, None), (True, "all")],
    ids=["no-transfer", "non-layerwise", "layerwise", "independent"],
)
def test_unified_glm_shared_slots_preserve_single_backing_and_aliasing(
    monkeypatch, use_layerwise, independent_layers
):
    config, specs, _, plan = _make_plan()
    if use_layerwise is not None:
        extra_config = {"backend": "memcache", "use_layerwise": use_layerwise}
        if independent_layers is not None:
            extra_config["layerwise_independent_layers"] = independent_layers
        config.kv_transfer_config = SimpleNamespace(
            kv_connector="AscendStoreConnector", kv_connector_extra_config=extra_config
        )
    allocated_sizes = []
    allocate = attn_utils._allocate_int8_cache_tensor

    def allocate_backing(size, alignment, device):
        allocated_sizes.append(size)
        return allocate(size, alignment, device)

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate_backing)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: _make_layers(specs))

    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), None, [8, 2, 8]
    )

    assert set(caches) == {MAIN, INDEXER, STATE, MAMBA}
    assert allocated_sizes == [plan.kv_cache_tensors[0].size]
    assert caches[MAIN][0].data_ptr() == caches[MAMBA][0].data_ptr()
    assert caches[INDEXER][0].data_ptr() == caches[STATE][0].data_ptr()
    assert caches[MAIN][0].data_ptr() != caches[INDEXER][0].data_ptr()
    assert len(caches[MAIN]) == 1
    assert caches[MAIN][0].shape == (3, 8, 1, 4)
    assert caches[STATE][0].shape == (3, 2, 2)
    if use_layerwise is not None:
        assert caches[MAIN][0].data_ptr() % (2 * 1024 * 1024) == 0


@pytest.mark.parametrize("model_type", ["glm5_next_text", "glm5_next_mtp"])
def test_unified_glm_nope_main_and_standalone_mtp(monkeypatch, model_type):
    register_all_kvcache_specs(None)
    config = _make_config(model_type=model_type)
    specs = _make_specs(main_head_size=8, block_size=8)
    if model_type == "glm5_next_mtp":
        del specs[MAMBA]
        kernel_block_sizes = [4, 2]
    else:
        kernel_block_sizes = [4, 8]
    groups = get_glm5_next_kv_cache_groups(config, specs)
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=2)

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: _make_layers(specs))

    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), None, kernel_block_sizes)
    assert len(caches[MAIN]) == 1
    assert caches[MAIN][0].shape == (4, 4, 1, 8)
    assert caches[INDEXER][0].shape == (4, 2, 1, 4)
    assert caches[STATE][0].shape == (2, 2, 2)


@pytest.mark.parametrize("kernel_size", [4, 8])
def test_glm_fp8_indexer_keys_and_scales_share_padded_pages_without_overlapping(
    monkeypatch, kernel_size, tmp_path
):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader, request_manager_blocks

    config = _make_config()
    specs = _make_specs()
    specs[INDEXER] = replace(
        specs[INDEXER],
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        page_size_padded=640,
    )
    register_all_kvcache_specs(None)
    groups = get_glm5_next_kv_cache_groups(config, specs)
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=3)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: _make_layers(specs))

    caches = attn_utils.allocate_kv_cache_main(
        plan, torch.device("cpu"), None, [kernel_size, 2, 8]
    )
    key, scale = caches[INDEXER]
    page_bytes = next(
        d.block_stride for d in plan.kv_cache_tensors if INDEXER in get_kv_cache_tensor_layers(d)
    )
    rows = kernel_size // 2
    assert key.shape == (3 * 8 // kernel_size, rows, 1, 128)
    assert scale.shape == (3 * 8 // kernel_size, rows, 1, 1)
    assert key.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
    assert key.stride(0) == scale.stride(0) * scale.element_size() == page_bytes // (8 // kernel_size)
    assert scale.data_ptr() - key.data_ptr() == rows * 128
    key[1].view(torch.uint8).fill_(23)
    scale[2].fill_(7)
    assert torch.count_nonzero(key[2].view(torch.uint8)) == 0
    assert torch.count_nonzero(scale[:2]) == 0
    assert torch.all(key[1].view(torch.uint8) == 23)

    runner = SimpleNamespace(
        kv_cache_config=plan,
        kv_caches={INDEXER: scale},
        kernel_block_sizes=[kernel_size],
        attn_groups=[
            [
                SimpleNamespace(
                    kernel_block_size=None,
                    kv_cache_group_id=0,
                    kv_cache_spec=specs[INDEXER],
                    layer_names=[INDEXER],
                    backend=AscendIndexerKPoolBackend,
                )
            ]
        ],
        requests={"r": SimpleNamespace(block_ids=([1],))},
    )
    for page, row in enumerate(scale):
        row.fill_(page)
    reader = KvCacheReader(runner)
    manager_rows = request_manager_blocks(runner, "r")
    (snap,) = reader.iter_request_snapshots(req_id="r", manager_block_ids_by_group=manager_rows, out_dir=tmp_path)
    expected = [2, 3] if kernel_size == 4 else [1]
    assert snap.payload["block_ids"] == expected
    assert snap.payload["tensor"][:, 0, 0, 0].tolist() == expected
    assert reader.estimate_dump_bytes(manager_block_ids_by_group=manager_rows) == snap.payload["tensor"].nbytes


def test_speculative_tail_view_preserves_all_nine_physical_rows():
    from vllm.v1.worker.utils import AttentionGroup

    spec = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=9,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
        page_size_padded=256,
    )
    config = SimpleNamespace(
        num_blocks=3,
        num_blocks_of=lambda _t: 3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * spec.page_size_bytes,
                layers=[STATE],
                offset=0,
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[STATE], kv_cache_spec=spec)],
    )
    raw = torch.zeros(3 * spec.page_size_bytes, dtype=torch.int8)
    (view,) = attn_utils.create_kv_cache_runtime_views(
        config, raw, [AttentionGroup(AscendIndexerKPoolTailBackend, [STATE], spec, 0)], [4], {}
    )[STATE]
    assert view.shape == (3, 9, 4)
    assert view.stride() == (64, 4, 1)
    view[1, 8].fill_(7)
    torch.testing.assert_close(raw.view(torch.float32)[96:100], torch.full((4,), 7.0))
    assert not torch.count_nonzero(view[0])
    assert not torch.count_nonzero(view[2])
