# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regress the complete DecodeBench lookup through upstream truncation."""

import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from vllm_ascend.patch.platform import patch_decode_bench_connector

pytestmark = pytest.mark.skipif(
    not patch_decode_bench_connector._uses_spec_owned_cache_api(), reason="Spec-owned DecodeBench cache API"
)


@pytest.mark.parametrize(
    "swa_hit,limit,expected", [(8192, 8192, 6144), (0, 8192, 6144), (6144, 8192, 6144), (8192, 1024, 0)]
)
@pytest.mark.parametrize("recurrent_hit", [0, 6144])
def test_full_decode_bench_lookup_reconciles_stale_window(swa_hit, limit, expected, recurrent_hit):
    fa = kvi.FullAttentionSpec(block_size=1024, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    swa = kvi.SlidingWindowSpec(
        block_size=1024, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, sliding_window=2048
    )
    recurrent = kvi.MambaSpec(block_size=1024, shapes=((128,),), dtypes=(torch.float32,), mamba_cache_mode="all")
    groups = [
        kvi.KVCacheGroupSpec([name], spec) for name, spec in [("target", fa), ("window", swa), ("state", recurrent)]
    ]
    config = kvi.KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    config.kv_transfer_config = SimpleNamespace(kv_connector="DecodeBenchConnector")
    null = KVCacheBlock(0, is_null=True)
    full = [KVCacheBlock(i + 1, ref_cnt=2) for i in range(8)]
    window = [null] * (max(0, swa_hit // 1024 - 2)) + [
        KVCacheBlock(20 + i, ref_cnt=3) for i in range(min(2, swa_hit // 1024))
    ]
    state = [KVCacheBlock(40 + i, ref_cnt=2) for i in range(recurrent_hit // 1024)]
    computed = (full, window, state)
    original = [list(g) for g in computed]
    counts = [b.ref_cnt for g in computed for b in g]
    hit_lookup = MagicMock(return_value=(computed, [8192, swa_hit, recurrent_hit]))
    manager = object.__new__(KVCacheManager)
    manager.enable_caching = True
    manager.kv_cache_config = config
    manager.empty_kv_cache_blocks = KVCacheBlocks(((), (), ()))
    manager.coordinator = SimpleNamespace(
        full_attention_group_id=0,
        scheduler_block_size=1024,
        find_longest_cache_hit_per_group=hit_lookup,
        single_type_managers=[
            SimpleNamespace(block_size=1024, block_pool=SimpleNamespace(null_block=null)) for _ in groups
        ],
    )
    request = SimpleNamespace(
        request_id="hit8192-window2048",
        prefix_cache_hit_limit=-1,
        block_hashes=tuple(range(8)),
        get_max_cache_hit_length=lambda value: 8192 if value is None else value,
    )
    if expected:
        # Reproduce the failure before exercising the complete patched lookup.
        with pytest.raises(AssertionError):
            manager.truncate_computed_blocks(KVCacheBlocks((full, [], [])), expected)
    blocks, num_local, shared, diverged = manager.get_computed_blocks_for_connector(request, limit)
    assert (num_local, shared, diverged) == (expected, 0, swa_hit != expected or recurrent_hit != expected)
    assert len(blocks.blocks[0]) == len(blocks.blocks[1]) == expected // 1024
    assert list(blocks.blocks[2]) == (state if recurrent_hit == expected else [])
    if swa_hit != expected:
        assert all(b is null for b in blocks.blocks[1])
    else:
        assert blocks.blocks[1] == window[: expected // 1024]
    assert all(list(before) == after for before, after in zip(computed, original, strict=True))
    assert counts == [b.ref_cnt for g in computed for b in g]
    hit_lookup.assert_called_once_with(request.block_hashes, limit)


@pytest.mark.parametrize("connector", ["NixlConnector", "OffloadingConnector", "MultiConnector"])
@pytest.mark.parametrize("has_full_attention", [True, False])
def test_real_connector_lookup_keeps_upstream_fallback(connector, has_full_attention):
    manager = object.__new__(KVCacheManager)
    manager.kv_cache_config = SimpleNamespace(
        has_mamba_layers=True,
        kv_transfer_config=SimpleNamespace(kv_connector=connector, kv_connector_extra_config={}),
    )
    manager.coordinator = SimpleNamespace(**({"full_attention_group_id": 0} if has_full_attention else {}))
    expected = (object(), 1024, 0)
    manager.get_computed_blocks = MagicMock(return_value=expected)
    assert manager.get_computed_blocks_for_connector(object()) == (*expected, False)
    manager.get_computed_blocks.assert_called_once()


def test_mamba_only_decode_bench_keeps_upstream_lookup():
    manager = object.__new__(KVCacheManager)
    manager.kv_cache_config = SimpleNamespace(
        has_mamba_layers=True,
        kv_transfer_config=SimpleNamespace(kv_connector="DecodeBenchConnector"),
    )
    manager.coordinator = SimpleNamespace()
    expected = (object(), 0, 0)
    manager.get_computed_blocks = MagicMock(return_value=expected)
    assert manager.get_computed_blocks_for_connector(object()) == (*expected, False)


def test_multiconnector_detects_synthetic_history_and_registration_is_idempotent():
    transfer = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": [{"kv_connector": "DecodeBenchConnector"}]},
    )
    assert patch_decode_bench_connector._uses_decode_bench_history(transfer)
    before = KVCacheManager.get_computed_blocks_for_connector
    patch_decode_bench_connector._install_connector_patch()
    assert KVCacheManager.get_computed_blocks_for_connector is before


def test_native_layer_api_is_not_patched(monkeypatch):
    before = KVCacheManager.get_computed_blocks_for_connector
    monkeypatch.setattr(kvi.KVCacheGroupSpec, "__dataclass_fields__", {})
    assert not patch_decode_bench_connector._uses_spec_owned_cache_api()
    patch_decode_bench_connector._install_connector_patch()
    assert KVCacheManager.get_computed_blocks_for_connector is before


def test_native_api_can_import_patch_without_legacy_types(monkeypatch):
    before = KVCacheManager.get_computed_blocks_for_connector
    worker = patch_decode_bench_connector.upstream.DecodeBenchConnectorWorker
    for name in ("KVCacheGroupSpec", "SlidingWindowSpec", "iter_layer_specs"):
        monkeypatch.delattr(kvi, name)
    spec = importlib.util.spec_from_file_location("native_decode_bench_probe", patch_decode_bench_connector.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    assert not module._uses_spec_owned_cache_api()
    assert KVCacheManager.get_computed_blocks_for_connector is before
    assert patch_decode_bench_connector.upstream.DecodeBenchConnectorWorker is worker
