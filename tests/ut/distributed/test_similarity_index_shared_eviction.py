# SPDX-License-Identifier: Apache-2.0
"""Regression tests for evicting entries sharing a pHash or resized key in LocalSimilarityIndex."""

from __future__ import annotations

import sys
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_similarity_classes():
    saved = {}
    for pkg_name, rel in [
        ("vllm_ascend", "vllm_ascend"),
        ("vllm_ascend.distributed", "vllm_ascend/distributed"),
        ("vllm_ascend.distributed.ec_transfer", "vllm_ascend/distributed/ec_transfer"),
        ("vllm_ascend.distributed.ec_transfer.similarity", "vllm_ascend/distributed/ec_transfer/similarity"),
    ]:
        if pkg_name not in sys.modules:
            m = types.ModuleType(pkg_name)
            m.__path__ = [str(_REPO_ROOT / rel)]
            sys.modules[pkg_name] = m
            saved[pkg_name] = None
    from vllm_ascend.distributed.ec_transfer.similarity.similarity_cache_config import SimilarityCacheConfig
    from vllm_ascend.distributed.ec_transfer.similarity.similarity_index import LocalSimilarityIndex

    return SimilarityCacheConfig, LocalSimilarityIndex


def test_evicting_multiple_victims_sharing_phash_and_resized_key_does_not_raise_keyerror():
    SimilarityCacheConfig, LocalSimilarityIndex = _load_similarity_classes()
    cfg = SimilarityCacheConfig(max_capacity=2, eviction_threshold=1.0, lower_watermark=0.2, max_hamming=3)
    idx = LocalSimilarityIndex(cfg)

    idx.batch_register_phashes([("img_1", 0x1234, "shared_rk"), ("img_2", 0x1234, "shared_rk")])
    assert idx.similarity_cache == {}
    assert idx.phash_to_resized_mm_hashes == {}
    assert idx._phash_band_index == {}
    assert idx.batch_recall([0x1234]) == [[]]


def test_partial_eviction_preserves_shared_resized_key_for_surviving_entry():
    SimilarityCacheConfig, LocalSimilarityIndex = _load_similarity_classes()
    cfg = SimilarityCacheConfig(max_capacity=2, eviction_threshold=1.0, lower_watermark=0.5, max_hamming=3)
    idx = LocalSimilarityIndex(cfg)

    idx.batch_register_phashes([("img_1", 0x5678, "shared_rk"), ("img_2", 0x5678, "shared_rk")])
    assert len(idx.similarity_cache) == 1
    assert idx.batch_recall([0x5678]) == [["shared_rk"]]


def test_partial_eviction_drops_only_evicted_distinct_resized_key():
    SimilarityCacheConfig, LocalSimilarityIndex = _load_similarity_classes()
    cfg = SimilarityCacheConfig(max_capacity=2, eviction_threshold=1.0, lower_watermark=0.5, max_hamming=3)
    idx = LocalSimilarityIndex(cfg)

    idx.batch_register_phashes([("img_1", 0x9ABC, "rk_1"), ("img_2", 0x9ABC, "rk_2")])
    assert len(idx.similarity_cache) == 1
    survivor = next(iter(idx.similarity_cache.values()))
    assert idx.batch_recall([0x9ABC]) == [survivor.resized_keys]
