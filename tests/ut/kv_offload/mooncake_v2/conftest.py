# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def qsa_compressed_block_scales() -> tuple[int, int, int]:
    from vllm_ascend.models.qwen4_exp import qsa

    manager_block_size = 1024
    cache_config = SimpleNamespace(cache_dtype="auto", block_size=manager_block_size)
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    layer_name = "model.layers.0.self_attn.indexer.compressed_key_cache"
    scales = []
    for cache_cls, prefix in (
        (qsa.AscendPCPQSACompressedKeyCache, f"{layer_name}.pcp"),
        (qsa.AscendQSACompressedKeyCache, layer_name),
    ):
        cache = cache_cls(
            head_size=32,
            dtype=torch.bfloat16,
            prefix=prefix,
            cache_config=cache_config,
            compress_ratio=4,
            vllm_config=vllm_config,
        )
        kernel_block = cache.get_attn_backend().get_supported_kernel_block_sizes()[0]
        assert kernel_block == qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE
        scales.append(manager_block_size // kernel_block)
    return manager_block_size, scales[0], scales[1]
