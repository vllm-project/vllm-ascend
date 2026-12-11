# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.config.kv_transfer import KVTransferConfig

from vllm_ascend.models.qwen4_exp.cache_config import validate_qsa_c8_hisparse_transfer
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize("cache_format", ["int8_c8", "mxfp8_c8"])
def test_c8_hisparse_plans_bf16_carrier_for_host_resident_and_hot(monkeypatch, cache_format):
    if vllm_version_is("0.34.0"):
        pytest.skip("Requires vLLM Core's native cache planner")
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.hisparse.layout import create_hisparse_layout, get_hisparse_page_layer_configs
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        KVQuantMode,
        MLAAttentionSpec,
        SparseCacheRole,
        compute_layout_strides,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_compat import bridge_attention_layout
    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAInt8C8Spec, QSAKVCacheFormat, QSAMXFP8Spec

    kv_format = QSAKVCacheFormat(cache_format)
    local_heads, total_heads, head_dim, block_size, record_bytes = 2, 4, 256, 128, 544
    physical_row_bytes = local_heads * record_bytes
    local_page_bytes = block_size * physical_row_bytes
    template = AttentionSpec(
        block_size=block_size,
        num_kv_heads=local_heads,
        head_size=head_dim,
        dtype=torch.float8_e4m3fn,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    layer_config = FullAttentionManager.layer_config(template)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "get_kv_cache_config", lambda *_: layer_config)
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads = local_heads
    layer.head_dim = head_dim
    layer.qsa_kv_format = kv_format
    layer.index_group = SimpleNamespace(logical_topk_indices=torch.empty(1, 2051, dtype=torch.int32))
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        attention_config=SimpleNamespace(
            hisparse_config=SimpleNamespace(device_buffer_size=None, eager_host_mirror=True)
        ),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: total_heads, max_model_len=block_size),
        speculative_config=None,
        num_speculative_tokens=0,
    )
    ordinary = layer.get_kv_cache_config(config)
    ordinary_type = QSAInt8C8Spec if kv_format is QSAKVCacheFormat.INT8_C8 else QSAMXFP8Spec
    assert isinstance(ordinary.spec, ordinary_type) and bridge_attention_layout(ordinary) is ordinary.spec

    layer.hisparse_cache = object()
    carrier = torch.empty(1, local_heads, block_size, record_bytes // 2, dtype=torch.bfloat16)
    layer.bind_kv_cache(carrier)
    assert layer.kv_cache is carrier and layer.get_mxfp_v_scale_cache_entry() is None

    source = layer.get_kv_cache_config(config)
    spec = source.spec
    assert spec.cache_role is SparseCacheRole.SPARSE
    assert spec.is_index_group_leader and spec.topk_buffer_width == 2051
    assert spec.dtype is torch.bfloat16 and spec.kv_quant_mode is KVQuantMode.NONE
    assert spec.num_heads == local_heads and spec.state_content_size_bytes == record_bytes
    assert spec.page_size_bytes == local_page_bytes
    assert compute_layout_strides(spec, 3, 1, KVCacheLayout.BLNHC)[2:] == (record_bytes, physical_row_bytes, 1)

    indexer = FullAttentionManager.layer_config(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=132,
            dtype=torch.int8,
            tokens_per_state=4,
            cache_role=SparseCacheRole.INDEXER,
        )
    )
    page_configs = get_hisparse_page_layer_configs(config, {"qsa": source, "indexer": indexer})
    assert page_configs["qsa.hisparse_resident"].spec.page_size_bytes == local_page_bytes
    hot = page_configs["qsa.hisparse_hot"].spec
    assert hot.page_size_bytes == local_page_bytes and hot.get_block_stride_alignment() == physical_row_bytes

    source_group = KVCacheGroup.from_layers({"qsa": source}, host_resident=True)
    layout = create_hisparse_layout(config, [source_group], host_budget=3 * block_size * total_heads * record_bytes)
    assert not layout.shared_host_pool
    assert layout.host_num_blocks == 3 and layout.host_block_stride == local_page_bytes


@pytest.mark.parametrize(
    ("role", "backend", "layerwise", "allowed"),
    [
        ("kv_consumer", "memfabric", False, True),
        ("kv_producer", "memfabric", False, False),
        ("kv_both", "memfabric", False, False),
        ("kv_consumer", "mooncake", False, False),
        ("kv_consumer", "memfabric", True, False),
    ],
)
def test_c8_hisparse_requires_decode_memfabric_pull(role, backend, layerwise, allowed):
    transfer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": role},
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": role,
                    "kv_connector_extra_config": {"transfer_backend": backend, "use_layerwise": layerwise},
                },
            ]
        },
    )
    config = SimpleNamespace(kv_transfer_config=transfer)
    if allowed:
        validate_qsa_c8_hisparse_transfer(config)
    else:
        with pytest.raises(NotImplementedError, match="Decode-side Mooncake MemFabric Pull"):
            validate_qsa_c8_hisparse_transfer(config)
