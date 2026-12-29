# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.glm5_next_cann_keypool import write_keypool_caches
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_caches
from vllm_ascend.worker.v2.attn_utils import allocate_kv_cache_ascend


def _view_kpool_indexer_cache(layer_name: str, spec: AscendMLAAttentionSpec, raw: torch.Tensor, kernel_block_size: int):
    num_blocks = raw.numel() // spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=raw.numel(),
                layers=[layer_name],
                offset=0,
                layer_stride=raw.numel(),
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
    )
    layer = SimpleNamespace(
        get_attn_backend=lambda: AscendIndexerKPoolBackend,
        bind_kv_cache=lambda kv_cache: setattr(layer, "kv_cache", kv_cache),
    )
    forward_context = {layer_name: layer}
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC),
        attention_config=SimpleNamespace(hisparse_config=None),
        compilation_config=SimpleNamespace(static_forward_context=forward_context),
    )
    raw_caches = allocate_kv_cache_ascend(
        config,
        raw.device,
        KVCacheLayout.LBNHC,
        [kernel_block_size],
        allocate=lambda _size: raw.view(torch.int8),
    )
    bind_kv_caches(raw_caches, forward_context, config, vllm_config)
    return layer.kv_cache


pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")


@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_int8_key_scale_write_preserves_padding_and_invalid_slots(use_graph):
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        model_version="glm5_next",
        tokens_per_state=4,
        indexes_kv_by_block_stride=True,
        page_size_padded=8192,
    )
    raw = torch.full((2 * spec.page_size_bytes,), 77, dtype=torch.uint8, device="npu")
    expected_raw = raw.clone()
    cache, scales = _view_kpool_indexer_cache("test", spec, raw, 128)
    expected_cache, expected_scales = _view_kpool_indexer_cache("expected", spec, expected_raw, 128)
    pooled = torch.arange(6 * 128, device="npu").reshape(6, 128).remainder(127).to(torch.int8)
    pooled[1].zero_()
    pooled_scales = torch.tensor([1, 0.125, 0.25, 0.5, 2, 4], dtype=torch.float16, device="npu")
    slots = [-1, 0, 31, 32, 63, 64]
    metadata = SimpleNamespace(pooled_slot_mapping=torch.tensor(slots, device="npu"))
    inputs = SimpleNamespace(
        write_indices=torch.empty((0, 1), dtype=torch.int64, device="npu"),
        state_indices=torch.empty((0, 1), dtype=torch.int64, device="npu"),
        page_rows=4,
    )
    tail = torch.zeros((2, 4, 256), device="npu")
    state = torch.zeros((1, 4, 256), device="npu")

    def run():
        write_keypool_caches(
            tail,
            cache,
            None,
            None,
            pooled,
            metadata,
            SimpleNamespace(cann_inputs=inputs),
            state,
            scale_cache=scales,
            pooled_scales=pooled_scales,
        )

    run()
    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        graph.replay()
    torch.npu.synchronize()
    for row, slot in enumerate(slots):
        if 0 <= slot < 64:
            expected_cache[slot // 32, slot % 32, 0].copy_(pooled[row])
            expected_scales[slot // 32, slot % 32, 0, 0].copy_(pooled_scales[row])
    # Whole-page comparison includes the interleaved scales and untouched padding.
    torch.testing.assert_close(raw.cpu(), expected_raw.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_int8_operator_reads_managed_pages(use_graph):
    pytest.importorskip("cann_ops_transformer")
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        model_version="glm5_next",
        tokens_per_state=4,
        indexes_kv_by_block_stride=True,
        page_size_padded=8192,
    )
    raw = torch.zeros(20 * spec.page_size_bytes, dtype=torch.uint8, device="npu")
    keys, scales = _view_kpool_indexer_cache("operator", spec, raw, 128)
    torch.manual_seed(1024)
    keys.copy_(torch.randint(-127, 128, keys.shape, device="npu", dtype=torch.int8))
    scales.copy_(torch.rand(scales.shape, device="npu") * 0.01 + 0.001)
    scales = scales.squeeze(-1)
    query = torch.randint(-127, 128, (2, 32, 128), device="npu", dtype=torch.int8)
    weights = torch.rand(2, 32, device="npu", dtype=torch.float16)
    kwargs = dict(
        actual_seq_q=torch.tensor([1, 2], device="npu", dtype=torch.int32),
        actual_seq_k=torch.tensor([0, 640], device="npu", dtype=torch.int32),
        block_table=torch.arange(20, device="npu", dtype=torch.int32).repeat(2, 1),
        q_descale=torch.full((2, 32), 0.01, device="npu", dtype=torch.float16),
        layout_q="TND",
        layout_k="PA_BBND",
        topk=2048,
        pool_size=4,
        mask_mode=3,
        quant_mode=2,
    )
    tail = torch.tensor([3, 0], device="npu", dtype=torch.int32)

    def run(k, s):
        return torch.ops.cann_ops_transformer.pool_key_indexer(query, k, weights, tail, k_descale=s, **kwargs)[0]

    expected = run(keys.contiguous(), scales.contiguous())
    actual = run(keys, scales)
    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = run(keys, scales)
        graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
