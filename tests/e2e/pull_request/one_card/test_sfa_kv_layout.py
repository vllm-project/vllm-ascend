# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C8 and unquantized KV writes preserve other layers and blocks in BL storage."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, _commit_fused_sfa_cache, _prepare_fused_sfa_cache
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import enable_custom_op
from vllm_ascend.worker.v2.attn_utils import _reshape_block_outermost_sfa_cache


@pytest.mark.parametrize("rope_bytes", [0, 128], ids=["nope", "rope"])
def test_packed_main_kv_store_into_cross_layer_block(rope_bytes):
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    init_device_properties_triton()
    blocks, layers, tokens, width = 3, 2, 128, 528 + rope_bytes
    raw = torch.full((blocks, layers, tokens, 1, width), 37, dtype=torch.int8, device="npu")
    cache = raw[:, 1]
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.pcp_enabled = False
    impl.sfa_qsfa_packed_kv_head_dim = width
    slots = torch.tensor([1, 128, 383, -1], dtype=torch.int64, device="npu")
    values = torch.arange(4 * width, dtype=torch.int32).reshape(4, 1, width).to(torch.int8)
    components = tuple(part.contiguous().to("npu") for part in values.split((512, rope_bytes, 16), dim=-1))
    # Method arguments are RoPE, NoPE, scales; its packed byte order is
    # [NoPE | RoPE | scales], with zero RoPE width for this NoPE model.
    impl._store_packed_kv_cache(components[1], components[0], components[2], (cache,), slots, None)
    expected = torch.full(raw.shape, 37, dtype=torch.int8)
    cpu_values = values
    for row, slot in enumerate([1, 128, 383]):
        expected[slot // tokens, 1, slot % tokens].copy_(cpu_values[row])
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rope_dim", [0, 64], ids=["nope", "rope"])
@torch.inference_mode()
def test_unquantized_main_kv_store_into_cross_layer_block(dtype, rope_dim):
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    init_device_properties_triton()
    blocks, layers, tokens, latent = 3, 2, 128, 512
    raw = torch.full((blocks, layers, tokens, 1, latent + rope_dim), 37, dtype=dtype, device="npu")
    components = [raw[:, 1, ..., :latent]]
    if rope_dim:
        components.append(raw[:, 1, ..., latent:])
    baseline = []
    for width in (latent, rope_dim):
        if not width:
            continue
        baseline.append(torch.full((blocks, tokens, 1, width), 37, dtype=dtype, device="npu"))
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.num_kv_heads = 1
    impl.kv_lora_rank = latent
    impl.qk_rope_head_dim = rope_dim
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_hif8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.kv_a_layernorm = torch.nn.Identity()
    impl.kv_a_layernorm.weight = torch.nn.Parameter(torch.ones(latent, dtype=dtype, device="npu"))
    impl.kv_a_layernorm.variance_epsilon = 1e-6
    values = torch.randn(3, latent + rope_dim, dtype=dtype).to("npu")
    slots = torch.tensor([1, 128, 383], dtype=torch.int64, device="npu")
    cos = torch.ones((3, 1, 1, rope_dim), dtype=dtype, device="npu") if rope_dim else None
    sin = torch.zeros_like(cos) if cos is not None else None
    impl._exec_kv_local(values, cos, sin, tuple(baseline), slots, SimpleNamespace())
    impl._exec_kv_local(values, cos, sin, tuple(components), slots, SimpleNamespace())
    expected = torch.full(raw.shape, 37, dtype=dtype)
    expected[:, 1] = torch.cat([part.cpu() for part in baseline], dim=-1)
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("quantized", [False, True], ids=["bf16-indexer", "c8-indexer"])
def test_indexer_store_into_cross_layer_block(quantized):
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    init_device_properties_triton()
    spec = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8 if quantized else torch.bfloat16,
        scale_dim=int(quantized),
        scale_dtype=torch.float16,
        cache_sparse_li_c8=quantized,
    )
    blocks, layers, tokens = 3, 2, 128
    raw = torch.full((blocks, layers, spec.page_size_bytes), 37, dtype=torch.int8, device="npu")
    caches = _reshape_block_outermost_sfa_cache(raw[:, 1], spec, tokens, "indexer")
    impl = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    impl.k_cache = SimpleNamespace(kv_cache=caches)
    impl.enable_sparse_li_c8 = quantized
    impl.enable_sparse_li_c4 = False
    values = torch.arange(3 * spec.head_size).reshape(3, spec.head_size).to(spec.dtype)
    scales = torch.arange(1, 4, dtype=torch.float16).reshape(3, 1) if quantized else None
    indices = torch.tensor([[0, 1], [1, 0], [2, 127]], dtype=torch.int64, device="npu")
    slots = torch.tensor([1, 128, 383], dtype=torch.int64, device="npu")
    impl.write_cache(values.to("npu"), scales.to("npu") if scales is not None else None, slots, indices)
    expected = torch.full(raw.shape, 37, dtype=torch.int8).flatten()
    row_bytes = spec.head_size * values.element_size()
    for row, slot in enumerate([1, 128, 383]):
        page_start = (slot // tokens * layers + 1) * spec.page_size_bytes
        key_start = page_start + slot % tokens * row_bytes
        expected[key_start : key_start + row_bytes] = values[row].view(torch.int8)
        if scales is not None:
            scale_start = page_start + tokens * row_bytes + slot % tokens * scales.element_size()
            expected[scale_start : scale_start + scales.element_size()] = scales[row].view(torch.int8)
    torch.testing.assert_close(raw.cpu().flatten(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_row_packed_main_sparse_attention_matches_dense_components(dtype):
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    enable_custom_op()
    torch.manual_seed(928)
    tokens, latent, rope_dim, heads = 128, 512, 64, 64
    packed = torch.randn(2, 2, tokens, 1, latent + rope_dim, dtype=dtype).to("npu")
    nope, rope = packed[:, 1, ..., :latent], packed[:, 1, ..., latent:]
    query = torch.randn(1, heads, latent, dtype=dtype).to("npu")
    query_rope = torch.randn(1, heads, rope_dim, dtype=dtype).to("npu")
    kwargs = dict(
        query=query,
        query_rope=query_rope,
        sparse_indices=torch.arange(2 * tokens, dtype=torch.int32, device="npu").reshape(1, 1, -1),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device="npu"),
        actual_seq_lengths_query=torch.tensor([1], dtype=torch.int32, device="npu"),
        actual_seq_lengths_kv=torch.tensor([2 * tokens], dtype=torch.int32, device="npu"),
        scale_value=1 / 24,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=False,
    )
    dense_nope, dense_rope = nope.contiguous(), rope.contiguous()
    expected = torch.ops._C_ascend.npu_sparse_flash_attention(
        key=dense_nope, value=dense_nope, key_rope=dense_rope, **kwargs
    )[0]
    actual = torch.ops._C_ascend.npu_sparse_flash_attention(key=nope, value=nope, key_rope=rope, **kwargs)[0]
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.01, atol=0.03)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_sfa_staged_write_preserves_token_packed_pages(dtype):
    init_device_properties_triton()
    raw = torch.full((4, 2, 128, 1, 576), -37, dtype=dtype, device="npu")
    caches = (raw[:, 1, ..., :512], raw[:, 1, ..., 512:])
    count = 129
    slots = torch.arange(count, dtype=torch.int64, device="npu") + 129
    slots[-1] = -1
    staged, indices = _prepare_fused_sfa_cache(caches, slots, count)
    assert staged is not caches and staged[0].shape[0] == 2
    torch.testing.assert_close(indices.cpu(), torch.arange(count))
    expected = torch.full(raw.shape, -37, dtype=dtype)
    for component, scratch in enumerate(staged):
        values = torch.arange(count * scratch.shape[-1]).reshape(count, -1).to(dtype)
        scratch.view(-1, scratch.shape[-1])[:count].copy_(values.to("npu"))
        for row, slot in enumerate(slots.cpu().tolist()):
            if slot >= 0:
                target = expected[slot // 128, 1, slot % 128, 0]
                (target[:512] if component == 0 else target[512:]).copy_(values[row])
    _commit_fused_sfa_cache(caches, staged, slots, count)
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)
