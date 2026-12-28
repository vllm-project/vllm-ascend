# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise Punica and the KeyPool dispatcher across prefill and decode on one NPU."""
# ruff: noqa: E402

from types import SimpleNamespace

import pytest
import torch
from torch import nn

torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("GLM LoRA projection acceptance requires a real NPU", allow_module_level=True)

import cann_ops_transformer  # noqa: F401
from vllm.config import LoRAConfig
from vllm.lora.layers import LoRAMapping, MergedColumnParallelLinearWithLoRA, ReplicatedLinearWithLoRA

from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.ops.cann_keypool import gather_retained_hidden, prepare_keypool_state
from vllm_ascend.ops.keypool import build_keypool_op
from vllm_ascend.ops.triton.glm5_next_cann_keypool import fused_keypool_and_write_caches, write_keypool_caches
from vllm_ascend.utils import enable_custom_op


@pytest.fixture(scope="module", autouse=True)
def initialize_npu_operators():
    torch.npu.set_device(0)
    enable_custom_op()


@torch.inference_mode()
def _keypool_step_metadata(start, count, device, capacity):
    pool, stop = 4, start + count
    complete = stop // pool - start // pool
    pooled_rows = count // pool + 1
    slots = torch.full((pooled_rows,), -1, dtype=torch.int64, device=device)
    slots[:complete] = torch.arange(start // pool, stop // pool, device=device)
    positions = torch.arange(start, stop, device=device)
    metadata = SimpleNamespace(
        pcp_hidden_restore_indices=None,
        slot_mapping=torch.where((positions + 1) % pool == 0, positions // pool, -1),
        compress_ratio=pool,
        cum_query_lens=torch.tensor([count], dtype=torch.int64, device=device),
        raw_seq_lens=torch.tensor([stop], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, count], dtype=torch.int32, device=device),
        start_pos=torch.tensor([start], dtype=torch.int32, device=device),
        keypool_start_offsets=torch.tensor([start % pool], dtype=torch.int32, device=device),
        pooled_slot_mapping=slots,
        keypool_state_table=torch.tensor([[1, 2]], dtype=torch.int32, device=device),
    )
    offsets = torch.arange(pool, device=device)
    writes = torch.where(offsets < stop % pool, (stop - stop % pool + offsets) % capacity, -1)[None]
    sources = ((1 + int(start % pool + count >= pool)) * pool + offsets)[None]
    inputs = SimpleNamespace(
        history_indices=((start - start % pool + offsets) % capacity)[None],
        write_indices=writes,
        state_indices=sources,
        retained_indices=None,
        page_rows=capacity,
    )
    return metadata, SimpleNamespace(decode_query_bound=int(count == 1), cann_inputs=inputs)


@pytest.mark.parametrize(
    "cache_dtype",
    [
        torch.bfloat16,
        pytest.param(
            torch.float8_e4m3fn,
            marks=pytest.mark.skipif(
                get_ascend_device_type() != AscendDeviceType.A5, reason="FP8 LI cache requires Ascend 950"
            ),
        ),
        torch.int8,
    ],
)
@pytest.mark.parametrize("zero", [False, True])
@torch.inference_mode()
def test_indexer_lora_survives_prefill_decode_pool_boundary(cache_dtype, zero):
    width, chunks = 1024, (3, 1, 4, 1, 3)
    torch.manual_seed(55)
    device, dim, heads, rank = torch.device("npu:0"), 128, 32, 8
    total = sum(chunks)
    config = LoRAConfig(max_loras=1, max_lora_rank=rank, lora_dtype=torch.bfloat16)
    punica = PunicaWrapperNPU(total, 1, device, lora_config=config)
    x = torch.randn(total, width, device=device, dtype=torch.bfloat16) * 0.1
    weight = torch.randn(dim + heads, width, device=device, dtype=torch.bfloat16) * 0.1
    aa = tuple(torch.randn(1, 1, rank, width, device=device, dtype=torch.bfloat16) * 0.1 for _ in range(2))
    bb = tuple(torch.randn(1, 1, size, rank, device=device, dtype=torch.bfloat16) * 0.1 for size in (dim, heads))
    if zero:
        for value in bb:
            value.zero_()
    projection = object.__new__(MergedColumnParallelLinearWithLoRA)
    nn.Module.__init__(projection)
    projection.base_layer = nn.Linear(width, dim + heads, bias=False, device=device, dtype=torch.bfloat16)
    projection.base_layer.weight.data.copy_(weight)
    projection.punica_wrapper = punica
    projection.lora_a_stacked, projection.lora_b_stacked = aa, bb
    projection.output_slices = (dim, heads)
    norm = nn.LayerNorm(dim, device=device, dtype=torch.float32)
    blocks = total // 4 + 1
    cache = torch.full((1, blocks, 1, dim), 7, dtype=cache_dtype, device=device)
    scale = (
        None
        if cache_dtype == torch.bfloat16
        else torch.full(
            (1, blocks, 1, 1),
            -7,
            device=device,
            dtype=torch.float32 if cache_dtype == torch.float8_e4m3fn else torch.float16,
        )
    )
    tail = torch.zeros(1, 4, 2 * dim, device=device, dtype=torch.float32)
    native_cache, native_tail = cache.clone(), tail.clone()
    native_scale = scale.clone() if scale is not None else None
    compress_gate = torch.randn(dim, width, device=device, dtype=torch.bfloat16) * 0.1
    owner = SimpleNamespace(wk_weights_proj=projection, head_dim=dim, n_head=heads, _lora_key=True, _lora_head=True)
    op = build_keypool_op(
        cache_dtype=cache_dtype,
        offload_config=None,
        head_dim=dim,
        pool_size=4,
        wk_weights_proj=projection,
        compress_gate=compress_gate,
        compress_ape=torch.zeros(4, dim, device=device),
        k_norm=norm,
    )
    op.bind_ops(
        fused_keypool_and_write_caches=fused_keypool_and_write_caches,
        prepare_keypool_state=prepare_keypool_state,
        key_pool=torch.ops.cann_ops_transformer.key_pool,
        gather_retained_hidden=gather_retained_hidden,
        write_keypool_caches=write_keypool_caches,
    )
    op.process_weights_after_loading()
    start = 0
    head_deltas = []
    for count in chunks:
        stop = start + count
        punica.update_metadata(LoRAMapping((1,) * count, (1,), is_prefill=count > 1), [1], 2, 128)
        metadata, tail_metadata = _keypool_step_metadata(start, count, device, 4)
        batch = x[start:stop]
        dk, dw = Glm5NextKPoolIndexerBackend._lora_deltas(owner, batch, True)
        head_deltas.append(dw.cpu().double())
        op.update_caches(batch, cache, tail, scale, metadata, metadata, tail_metadata, key_delta=dk)
        if zero:
            op.update_caches(batch, native_cache, native_tail, native_scale, metadata, metadata, tail_metadata)
            torch.testing.assert_close(cache.float(), native_cache.float(), atol=0, rtol=0)
            torch.testing.assert_close(tail, native_tail, atol=0, rtol=0)
            if scale is not None:
                torch.testing.assert_close(scale, native_scale, atol=0, rtol=0)
        start = stop

    x_cpu = x.cpu().double()

    def reference(i):
        return ((x_cpu @ aa[i][0, 0].cpu().double().T) @ bb[i][0, 0].cpu().double().T).bfloat16()

    torch.testing.assert_close(torch.cat(head_deltas), reference(1).double(), atol=5e-4, rtol=3e-2)
    base = (x_cpu @ weight[:dim].cpu().double().T).bfloat16()
    keys = torch.nn.functional.layer_norm((base + reference(0)).double(), (dim,), eps=norm.eps)
    scores = (x_cpu @ compress_gate.cpu().double().T).bfloat16().double().view(-1, 4, dim)
    expected = (scores.softmax(1).bfloat16().double() * keys.view(-1, 4, dim)).sum(1).bfloat16().double()
    actual = cache[0, : total // 4, 0].cpu().double()
    # Include one quantization step in addition to the BF16 pooling tolerance.
    tolerance = torch.full_like(expected, 2**-6)
    if scale is not None:
        descale = scale[0, : total // 4, 0].cpu().double()
        actual *= descale
        tolerance += descale if cache_dtype == torch.int8 else expected.abs() * 0.125
    assert ((actual - expected).abs() <= tolerance + expected.abs() * 2**-6).all()
    assert torch.equal(cache[0, total // 4 :].cpu().float(), torch.full((1, 1, dim), 7.0))


@torch.inference_mode()
def test_sharded_query_uses_second_requests_adapter():
    torch.manual_seed(5321)
    device, dtype = torch.device("npu:0"), torch.bfloat16
    config = LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=dtype)
    punica = PunicaWrapperNPU(5, 2, device, lora_config=config)
    punica.update_metadata(LoRAMapping((1, 1, 2, 2, 2), (1, 2), is_prefill=True), [1, 2], 3, 128)
    projection = object.__new__(ReplicatedLinearWithLoRA)
    nn.Module.__init__(projection)
    projection.punica_wrapper = punica
    a = torch.randn(2, 1, 8, 64, device=device, dtype=dtype) * 0.1
    b = torch.randn(2, 1, 128, 8, device=device, dtype=dtype) * 0.1
    projection.lora_a_stacked, projection.lora_b_stacked = (a,), (b,)
    x = torch.randn(5, 64, device=device, dtype=dtype) * 0.1
    projection.base_layer = lambda rows: (rows.new_zeros((len(rows), 128)), None)
    owner = SimpleNamespace(wq_b=projection)
    result = Glm5NextKPoolIndexerBackend._project_queries(owner, x, 2, 5)
    expected = x[2:].cpu().double() @ a[1, 0].cpu().double().T @ b[1, 0].cpu().double().T
    torch.testing.assert_close(result.cpu().double(), expected, atol=5e-4, rtol=3e-2)
