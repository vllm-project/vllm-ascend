#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
import gc

import pytest
import torch
import torch_npu
from vllm.utils.network_utils import get_open_port

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import scale_from_float_to_int64
from vllm_ascend.utils import enable_custom_op

DIRECT_MODES = [
    (torch.bfloat16, "per_tensor_quant_asymm"),
    (torch.float16, "per_tensor_quant_asymm"),
    (torch.bfloat16, "per_token_quant_symm"),
]


@pytest.fixture(scope="module")
def mapped_offload():
    from memfabric_hybrid import offload  # type: ignore[import-untyped]

    assert enable_custom_op()
    cfg = offload.OffloadConfig()
    cfg.store_url = f"tcp://127.0.0.1:{get_open_port()}"
    cfg.device_id = torch.npu.current_device()
    cfg.reserve_size = 1 << 30
    cfg.alloc_size = 1 << 30
    cfg.world_size = 1
    cfg.rank_id = 0
    cfg.scene = offload.Scene.SHARED
    assert offload.initialize(cfg) == 0
    try:
        yield offload
    finally:
        torch.npu.synchronize()
        gc.collect()
        offload.uninitialize()


def _build_mlapo_direct_case(dtype: torch.dtype, quant_mode: str):
    assert enable_custom_op()
    torch.manual_seed(0)
    num_tokens = 6
    num_heads = 2
    hidden_size = 7168
    q_lora_rank = 1536
    kv_lora_rank = 512
    rope_dim = 64
    nope_dim = 128
    block_size = 128

    qkv_width = q_lora_rank + kv_lora_rank + rope_dim
    q_width = num_heads * (nope_dim + rope_dim)
    hidden = torch.randn(num_tokens, hidden_size, dtype=dtype, device="npu") * 0.1
    wqkv_raw = torch.randint(-3, 4, (1, hidden_size // 32, qkv_width, 32), dtype=torch.int8, device="npu")
    wq_raw = torch.randint(-3, 4, (1, q_lora_rank // 32, q_width, 32), dtype=torch.int8, device="npu")
    wqkv = torch_npu.npu_format_cast(wqkv_raw.contiguous(), 29)
    wq = torch_npu.npu_format_cast(wq_raw.contiguous(), 29)
    descale0 = torch.full((qkv_width,), 0.005, dtype=torch.float32, device="npu")
    descale1 = torch.full((q_width,), 0.005, dtype=torch.float32, device="npu")
    if dtype == torch.float16:
        descale0 = scale_from_float_to_int64(descale0)
        descale1 = scale_from_float_to_int64(descale1)

    cos = torch.rand(num_tokens, rope_dim, dtype=dtype, device="npu")
    sin = torch.rand_like(cos)
    gamma1 = torch.ones(q_lora_rank, dtype=dtype, device="npu")
    beta1 = torch.full((q_lora_rank,), 0.1, dtype=dtype, device="npu")
    gamma2 = torch.ones(kv_lora_rank, dtype=dtype, device="npu")
    wuk = torch.randn(num_heads, nope_dim, kv_lora_rank, dtype=dtype, device="npu") * 0.01
    inputs = (
        hidden,
        wqkv,
        descale0,
        gamma1,
        beta1,
        wq,
        descale1,
        gamma2,
        cos,
        sin,
        wuk,
    )
    quant = {
        "quant_scale0": torch.full((1,), 0.25, dtype=dtype, device="npu"),
        "quant_offset0": torch.ones(1, dtype=torch.int8, device="npu"),
        "bias0": torch.ones(qkv_width, dtype=torch.int32, device="npu"),
        "quant_scale1": torch.full((1,), 0.25, dtype=dtype, device="npu"),
        "quant_offset1": torch.ones(1, dtype=torch.int8, device="npu"),
        "bias1": torch.ones(q_width, dtype=torch.int32, device="npu"),
        "ctkv_scale": torch.ones(1, dtype=dtype, device="npu"),
        "q_nope_scale": torch.ones(num_heads, dtype=dtype, device="npu"),
        "quant_mode": quant_mode,
    }
    q_out0 = torch.full((num_tokens, num_heads, kv_lora_rank), float("nan"), dtype=dtype, device="npu")
    q_out1 = torch.full((num_tokens, num_heads, rope_dim), float("nan"), dtype=dtype, device="npu")
    inner_out = torch.full((num_tokens, q_lora_rank), float("nan"), dtype=dtype, device="npu")
    kv_cache = torch.full((1, block_size, kv_lora_rank), float("nan"), dtype=dtype, device="npu")
    rope_cache = torch.full((1, block_size, rope_dim), float("nan"), dtype=dtype, device="npu")
    torch.ops._C_ascend.mla_preprocess(
        *inputs,
        kv_cache,
        rope_cache,
        torch.arange(num_tokens, dtype=torch.int32, device="npu"),
        **quant,
        cache_mode="krope_ctkv",
        enable_inner_out=True,
        q_out0=q_out0,
        q_out1=q_out1,
        inner_out=inner_out,
        kv_cache_out0=kv_cache,
        kv_cache_out1=rope_cache,
    )
    reference = (
        q_out0.cpu(),
        q_out1.cpu(),
        inner_out.cpu(),
        kv_cache[0, :num_tokens].cpu(),
        rope_cache[0, :num_tokens].cpu(),
    )
    return inputs, quant, reference, wqkv_raw, (num_tokens, hidden_size, kv_lora_rank, rope_dim, block_size)


def _make_direct_outputs(
    reference: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_out0, q_out1, inner_out, current_k, current_rope = reference
    return (
        torch.full_like(q_out0, float("nan"), device="npu"),
        torch.full_like(q_out1, float("nan"), device="npu"),
        torch.full_like(inner_out, float("nan"), device="npu"),
        torch.full_like(current_k, float("nan"), device="npu"),
        torch.full_like(current_rope, float("nan"), device="npu"),
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="MLA preprocess is registered only in A2/A3 builds",
)
@pytest.mark.parametrize("dtype,quant_mode", DIRECT_MODES)
@torch.inference_mode()
def test_mlapo_direct_matches_original_outputs(dtype, quant_mode, monkeypatch):
    monkeypatch.setattr(torch.npu.config, "allow_internal_format", True)
    inputs, quant, reference, wqkv_raw, dimensions = _build_mlapo_direct_case(dtype, quant_mode)
    num_tokens, hidden_size, kv_lora_rank, rope_dim, _ = dimensions
    outputs = _make_direct_outputs(reference)
    q_out0, q_out1, inner_out, current_k, current_rope = outputs

    # Disabled writeback (capacity=0) must ignore non-int32 writeback_slots.
    torch.ops._C_ascend.mla_preprocess_with_kv_offload(
        *inputs,
        **quant,
        q_out0=q_out0,
        q_out1=q_out1,
        inner_out=inner_out,
        current_k=current_k,
        current_rope=current_rope,
        writeback_slots=torch.zeros(num_tokens, dtype=torch.int64, device="npu"),
    )
    torch.npu.synchronize()

    for actual, expected in zip(outputs, reference):
        assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
        assert torch.isfinite(expected).all()

    if dtype == torch.float16:
        # Independently verify the FP16 inner_out RMSNorm path in PyTorch so
        # shared paged/Direct FP16 kernel changes cannot mask a numerical bug.
        hidden = inputs[0].cpu()
        gamma1 = inputs[3].cpu().float()
        beta1 = inputs[4].cpu().float()
        wqkv_nd = wqkv_raw[0].cpu().permute(1, 0, 2).reshape(-1, hidden_size)
        q_hidden = torch.round((hidden.float() * 4.0 + 1.0).to(torch.float16).float()).clamp(-128, 127).to(torch.int32)
        q_weight = wqkv_nd[kv_lora_rank + rope_dim :].to(torch.int32)
        q_accum = q_hidden @ q_weight.t() + 1
        q_part = (q_accum.float() * 0.005).to(torch.float16).float()
        rms = torch.sqrt(q_part.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        expected_inner = (q_part / rms * gamma1 + beta1).to(torch.float16)
        torch.testing.assert_close(inner_out.cpu(), expected_inner, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Exercises A3 mapped CPU writeback")
@pytest.mark.parametrize("dtype,quant_mode", DIRECT_MODES)
@torch.inference_mode()
def test_mlapo_direct_replays_mapped_cpu_writeback(dtype, quant_mode, mapped_offload, monkeypatch):
    monkeypatch.setattr(torch.npu.config, "allow_internal_format", True)
    inputs, quant, reference, _, dimensions = _build_mlapo_direct_case(dtype, quant_mode)
    _, _, kv_lora_rank, rope_dim, block_size = dimensions
    outputs = _make_direct_outputs(reference)
    q_out0, q_out1, inner_out, current_k, current_rope = outputs
    k_pool = mapped_offload.empty([block_size, kv_lora_rank], dtype=dtype, pin_memory=True)
    rope_pool = mapped_offload.empty([block_size, rope_dim], dtype=dtype, pin_memory=True)
    pools = (k_pool, rope_pool)
    slots = torch.tensor([1, 4, -1, 7, 10, block_size], dtype=torch.int32, device="npu")

    graph = UpdatableGraph()
    for pool in pools:
        pool.fill_(-17)
    with torch.npu.graph(graph, capture_error_mode="global"):
        torch.ops._C_ascend.mla_preprocess_with_kv_offload(
            *inputs,
            **quant,
            q_out0=q_out0,
            q_out1=q_out1,
            inner_out=inner_out,
            current_k=current_k,
            current_rope=current_rope,
            writeback_slots=slots,
            writeback_k_base=k_pool.data_ptr(),
            writeback_rope_base=rope_pool.data_ptr(),
            writeback_capacity=block_size,
        )

    torch.npu.synchronize()
    slot_ids = [2, 5, -1, 8, 11, block_size]
    slots.copy_(torch.tensor(slot_ids, dtype=torch.int32, device="npu"))
    for pool in pools:
        pool.fill_(-17)
    for output in outputs:
        output.fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()

    for actual, expected in zip(outputs, reference):
        assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
    for pool, current in zip(pools, reference[3:]):
        expected_pool = torch.full_like(pool, -17)
        for row, slot in enumerate(slot_ids):
            if 0 <= slot < block_size:
                expected_pool[slot] = current[row]
        assert torch.equal(pool.view(torch.int16), expected_pool.view(torch.int16))
