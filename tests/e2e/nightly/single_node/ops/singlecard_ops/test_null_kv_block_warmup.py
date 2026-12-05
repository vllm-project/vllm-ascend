# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.config import CUDAGraphMode

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.utils import AscendV2KVBlockZeroer
from vllm_ascend.worker.worker import NPUWorker

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import SlidingWindowSpec
else:
    from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec


@dataclass
class _Group:
    kv_cache_spec: object
    layer_names: list[str]
    kv_cache_group_id: int = 0
    kernel_block_stride: int = 0


@pytest.mark.parametrize("enforce_eager", [False, True])
@pytest.mark.parametrize("seq_len", [16016, 16391])
@torch.inference_mode()
def test_startup_restores_null_page_before_paged_swa(seq_len, enforce_eager):
    device = torch.device("npu:0")
    torch.manual_seed(1)
    key = torch.randn(18, 2, 128, 256, dtype=torch.bfloat16, device=device)
    value = torch.randn_like(key)
    query = torch.randn(7, 16, 256, dtype=torch.bfloat16, device=device)
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).to(device)
    table = torch.zeros(1, (seq_len + 127) // 128, dtype=torch.int32, device=device)
    table[0, -17:] = torch.arange(1, 18, dtype=torch.int32, device=device)

    def attention():
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query=query,
            key=key,
            value=value,
            atten_mask=mask,
            block_table=table,
            input_layout="TND",
            block_size=128,
            actual_seq_lengths=[7],
            actual_seq_lengths_kv=[seq_len],
            num_key_value_heads=2,
            num_heads=16,
            scale=256**-0.5,
            sparse_mode=4,
            pre_tokens=2048,
            next_tokens=0,
        )
        return result

    key[0].zero_()
    value[0].zero_()
    expected = attention().clone()
    valid_key, valid_value = key[1:].clone(), value[1:].clone()
    spec = SlidingWindowSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16, sliding_window=2048)
    zeroer = AscendV2KVBlockZeroer(
        device,
        [_Group(spec, ["draft"])],
        [128],
        {"draft": SimpleNamespace(kv_cache=(key, value))},
        18,
    )

    def poison(*args):
        key[0].fill_(float("nan"))
        value[0].fill_(float("nan"))
        return 0

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=[2],
                cudagraph_mode=CUDAGraphMode.NONE,
                get_compile_ranges=lambda: [],
                compilation_time=0.0,
            ),
        ),
        model_config=SimpleNamespace(enforce_eager=enforce_eager, seed=0),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1),
        model_runner=SimpleNamespace(_dummy_run=poison, capture_model=poison, kv_block_zeroer=zeroer),
    )
    with (
        patch("vllm_ascend.model_executor.warmup.kernel_warmup.kernel_warmup", side_effect=poison),
        patch("vllm_ascend.worker.worker.get_current_hardware_profile") as profile,
        patch("vllm_ascend.worker.worker.get_ascend_config", return_value=SimpleNamespace(enable_cpu_binding=False)),
        patch("vllm_ascend.worker.worker.set_random_seed"),
    ):
        profile.return_value.supports.return_value = False
        NPUWorker.compile_or_warm_up_model(worker)

    assert torch.count_nonzero(key[0]) == 0
    assert torch.count_nonzero(value[0]) == 0
    torch.testing.assert_close(key[1:], valid_key, rtol=0, atol=0)
    torch.testing.assert_close(value[1:], valid_value, rtol=0, atol=0)
    actual = attention()
    assert actual.isfinite().all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
