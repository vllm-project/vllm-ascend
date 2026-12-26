# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.ops.triton.qwen4_exp.shared_gate import install_shared_gate


@pytest.mark.parametrize(
    "producer,idle,graph,width,expected",
    [
        (True, False, False, 1, True),
        (True, False, False, 4, False),
        (False, False, False, 1, False),
        (True, True, False, 1, False),
        (True, False, True, 1, False),
    ],
)
@pytest.mark.parametrize("mixed", [False, True])
def test_c8_suffix(monkeypatch, producer, idle, graph, width, expected, mixed):
    builder = object.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = object.__new__(qsa.QSAInt8C8Spec)
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=SimpleNamespace(is_kv_producer=producer, is_kv_consumer=not producer),
    )
    starts = torch.tensor([0, width, 128] if mixed else [0, width], dtype=torch.int32)
    phases = torch.tensor([False, True] if mixed else [False])
    common = SimpleNamespace(
        num_reqs=len(phases),
        num_actual_tokens=int(starts[-1]),
        query_start_loc_cpu=starts,
        query_start_loc=starts,
        is_prefilling=phases.clone(),
        seq_lens_cpu_upper_bound=torch.tensor([257, 4095][: len(phases)]),
    )
    meta = SimpleNamespace(num_actual_tokens=common.num_actual_tokens, block_table=torch.zeros(len(phases), 32))
    monkeypatch.setattr(qsa, "_qsa_cp_layout", lambda *args: (False, None, False))
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder, "build", lambda *args: meta)
    with qsa.qsa_metadata_build_scope(full_graph=graph):
        plan = builder.build(0, common, is_runtime_idle_dp=idle).qsa_request_plan
    assert torch.equal(common.is_prefilling, phases)
    assert (plan is not None and plan.requests[0].is_prefill) == expected
    if producer and mixed:
        assert plan.requests[1].is_prefill


@pytest.mark.parametrize(
    "width,out,bias,dtype,enabled",
    [
        (2048, 1, False, torch.bfloat16, True),
        (2031, 1, False, torch.bfloat16, True),
        (4097, 1, False, torch.bfloat16, True),
        (5, 1, True, torch.bfloat16, False),
        (5, 2, False, torch.bfloat16, False),
        (5, 1, False, torch.float32, False),
    ],
)
def test_gate(width, out, bias, dtype, enabled):
    gate = torch.nn.Linear(width, out, bias=bias, dtype=dtype)
    x = torch.ones((2, width), dtype=dtype)
    ref = gate(x)
    install_shared_gate(gate)
    install_shared_gate(gate)
    assert hasattr(gate, "_original_gate_forward") == enabled
    assert torch.equal(gate(x), ref)
