# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import regex
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend"


def _load_class(path, name, method=None, **scope):
    """Exercise metadata logic without importing NPU kernels."""
    class_node = next(
        node
        for node in ast.parse((SOURCE / path).read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    node: ast.stmt = class_node
    if method is not None:
        node = next(item for item in class_node.body if isinstance(item, ast.FunctionDef) and item.name == method)
        name = method
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(SOURCE / path), "exec"), scope)
    return scope[name]


@pytest.mark.parametrize(
    ("large_head_fia", "eager", "error"),
    [
        (True, True, None),
        (True, False, "requires --enforce-eager"),
        (False, False, None),
        (False, True, None),
    ],
)
def test_diffusion_attention_route_and_phase_mask(large_head_fia, eager, error):
    class GraphMode(Enum):
        NONE = "NONE"
        FULL = "FULL"

    class BaseState:
        def __init__(self, config):
            self.device = torch.device("cpu")
            self.max_num_tokens = 8
            self.max_model_len = 32

    def build_attn_metadata(**kwargs):
        return {"layer": SimpleNamespace(seq_lens=kwargs["seq_lens_np"], diffusion_bnsd_positions=None)}

    state_cls = _load_class(
        "worker/v2/model_states/diffusion_gemma.py",
        "AscendDiffusionGemmaModelState",
        DiffusionGemmaModelState=BaseState,
        CUDAGraphMode=GraphMode,
        AscendAttentionState=SimpleNamespace(ChunkedPrefill=0),
        HardwareCapability=SimpleNamespace(FIA_BNSD_LARGE_HEADS="large_heads"),
        get_current_hardware_profile=lambda: SimpleNamespace(
            supports=lambda cap: large_head_fia and cap == "large_heads"
        ),
        build_attn_metadata=build_attn_metadata,
        torch=torch,
    )
    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=eager))
    if error:
        with pytest.raises(ValueError, match=error):
            state_cls(config)
        return
    state = state_cls(config)
    mode = GraphMode.NONE if eager else GraphMode.FULL
    state.diffusion_states = SimpleNamespace(is_encoder_phase=torch.tensor([False, True]))
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=5,
        num_tokens_after_padding=5,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        idx_mapping=torch.tensor([1, 0]),
        seq_lens=torch.tensor([12, 23]),
        num_scheduled_tokens=np.array([2, 3]),
    )

    first = state.prepare_attn(batch, mode, [], None, [], None)["layer"]
    assert first.diffusion_causal.tolist() == [True, True, False, False, False]
    assert first.seq_lens.tolist() == [12, 23]
    if large_head_fia:
        assert first.diffusion_bnsd_positions is state._token_positions
        assert first.diffusion_bnsd_positions.numel() == state.max_model_len
    else:
        assert first.diffusion_bnsd_positions is None

    state.diffusion_states.is_encoder_phase.logical_not_()
    second = state.prepare_attn(batch, mode, [], None, [], None)["layer"]
    assert second.diffusion_causal.tolist() == [False, False, True, True, True]
    assert first.diffusion_causal.data_ptr() == second.diffusion_causal.data_ptr()
    assert state.attn_metadata["layer"] is second


def test_diffusion_fia_tasks_have_distinct_replay_providers():
    provider = _load_class("attention/attention_v1.py", "FIAParamProvider", dataclass=dataclass, Any=Any)
    causal = provider("layer", None, diffusion_causal=True)
    bidirectional = provider("layer", None, diffusion_causal=False)
    assert len({causal, bidirectional}) == 2

    context = {"layer": SimpleNamespace(actual_seq_lengths_q=[2, 5], seq_lens_list=[12, 23], block_tables=None)}
    assert causal.resolve(context) == bidirectional.resolve(context)


@pytest.mark.parametrize(
    ("offsets", "num_tokens", "seq_lens", "expected_q", "expected_kv"),
    [
        ([0, 64, 128, 192, 192], 256, [80, 96, 112, 0], [64, 128, 192, 256], [80, 96, 112, 0]),
        ([0, 2, 4, 6, 7], 8, [4, 5, 6, 7], [2, 4, 6, 7, 8], [4, 5, 6, 7, 1]),
    ],
)
def test_diffusion_full_replay_pads_fia_without_changing_upstream_offsets(
    offsets, num_tokens, seq_lens, expected_q, expected_kv
):
    class GraphMode(Enum):
        FULL = "FULL"

    def build_attn_metadata(**kwargs):
        return {
            "layer": SimpleNamespace(
                actual_seq_lengths_q=kwargs["query_start_loc_cpu"][1:].tolist(),
                seq_lens_list=kwargs["seq_lens_np"].tolist(),
                block_tables=kwargs["block_tables"][0],
                num_actual_tokens=kwargs["num_actual_tokens"],
            )
        }

    state_cls = _load_class(
        "worker/v2/model_states/diffusion_gemma.py",
        "AscendDiffusionGemmaModelState",
        DiffusionGemmaModelState=object,
        CUDAGraphMode=GraphMode,
        AscendAttentionState=SimpleNamespace(ChunkedPrefill=0),
        build_attn_metadata=build_attn_metadata,
        torch=torch,
    )
    state = state_cls.__new__(state_cls)
    state._use_bnsd = False
    state._token_positions = torch.arange(num_tokens, dtype=torch.int32)
    state._token_causal = torch.empty(num_tokens, dtype=torch.bool)
    state.max_model_len = 1024
    state.diffusion_states = SimpleNamespace(is_encoder_phase=torch.tensor([False, True, False, True]))
    num_actual_tokens = offsets[-1]
    actual_reqs = sum(end > start for start, end in zip(offsets, offsets[1:]))
    batch = SimpleNamespace(
        num_reqs=actual_reqs,
        num_reqs_after_padding=4,
        num_tokens=num_actual_tokens,
        num_tokens_after_padding=num_tokens,
        query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        query_start_loc_np=np.array(offsets, dtype=np.int32),
        idx_mapping=torch.arange(actual_reqs),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        num_scheduled_tokens=np.diff(offsets[: actual_reqs + 1]),
    )
    table = torch.arange(4, dtype=torch.int32).view(4, 1)
    metadata = state.prepare_attn(batch, GraphMode.FULL, [table], None, [], None)
    provider = _load_class("attention/attention_v1.py", "FIAParamProvider", dataclass=dataclass, Any=Any)
    for sliding_window in (None, 1024):
        for causal in (True, False):
            params = provider("layer", sliding_window, diffusion_causal=causal).resolve(metadata)
            assert params["actual_seq_lengths"] == expected_q
            assert params["actual_seq_lengths_kv"] == expected_kv
            replay_table = params["block_table"]
            assert replay_table.shape[0] == len(expected_q)
            assert torch.equal(replay_table[:4], table)
            if len(expected_q) > 4:
                assert replay_table[4].tolist() == [0]
    assert getattr(metadata["layer"], "diffusion_bnsd_positions", None) is None
    assert metadata["layer"].num_actual_tokens == num_actual_tokens
    assert batch.query_start_loc.tolist() == batch.query_start_loc_np.tolist() == offsets


def test_diffusion_causal_fia_window_matches_upstream_boundary():
    mask_params = _load_class(
        "attention/attention_v1.py",
        "AscendAttentionBackendImpl",
        method="_get_fia_mask_params",
        AscendMetadata=object,
        SWA_INT_MAX=2147483647,
        torch=torch,
    )
    impl = SimpleNamespace(sliding_window=1024)
    metadata = SimpleNamespace(causal=True, attn_mask=None, diffusion_causal=torch.tensor([True]))
    _, sparse_mode, left, right = mask_params(impl, metadata, torch.device("cpu"))
    assert (sparse_mode, left, right) == (4, 1023, 0)
    assert 1024 - left == 1
    metadata.diffusion_causal = None
    assert mask_params(impl, metadata, torch.device("cpu"))[2] == 1024


@pytest.mark.parametrize(
    ("architecture", "pcp_size", "lmhead_tp_size", "error"),
    [
        ("DiffusionGemmaForBlockDiffusion", 1, 1, None),
        ("DiffusionGemmaForBlockDiffusion", 2, 1, "Set --prefill-context-parallel-size to 1"),
        ("DiffusionGemmaForBlockDiffusion", 1, 2, "Set finegrained_tp_config.lmhead_tensor_parallel_size to 1"),
        ("Gemma4ForCausalLM", 2, 2, None),
        (None, 2, 2, None),
    ],
)
def test_diffusion_parallel_config_is_validated_at_startup(architecture, pcp_size, lmhead_tp_size, error):
    def get_ascend_config():
        return SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=lmhead_tp_size))

    path = SOURCE / "worker/v2/model_runner.py"
    runner = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner"
    )
    constructor = next(node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    # Stop at the first runtime-dependent assignment after config validation.
    end = next(
        i
        for i, node in enumerate(constructor.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self.sparse_kv_offload_manager"
    )
    code = compile(ast.Module(body=constructor.body[:end], type_ignores=[]), str(path), "exec")
    config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size))
    if architecture is not None:
        config.model_config = SimpleNamespace(architecture=architecture)
    with pytest.raises(ValueError, match=regex.escape(error)) if error else nullcontext():
        exec(code, {"self": SimpleNamespace(), "vllm_config": config, "get_ascend_config": get_ascend_config})


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("window", [None, 3])
def test_diffusion_bnsd_attention_uses_request_pages_and_phase(hnd, window):
    # Two requests, different prefix lengths, and non-contiguous physical pages.
    key = torch.arange(8.0).view(4, 2, 1, 1)
    value = key + 10
    table = torch.tensor([[2, 0], [3, 1]])
    metadata = SimpleNamespace(
        num_actual_tokens=5,
        actual_seq_lengths_q=[2, 2, 5],
        seq_lens_list=[4, 0, 3],
        block_tables=table[[0, 0, 1]],
        diffusion_causal=torch.tensor([True, True, False, False, False]),
        diffusion_bnsd_positions=torch.arange(8, dtype=torch.int32),
    )
    query = torch.arange(10.0).view(5, 2, 1)
    calls = []

    def fia(q, k, v, **kwargs):
        assert kwargs["input_layout"] == "BNSD"
        assert kwargs["num_query_heads"] == 2 and kwargs["num_key_value_heads"] == 1
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        torch.testing.assert_close(v, k + 10)
        calls.append((k.flatten().tolist(), kwargs["atten_mask"].tolist()))
        return q + 1, None

    bnsd = _load_class(
        "attention/attention_v1.py",
        "AscendAttentionBackendImpl",
        "_forward_diffusion_bnsd",
        torch=torch,
        torch_npu=SimpleNamespace(npu_fused_infer_attention_score_v2=fia),
    )
    layer = SimpleNamespace(
        key_cache=key.transpose(1, 2) if hnd else key,
        value_cache=value.transpose(1, 2) if hnd else value,
        use_bnsd_kv_cache=hnd,
        num_heads=2,
        num_kv_heads=1,
        sliding_window=window,
        scale=1.0,
    )
    output = torch.empty_like(query)
    layer._forward_diffusion_bnsd = bnsd.__get__(layer)
    forward = _load_class(
        "attention/attention_v1.py",
        "AscendAttentionBackendImpl",
        "forward_impl",
        AscendMetadata=object,
        attention_transfer_window=nullcontext,
        torch=torch,
    )
    forward(layer, query, key, value, (key, value), metadata, output)
    torch.testing.assert_close(output, query + 1)
    assert calls == [
        ([4, 5, 0, 1], [[False, False, False, True], [window == 3, False, False, False]]),
        ([6, 7, 2], [[False] * 3 for _ in range(3)]),
    ]
