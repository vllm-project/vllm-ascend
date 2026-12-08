import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_qwen3vl.py"


def test_qwen3_loader_finalization_refreshes_fusion_state():
    class DenseAttention(torch.nn.Module):
        pass

    class MoeAttention(torch.nn.Module):
        pass

    class Norm(torch.nn.Module):
        def process_weights_after_loading(self):
            self.bias_loaded = True

    prepared_state = object()

    def prepare(attention):
        assert attention.q_norm.bias_loaded
        return prepared_state if attention.qk_norm else None

    hook_name = "_prepare_qknorm_rope_after_loading"
    source = ast.parse(PATCH_PATH.read_text(encoding="utf-8"))
    hook_code: list[ast.stmt] = [
        node
        for node in source.body
        if (isinstance(node, ast.FunctionDef) and node.name == hook_name)
        or (isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id == hook_name)
    ]
    prepare_mock = Mock(side_effect=prepare)
    namespace = {
        "Qwen3Attention": DenseAttention,
        "Qwen3MoeAttention": MoeAttention,
        "prepare_qknorm_rope_fusion": prepare_mock,
    }
    exec(compile(ast.Module(body=hook_code, type_ignores=[]), str(PATCH_PATH), "exec"), namespace)

    model = torch.nn.ModuleList([DenseAttention(), MoeAttention(), torch.nn.Identity()])
    for attention in model[:2]:
        attention.q_norm = Norm()
        attention.qk_norm = True
    finalize_model_weights(model)

    for attention in model[:2]:
        assert attention._qknorm_rope_fusion_state is prepared_state
        attention.qk_norm = False
    finalize_model_weights(model)

    for attention in model[:2]:
        assert attention._qknorm_rope_fusion_state is None
    assert not hasattr(model[2], "_qknorm_rope_fusion_state")
    assert prepare_mock.call_count == 4


def _load_qwen3_forward(helper, mrope_type=None):
    source = ast.parse(PATCH_PATH.read_text(encoding="utf-8"))
    forward = next(
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward_with_split_qkv_rmsnorm_mrope"
    )
    namespace = {
        "torch": torch,
        "AscendMRotaryEmbedding": mrope_type or type("MRoPE", (), {}),
        "maybe_fused_qknorm_rope": helper,
    }
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(PATCH_PATH), "exec"), namespace)
    return namespace[forward.name]


@pytest.mark.parametrize("prepared, use_fusion", [(True, True), (True, False), (False, False)])
def test_qwen3_attention_explicit_qknorm_rope_and_fallback(prepared, use_fusion):
    qkv = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)
    q, k, v = qkv.split((8, 4, 4), dim=-1)
    positions = torch.arange(2)
    q_norm = Mock(side_effect=lambda x: x)
    k_norm = Mock(side_effect=lambda x: x)
    rotary = Mock(side_effect=lambda positions, query, key: (query, key))
    helper = Mock(return_value=(q, k, v) if use_fusion else None)
    prepared_state = object()
    attention = SimpleNamespace(
        qkv_proj=Mock(return_value=(qkv, None)),
        q_norm=q_norm,
        k_norm=k_norm,
        rotary_emb=rotary,
        q_size=8,
        kv_size=4,
        head_dim=4,
        attn=Mock(side_effect=lambda query, key, value: query),
        o_proj=Mock(side_effect=lambda output: (output, None)),
    )
    if prepared:
        attention._qknorm_rope_fusion_state = prepared_state

    output = _load_qwen3_forward(helper)(attention, positions, torch.empty(2, 8))

    torch.testing.assert_close(output, q)
    if prepared:
        helper.assert_called_once_with(qkv, positions, q_norm, k_norm, rotary, 8, 4, 4, prepared_state)
    else:
        helper.assert_not_called()
    if use_fusion:
        q_norm.assert_not_called()
        k_norm.assert_not_called()
        rotary.assert_not_called()
    else:
        q_norm.assert_called_once()
        k_norm.assert_called_once()
        rotary.assert_called_once()


@pytest.mark.parametrize("use_mrope", [False, True])
def test_qwen3_attention_skips_qk_norm_when_disabled(use_mrope):
    qkv = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)
    q, k, v = qkv.split((8, 4, 4), dim=-1)
    positions = torch.arange(2)
    helper = Mock()

    class MRoPE(Mock):
        pass

    rotary_type = MRoPE if use_mrope else Mock
    rotary = rotary_type(return_value=(q + 1, k + 1))
    attention = SimpleNamespace(
        qkv_proj=Mock(return_value=(qkv, None)),
        qk_norm=False,
        rotary_emb=rotary,
        q_size=8,
        kv_size=4,
        head_dim=4,
        attn=Mock(side_effect=lambda query, key, value: query),
        o_proj=Mock(side_effect=lambda output: (output, None)),
    )

    output = _load_qwen3_forward(helper, MRoPE)(attention, positions, torch.empty(2, 8))

    helper.assert_not_called()
    rotary.assert_called_once()
    rotary_positions, rotary_q, rotary_k = rotary.call_args.args
    assert rotary_positions is positions
    torch.testing.assert_close(rotary_q, q)
    torch.testing.assert_close(rotary_k, k)
    torch.testing.assert_close(attention.attn.call_args.args[2], v)
    torch.testing.assert_close(output, q + 1)
