# SPDX-License-Identifier: Apache-2.0

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/gbsa.py"


def load_gbsa(native_dim):
    module = ast.parse(SOURCE.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    namespace = {
        "torch": torch,
        "envs": SimpleNamespace(VLLM_ASCEND_QSA_GBSA_NATIVE_HEAD_DIM=native_dim),
        "prepare_qsa_gbsa_inputs": load_cpu_preparation(),
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("native_dim,head_dim,expected", [(0, 256, False), (128, 128, False), (128, 256, True)])
def test_fallback_is_explicit_and_width_specific(native_dim, head_dim, expected):
    assert load_gbsa(native_dim)["requires_qsa_fia_fallback"](head_dim) is expected


def test_invalid_capability_setting():
    with pytest.raises(ValueError, match="native head dimension"):
        load_gbsa(256)["requires_qsa_fia_fallback"](256)


def test_non128_path_routes_original_selection_and_causal_lengths():
    module = load_gbsa(128)
    calls = []

    def fallback(query, keys, values, compact, visible, table, output):
        calls.append((compact, visible, table))
        output.fill_(7)
        return output

    module["_qsa_gbsa_fia_fallback"] = fallback
    module["generic_block_sparse_attention_metadata"] = lambda *args, **kwargs: pytest.fail(
        "unsupported metadata launch"
    )
    query = torch.randn(2, 4, 256, dtype=torch.bfloat16)
    keys = torch.randn(3, 128, 2, 256, dtype=torch.bfloat16)
    compact = torch.tensor([[0, -1, -1, -1], [1, -1, -1, -1]], dtype=torch.int32)
    table = torch.tensor([[1], [2]], dtype=torch.int32)
    output = torch.empty_like(query)
    result = module["qsa_gbsa_attention"](
        query,
        keys,
        keys,
        compact,
        table,
        torch.tensor([1, 0]),
        torch.tensor([5, 6]),
        torch.tensor([9, 6]),
        output,
    )
    assert result is output
    assert calls[0][0] is compact
    assert calls[0][1].tolist() == [6, 7]
    assert calls[0][2].tolist() == [[2], [1]]
    torch.testing.assert_close(output, torch.full_like(output, 7))


def test_builder_disables_only_affected_full_graphs():
    source = SOURCE.with_name("qsa.py")
    module = ast.parse(source.read_text())
    cls = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AscendQSAMetadataBuilder"
    )
    cls.bases = []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "get_cudagraph_support"]
    namespace = {
        "AttentionCGSupport": SimpleNamespace(NEVER="never"),
        "requires_qsa_fia_fallback": load_gbsa(128)["requires_qsa_fia_fallback"],
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    builder = namespace["AscendQSAMetadataBuilder"]
    builder._cudagraph_support = "uniform"
    assert builder.get_cudagraph_support(None, SimpleNamespace(head_size=256)) == "never"
    assert builder.get_cudagraph_support(None, SimpleNamespace(head_size=128)) == "uniform"


@pytest.mark.parametrize("row_limit,expected_lengths", [(4, [[128, 129], [0, 1]]), (1, [[128], [129], [1]])])
def test_fallback_tiles_live_lengths_and_rejects_full(monkeypatch, row_limit, expected_lengths):
    module = load_gbsa(128)
    calls = []

    def prepare(keys, values, table, length):
        calls.append(("prepare", table.clone(), length))
        return keys, values, table, 128

    def attention(query, key, value, compact, visible, length, output, **kwargs):
        calls.append(("attention", kwargs["kv_lengths"], length))
        output.fill_(1)
        return output

    fia = ModuleType("qsa_compat_test.fia")
    vars(fia).update(
        QSA_FIA_MASK_BUDGET_BYTES=512,
        QSA_FIA_QUERY_TILE=row_limit,
        prepare_qsa_fia_paged_kv=prepare,
        qsa_fia_attention=attention,
    )
    monkeypatch.setitem(sys.modules, fia.__name__, fia)
    context = SimpleNamespace(cudagraph_runtime_mode="none")
    module.update(
        __package__="qsa_compat_test",
        CUDAGraphMode=SimpleNamespace(FULL="full"),
        get_forward_context=lambda: context,
    )
    query = torch.zeros(5, 2, 256, dtype=torch.bfloat16)
    lengths = torch.tensor([128, 129, 0, 1, 0])
    table = torch.arange(10).reshape(5, 2)
    output = torch.empty_like(query)
    module["_qsa_gbsa_fia_fallback"](query, query, query, table, lengths, table, output)
    assert [call[1] for call in calls if call[0] == "attention"] == expected_lengths
    torch.testing.assert_close(output[-1], torch.zeros_like(output[-1]))
    context.cudagraph_runtime_mode = "full"
    with pytest.raises(RuntimeError, match="requires eager"):
        module["_qsa_gbsa_fia_fallback"](query, query, query, table, lengths, table, output)
