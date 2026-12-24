# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import sys
from contextlib import contextmanager
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ops.fla_utils import make_missing_fla_op

_FLA_MODULE_NAMES = ("fla_npu", "fla_npu.ops", "fla_npu.ops.ascendc")


@contextmanager
def _import_without_fla(target_modules: tuple[str, ...]):
    """Import target modules with fla_npu blocked in sys.modules, then restore state."""
    saved_modules: dict[str, ModuleType | None] = {}
    keys_to_clear = set(target_modules)
    for name in list(sys.modules):
        if name in _FLA_MODULE_NAMES or name.startswith("fla_npu.") or name in keys_to_clear:
            saved_modules[name] = sys.modules[name]

    try:
        for name in keys_to_clear:
            sys.modules.pop(name, None)
        for name in _FLA_MODULE_NAMES:
            sys.modules[name] = None  # type: ignore[assignment]
        with patch("vllm.utils.torch_utils.direct_register_custom_op"):
            yield {name: importlib.import_module(name) for name in target_modules}
    finally:
        for name in keys_to_clear | set(_FLA_MODULE_NAMES):
            sys.modules.pop(name, None)
        for name, mod in saved_modules.items():
            if mod is not None:
                sys.modules[name] = mod


def test_make_missing_fla_op_raises_actionable_import_error():
    root_err = ModuleNotFoundError("No module named 'fla_npu'")
    placeholder = make_missing_fla_op("causal_conv1d_fn", root_err)
    assert placeholder.__name__ == "causal_conv1d_fn"

    with pytest.raises(ImportError, match="causal_conv1d_fn.*fla_npu.*flash-linear-attention-npu") as exc_info:
        placeholder(torch.zeros(1))
    assert exc_info.value.__cause__ is root_err


@pytest.mark.parametrize(
    ("module_name", "op_names"),
    [
        (
            "vllm_ascend.attention.gdn",
            ("causal_conv1d_fn", "causal_conv1d_update", "recurrent_gated_delta_rule"),
        ),
        (
            "vllm_ascend.ops.kda",
            ("chunk_kda_fwd", "recurrent_kda"),
        ),
        (
            "vllm_ascend.ops.kimi_kda",
            ("causal_conv1d_fn", "causal_conv1d_update"),
        ),
        (
            "vllm_ascend.models.glm5next.ops.causal_conv1d",
            ("causal_conv1d_fn", "causal_conv1d_update"),
        ),
    ],
)
def test_modules_import_without_fla_npu_and_raise_on_invoke(module_name: str, op_names: tuple[str, ...]):
    with _import_without_fla((module_name,)) as loaded:
        mod = loaded[module_name]
        for op_name in op_names:
            op = getattr(mod, op_name)
            assert callable(op)
            with pytest.raises(ImportError, match=f"{op_name}.*flash-linear-attention-npu") as exc_info:
                op()
            assert isinstance(exc_info.value.__cause__, ImportError)


def test_patch_qwen3_5_imports_without_fla_npu():
    with _import_without_fla(("vllm_ascend.attention.gdn", "vllm_ascend.patch.worker.patch_qwen3_5")) as loaded:
        gdn_mod = loaded["vllm_ascend.attention.gdn"]
        patch_mod = loaded["vllm_ascend.patch.worker.patch_qwen3_5"]
        assert hasattr(patch_mod, "enable_dense_sp")
        gdn_mod._get_fla_gdn_prefill_op.cache_clear()
        gdn_mod._supports_fused_recurrent_gdn.cache_clear()
        assert gdn_mod._get_fla_gdn_prefill_op() is None
        assert gdn_mod._supports_fused_recurrent_gdn() is False


def test_glm5next_causal_conv1d_upstream_path_works_without_fla_npu():
    with _import_without_fla(("vllm_ascend.models.glm5next.ops.causal_conv1d",)) as loaded:
        conv_mod = loaded["vllm_ascend.models.glm5next.ops.causal_conv1d"]
        expected = torch.ones((2, 4))
        varlen_mock = MagicMock(return_value=expected)
        with patch.object(conv_mod, "causal_conv1d_update_varlen", varlen_mock):
            result = conv_mod.causal_conv1d(
                x=torch.zeros((2, 4)),
                weight=torch.zeros((4, 4)),
                conv_state=torch.zeros((2, 3, 4)),
                query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                cache_indices=torch.tensor([0, 1], dtype=torch.int32),
                run_mode=1,
                num_accepted_tokens=torch.tensor([1, 1], dtype=torch.int32),
                use_upstream_conv=True,
            )
        assert result is expected
        varlen_mock.assert_called_once()


def test_missing_single_symbol_from_fla_npu_raises_on_invoke():
    empty_ascendc = ModuleType("fla_npu.ops.ascendc")
    saved = {
        "fla_npu.ops.ascendc": sys.modules.get("fla_npu.ops.ascendc"),
        "vllm_ascend.ops.kda": sys.modules.get("vllm_ascend.ops.kda"),
    }
    try:
        sys.modules.pop("vllm_ascend.ops.kda", None)
        sys.modules["fla_npu.ops.ascendc"] = empty_ascendc
        kda_mod = importlib.import_module("vllm_ascend.ops.kda")
        with pytest.raises(ImportError, match="chunk_kda_fwd.*flash-linear-attention-npu"):
            kda_mod.chunk_kda_fwd()
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
