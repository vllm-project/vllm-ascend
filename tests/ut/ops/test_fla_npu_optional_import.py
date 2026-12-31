# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ops.fla_utils import make_missing_fla_op

_FLA_MODULE_NAMES = ("fla_npu", "fla_npu.ops", "fla_npu.ops.ascendc")
_MISSING = object()
_REPO_ROOT = str(Path(__file__).resolve().parents[3])


def _snapshot_parent_attrs(module_names: set[str]) -> dict[tuple[str, str], object]:
    """Capture existing submodule attributes on already-imported parent packages."""
    saved: dict[tuple[str, str], object] = {}
    for name in module_names:
        if "." not in name:
            continue
        parent_name, attr_name = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            saved[(parent_name, attr_name)] = getattr(parent, attr_name, _MISSING)
    return saved


def _restore_parent_attrs(module_names: set[str], saved_attrs: dict[tuple[str, str], object]) -> None:
    """Restore parent package attributes mutated by importlib.import_module."""
    for name in module_names:
        if "." not in name:
            continue
        parent_name, attr_name = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is None:
            continue
        prev = saved_attrs.get((parent_name, attr_name), _MISSING)
        if prev is _MISSING:
            if hasattr(parent, attr_name):
                delattr(parent, attr_name)
        else:
            setattr(parent, attr_name, prev)


@contextmanager
def _import_without_fla(target_modules: tuple[str, ...]):
    """Import target modules with fla_npu blocked in sys.modules, then restore state."""
    saved_modules: dict[str, ModuleType | None] = {}
    keys_to_clear = set(target_modules)
    for name in list(sys.modules):
        if name in _FLA_MODULE_NAMES or name.startswith("fla_npu.") or name in keys_to_clear:
            saved_modules[name] = sys.modules[name]
    tracked_names = keys_to_clear | set(_FLA_MODULE_NAMES) | set(saved_modules)
    saved_parent_attrs = _snapshot_parent_attrs(tracked_names)

    try:
        for name in keys_to_clear:
            sys.modules.pop(name, None)
        for name in _FLA_MODULE_NAMES:
            sys.modules[name] = None  # type: ignore[assignment]
        with patch("vllm.utils.torch_utils.direct_register_custom_op"):
            yield {name: importlib.import_module(name) for name in target_modules}
    finally:
        for name in tracked_names:
            sys.modules.pop(name, None)
        for name, mod in saved_modules.items():
            if mod is not None:
                sys.modules[name] = mod
        _restore_parent_attrs(tracked_names, saved_parent_attrs)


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
    """Import patch_qwen3_5 in a subprocess so class patches cannot leak into later tests."""
    script = textwrap.dedent(
        """
        import importlib
        import sys
        from unittest.mock import patch

        repo_root = sys.argv[1]
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        import tests.ut.conftest  # noqa: F401

        for name in list(sys.modules):
            if name == "fla_npu" or name.startswith("fla_npu."):
                sys.modules.pop(name, None)
        for name in ("fla_npu", "fla_npu.ops", "fla_npu.ops.ascendc"):
            sys.modules[name] = None
        for name in ("vllm_ascend.attention.gdn", "vllm_ascend.patch.worker.patch_qwen3_5"):
            sys.modules.pop(name, None)

        with patch("vllm.utils.torch_utils.direct_register_custom_op"):
            gdn_mod = importlib.import_module("vllm_ascend.attention.gdn")
            patch_mod = importlib.import_module("vllm_ascend.patch.worker.patch_qwen3_5")

        assert hasattr(patch_mod, "enable_dense_sp")
        assert patch_mod.AscendGatedDeltaNetAttention is gdn_mod.AscendGatedDeltaNetAttention
        gdn_mod._get_fla_gdn_prefill_op.cache_clear()
        gdn_mod._supports_fused_recurrent_gdn.cache_clear()
        assert gdn_mod._get_fla_gdn_prefill_op() is None
        assert gdn_mod._supports_fused_recurrent_gdn() is False
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, _REPO_ROOT],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (
        f"Subprocess failed with exit code {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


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
    tracked_names = {"fla_npu.ops.ascendc", "vllm_ascend.ops.kda"}
    saved_parent_attrs = _snapshot_parent_attrs(tracked_names)
    saved = {name: sys.modules.get(name) for name in tracked_names}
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
        _restore_parent_attrs(tracked_names, saved_parent_attrs)
