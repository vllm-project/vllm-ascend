# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the DeepSelect loader, layout checks and kernel wrapper."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import deep_select as ds


class FakeLogits:
    """Minimal tensor-like object so the checks run without an NPU."""

    def __init__(
        self,
        shape=(2, 129280),
        dtype=torch.float32,
        device_type="npu",
        row_stride=None,
        col_stride=1,
        itemsize=None,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)
        self._row_stride = shape[1] if row_stride is None else row_stride
        self._col_stride = col_stride
        self._itemsize = torch.tensor([], dtype=dtype).element_size() if itemsize is None else itemsize

    def dim(self):
        return len(self.shape)

    def stride(self, dim):
        return (self._row_stride, self._col_stride)[dim]

    def element_size(self):
        return self._itemsize


@pytest.fixture(autouse=True)
def clear_caches():
    ds.load_deep_select.cache_clear()
    ds.get_stride_requirement.cache_clear()
    yield
    ds.load_deep_select.cache_clear()
    ds.get_stride_requirement.cache_clear()


def test_loader_rejects_top_level_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_select", SimpleNamespace())
    with pytest.raises(ds.DeepSelectConflict, match="top-level"):
        ds.load_deep_select()


def test_loader_rejects_vllm_deepselect_c(monkeypatch):
    monkeypatch.delitem(sys.modules, "deep_select", raising=False)
    monkeypatch.setitem(sys.modules, "vllm._deepselect_C", SimpleNamespace())
    with pytest.raises(ds.DeepSelectConflict, match="_deepselect_C"):
        ds.load_deep_select()


def test_loader_reports_unbuilt_bundled_package(monkeypatch):
    def raise_missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(ds.importlib, "import_module", raise_missing)
    with pytest.raises(ds.DeepSelectUnavailable, match="was not built"):
        ds.load_deep_select()


def test_loader_keeps_transitive_import_errors(monkeypatch):
    def raise_missing(name):
        raise ModuleNotFoundError(name="missing_dependency")

    monkeypatch.setattr(ds.importlib, "import_module", raise_missing)
    with pytest.raises(ModuleNotFoundError):
        ds.load_deep_select()


def test_loader_caches_bundled_package(monkeypatch):
    package = SimpleNamespace(get_stride_requirement=lambda: (32, 32))
    with patch.object(ds.importlib, "import_module", return_value=package) as imported:
        assert ds.load_deep_select() is package
        assert ds.load_deep_select() is package
        imported.assert_called_once_with(ds._BUNDLED_PACKAGE)


def test_get_stride_requirement_forwards_and_caches():
    backend = SimpleNamespace(get_stride_requirement=Mock(return_value=(32, 32)))
    with patch.object(ds, "load_deep_select", return_value=backend):
        assert ds.get_stride_requirement() == (32, 32)
        assert ds.get_stride_requirement() == (32, 32)
    backend.get_stride_requirement.assert_called_once()


def test_import_does_not_load_extension(monkeypatch):
    monkeypatch.delitem(sys.modules, ds._BUNDLED_PACKAGE, raising=False)
    monkeypatch.delitem(sys.modules, "deep_select", raising=False)
    imported = []

    def fail_import(name, package=None):
        imported.append(name)
        raise AssertionError(f"unexpected import during module load: {name}")

    monkeypatch.setattr(ds.importlib, "import_module", fail_import)
    importlib.reload(ds)
    assert imported == []
    assert ds._BUNDLED_PACKAGE not in sys.modules
    assert ds.load_deep_select.cache_info().currsize == 0
    assert ds.get_stride_requirement.cache_info().currsize == 0


@pytest.mark.parametrize(
    "logits,topk,expected",
    [
        (FakeLogits(), 64, True),
        (FakeLogits(), 0, False),
        (FakeLogits(), 4097, False),
        (FakeLogits(shape=(2, 32)), 64, False),
        (FakeLogits(dtype=torch.bfloat16), 64, True),
        (FakeLogits(shape=(2, 2 * 1024 * 1024)), 64, False),
        (FakeLogits(shape=(0, 129280)), 64, False),
        (FakeLogits(device_type="cpu"), 64, False),
        (FakeLogits(col_stride=2), 64, False),
        (FakeLogits(row_stride=129279), 64, False),
    ],
)
def test_is_supported(logits, topk, expected):
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(logits, topk) is expected


def test_is_supported_rejects_bf16_int64():
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(FakeLogits(dtype=torch.bfloat16), 64, indices_type=torch.int64) is False


def test_is_supported_rejects_bf16_sorted():
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(FakeLogits(dtype=torch.bfloat16), 64, sorted=True) is False


def test_is_supported_rejects_sorted_and_sorted_index():
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(FakeLogits(), 64, sorted=True, sorted_index=True) is False


def test_is_supported_rejects_sorted_without_values():
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(FakeLogits(), 64, sorted=True, return_value=False) is False


def test_is_supported_falls_back_when_package_missing():
    with patch.object(ds, "get_stride_requirement", side_effect=ds.DeepSelectUnavailable("not built")):
        assert ds.is_supported(FakeLogits(), 64) is False


def test_loader_reports_broken_extension(monkeypatch):
    def raise_import_error(name):
        raise ImportError("libascendcl.so: cannot open shared object file")

    monkeypatch.setattr(ds.importlib, "import_module", raise_import_error)
    with pytest.raises(ds.DeepSelectLoadError, match="failed to load"):
        ds.load_deep_select()


def test_is_supported_propagates_unexpected_runtime_errors():
    with patch.object(ds, "get_stride_requirement", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            ds.is_supported(FakeLogits(), 64)


@pytest.mark.parametrize(
    "error",
    [
        ds.DeepSelectConflict("standalone build"),
        ds.DeepSelectLoadError("broken extension"),
    ],
)
def test_adapter_propagates_loader_failures(error):
    with patch.object(ds, "get_stride_requirement", side_effect=error):
        with pytest.raises(type(error)):
            ds.is_supported(FakeLogits(), 64)
    with patch.object(ds, "get_stride_requirement", side_effect=error):
        with pytest.raises(type(error)):
            ds.topk(FakeLogits(), 64)


def test_topk_forwards_arguments():
    values = torch.zeros((2, 64), dtype=torch.float32)
    indices = torch.zeros((2, 64), dtype=torch.int64)
    logits = FakeLogits()
    end = torch.zeros(2, dtype=torch.int32)
    output_idx = torch.zeros((2, 64), dtype=torch.int64)
    output_idx_offset = torch.zeros(2, dtype=torch.int32)
    backend = SimpleNamespace(
        topk=Mock(return_value=(values, indices)),
        get_stride_requirement=lambda: (32, 32),
    )
    with patch.object(ds, "load_deep_select", return_value=backend):
        with patch.object(ds, "_is_same_device", return_value=True):
            result = ds.topk(
                logits,
                64,
                sorted=True,
                indices_type=torch.int64,
                return_value=True,
                abort_when_nan_found=False,
                end=end,
                output_idx=output_idx,
                output_idx_offset=output_idx_offset,
            )
    assert result[0] is values
    assert result[1] is indices
    backend.topk.assert_called_once()
    args, kwargs = backend.topk.call_args
    assert args[0] is logits
    assert args[1] == 64
    assert kwargs == {
        "sorted": True,
        "end": end,
        "indices_type": torch.int64,
        "sorted_index": False,
        "output_idx": output_idx,
        "output_idx_offset": output_idx_offset,
        "idx_oob_fill_value": 2147483647,
        "value_oob_fill_value": float("-inf"),
        "return_value": True,
        "abort_when_nan_found": False,
    }


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (torch.float32, torch.int64),
        (torch.bfloat16, torch.int32),
    ],
)
def test_topk_defaults_indices_type_by_dtype(dtype, expected):
    indices = torch.zeros((2, 64), dtype=expected)
    backend = SimpleNamespace(
        topk=Mock(return_value=(None, indices)),
        get_stride_requirement=lambda: (32, 32),
    )
    with patch.object(ds, "load_deep_select", return_value=backend):
        _, result = ds.topk(FakeLogits(dtype=dtype), 64, return_value=False)
    assert result is indices
    kwargs = backend.topk.call_args.kwargs
    assert kwargs["indices_type"] is expected
    assert kwargs["return_value"] is False


def test_topk_rejects_bf16_int64():
    with pytest.raises(ValueError, match="int32"):
        ds.topk(FakeLogits(dtype=torch.bfloat16), 64, indices_type=torch.int64)


def test_topk_rejects_bf16_sorted():
    with pytest.raises(ValueError, match="float32"):
        ds.topk(FakeLogits(dtype=torch.bfloat16), 64, sorted=True)


def test_topk_rejects_sorted_and_sorted_index():
    with pytest.raises(ValueError, match="sorted_index"):
        ds.topk(FakeLogits(), 64, sorted=True, sorted_index=True)


def test_topk_rejects_sorted_without_values():
    with pytest.raises(ValueError, match="return_value"):
        ds.topk(FakeLogits(), 64, sorted=True, return_value=False)


def test_topk_rejects_invalid_end():
    with pytest.raises(ValueError, match="end must be int32"):
        ds.topk(FakeLogits(), 64, end=torch.zeros(2, dtype=torch.int64))


def test_topk_rejects_invalid_output_idx():
    with pytest.raises(ValueError, match="output_idx must have dtype"):
        ds.topk(FakeLogits(), 64, output_idx=torch.zeros((2, 64), dtype=torch.int32))


@pytest.mark.parametrize(
    "aux",
    [
        {"end": torch.zeros(2, dtype=torch.int32)},
        {"output_idx": torch.zeros((2, 64), dtype=torch.int64)},
        {"output_idx_offset": torch.zeros(2, dtype=torch.int32)},
    ],
)
def test_topk_rejects_aux_on_wrong_device(aux):
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(FakeLogits(), 64, **aux) is False
        with pytest.raises(ValueError, match="same device"):
            ds.topk(FakeLogits(), 64, **aux)


def test_topk_rejects_output_idx_non_contiguous_last_dim():
    output_idx = torch.zeros((2, 128), dtype=torch.int64)[:, ::2]
    assert ds.is_supported(FakeLogits(), 64, output_idx=output_idx) is False
    with pytest.raises(ValueError, match="contiguous last dimension"):
        ds.topk(FakeLogits(), 64, output_idx=output_idx)


def test_topk_rejects_output_idx_unaligned_row_stride():
    output_idx = torch.zeros((2, 129), dtype=torch.int64)[:, :64]
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(FakeLogits(), 64, output_idx=output_idx) is False
        with pytest.raises(ValueError, match="output_idx row stride is not aligned"):
            ds.topk(FakeLogits(), 64, output_idx=output_idx)


def test_topk_rejects_invalid_output_stride_requirement():
    output_idx = torch.zeros((2, 64), dtype=torch.int64)
    with patch.object(ds, "get_stride_requirement", return_value=(32, 0)):
        assert ds.is_supported(FakeLogits(), 64, output_idx=output_idx) is False
        with pytest.raises(ValueError, match="output stride requirement"):
            ds.topk(FakeLogits(), 64, output_idx=output_idx)


def test_topk_rejects_topk_above_vocab():
    with pytest.raises(ValueError, match="exceeds the vocabulary size"):
        ds.topk(FakeLogits(shape=(2, 32)), 64)


def test_topk_rejects_unsupported_input():
    with pytest.raises(ValueError, match="expected an NPU tensor"):
        ds.topk(FakeLogits(device_type="cpu"), 64)


def test_topk_propagates_unavailable():
    with patch.object(ds, "get_stride_requirement", side_effect=ds.DeepSelectUnavailable("not built")):
        with pytest.raises(ds.DeepSelectUnavailable):
            ds.topk(FakeLogits(), 64)
