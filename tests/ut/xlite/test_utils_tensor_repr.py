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
#
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_xlite_utils(monkeypatch: pytest.MonkeyPatch):
    """Load vllm_ascend/xlite/utils.py with lightweight stubs when optional deps are absent."""
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("Tensor", (), {"as_subclass": lambda self, cls: cls()})
        fake_torch.dtype = type("dtype", (), {})
        fake_torch.empty = lambda *args, **kwargs: fake_torch.Tensor()
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = type("Module", (), {})
        fake_torch.nn = fake_nn
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    if "torch_npu" not in sys.modules:
        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.Format = SimpleNamespace(ND="ND")
        fake_torch_npu.get_npu_format = lambda t: "ND"
        monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    if "vllm" not in sys.modules:
        fake_vllm = types.ModuleType("vllm")
        fake_vllm_logger = types.ModuleType("vllm.logger")
        fake_vllm_logger.logger = SimpleNamespace(info=lambda *a, **k: None)
        fake_vllm.logger = fake_vllm_logger
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.logger", fake_vllm_logger)
    if "xlite" not in sys.modules:
        fake_xlite = types.ModuleType("xlite")
        fake_xlite_c = types.ModuleType("xlite._C")
        fake_xlite_c.Model = type("Model", (), {})
        fake_xlite_c.ModelConfig = type("ModelConfig", (), {})
        fake_xlite.Model = fake_xlite_c.Model
        monkeypatch.setitem(sys.modules, "xlite", fake_xlite)
        monkeypatch.setitem(sys.modules, "xlite._C", fake_xlite_c)

    utils_path = Path(__file__).resolve().parents[3] / "vllm_ascend" / "xlite" / "utils.py"
    spec = importlib.util.spec_from_file_location("_test_xlite_utils", utils_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("raw_dtype", "expected_dtype"),
    [
        ("torch.float16", "float16"),
        ("torch.bfloat16", "bfloat16"),
        ("torch.int8", "int8"),
        ("torch.complex64", "complex64"),
        ("torch.complex128", "complex128"),
        ("torch.cfloat", "cfloat"),
        ("torch.cdouble", "cdouble"),
        ("torch.half", "half"),
        ("torch.chalf", "chalf"),
    ],
)
def test_single_tensor_repr_preserves_dtype_prefix_characters(
    monkeypatch: pytest.MonkeyPatch, raw_dtype: str, expected_dtype: str
):
    utils_mod = _load_xlite_utils(monkeypatch)
    fake_tensor = SimpleNamespace(
        shape=(2, 4),
        is_contiguous=lambda: True,
        dtype=raw_dtype,
        device=SimpleNamespace(type="cpu"),
    )
    rendered = utils_mod._TensorRepr(fake_tensor)._single_tensor_repr(fake_tensor)
    assert rendered == f"Tensor(shape=(2, 4), dtype={expected_dtype})"
