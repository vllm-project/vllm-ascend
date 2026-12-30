# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load pinned DeepInfer leaf kernels without starting DeepInfer's runtime."""

import builtins
import hashlib
import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import torch

from vllm_ascend.third_party.flashmla_assets import find_flashmla_asset

_ROOT = find_flashmla_asset("flashmla_kv")
if _ROOT is None or not _ROOT.is_dir():
    raise ImportError("Install the external Ascend FlashMLA wheel with the pinned TileLang KV sources.")
_PACKAGE = __name__ + "._kernels"
_UPSTREAM = "deepinfer.model_executor.layers.tilelang_ops"
_PINNED = {
    "common": "d5cbc52dda0bd611d5ea417d2e8bb1ec70c70f5932edaeb809eb7cfa6a669a1b",
    "cache_common": "95835810dc6676704c7902ca6e9778d38b6f8137fb37320a245826992aed55d1",
    "asc.kv_quant": "83c0f165834edb1c24d9fd0fe28cf3dca91f8d53d3d2e6b55e6ac6c70169c053",
    "asc.store_kv_cache": "6c862a60fdf432492f89e3cae49b686fd88289f518b7c295da0a45d03b7dca82",
    "asc.load_paged_kv_cache": "67f37aff91c824e51880dcc449b3f21f4c7718647bc81fc9305cf4ffd34bf9b4",
    "asc.rstd_1ulp": "ffc954fe296c3de0757030084095a38173e75ee5e02047f6deb924ec40ea7df2",
    "asc.fused_transform": "cf8517f24b91a700edd200760ae5addcfa3a934d87b7041fce17db5a87a13768",
}  # generated from the pinned Git object database
_PLATFORM = SimpleNamespace(PLATFORM=SimpleNamespace(is_npu=True, fp8_sf_type=torch.int16))


def _imports(name, globals=None, locals=None, fromlist=(), level=0):
    # These two absolute imports cross the leaf boundary in the upstream source.
    # All relative and third-party imports keep their normal Python semantics.
    if not level and name == "deepinfer" and fromlist == ("PLATFORM",):
        return _PLATFORM
    if not level and name in (_UPSTREAM + ".common", _UPSTREAM + ".cache_common"):
        return sys.modules[_PACKAGE + name[len(_UPSTREAM) :]]
    return builtins.__import__(name, globals, locals, fromlist, level)


def _leaf(relative):
    assert _ROOT is not None
    leaf_name = _PACKAGE + "." + relative
    file = _ROOT.joinpath(*relative.split(".")).with_suffix(".py")
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != _PINNED[relative]:
        raise ImportError(f"DeepInfer source hash differs from the pinned revision: {file}")
    if relative == "cache_common":
        # The pinned upstream file appends two pytest tests to the runtime definitions.
        data = data.split(b"\n@pytest.mark.parametrize", 1)[0].replace(b"import pytest\n", b"")
    spec = importlib.util.spec_from_file_location(leaf_name, file)
    if spec is None:
        raise ImportError(f"Cannot create a module spec for the DeepInfer source: {file}")
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": _imports}
    sys.modules[leaf_name] = module
    try:
        exec(compile(data, str(file), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(leaf_name, None)
        raise
    return module


for name, path in ((_PACKAGE, _ROOT), (_PACKAGE + ".asc", _ROOT / "asc")):
    package = ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package

_leaf("common")
cache_common = _leaf("cache_common")
_leaf("asc.kv_quant")
store_kv_cache_tl = _leaf("asc.store_kv_cache").store_kv_cache_tl
load_paged_kv_cache_tl = _leaf("asc.load_paged_kv_cache").load_paged_kv_cache_tl
_leaf("asc.rstd_1ulp")
fused_store_tl = _leaf("asc.fused_transform").fused_norm_rope_hadamard_cast_store_kvcache_tl
