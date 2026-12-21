# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import builtins
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("triton_supported", [False, True])
@pytest.mark.parametrize("copy_supported", [False, True])
@pytest.mark.parametrize("legacy_vllm", [False, True])
def test_mamba_patch_keeps_upstream_kernels_when_capability_is_missing(triton_supported, copy_supported, legacy_vllm):
    imported = []
    original_copy = object()
    original_postprocess = object()
    original_aligned_indices = MagicMock(return_value=object())

    class MambaContext:
        compute_aligned_state_indices = original_aligned_indices

    mamba_utils = SimpleNamespace(
        batch_memcpy=original_copy,
        postprocess_mamba_fused_kernel=original_postprocess,
        MambaSpecDecodeGPUContext=MambaContext,
    )
    buffers = SimpleNamespace(create=MagicMock())
    kernel = MagicMock()
    postprocess = object()
    aligned_indices = MagicMock(return_value=object())

    def capture_import(name, *args, **kwargs):
        if name == "vllm.v1.worker":
            return SimpleNamespace(mamba_utils=mamba_utils)
        if name == "vllm.v1.worker.mamba_utils":
            return SimpleNamespace(MambaCopyBuffers=buffers)
        if name == "vllm_ascend.utils":
            return SimpleNamespace(
                supports_triton=lambda: triton_supported,
                vllm_version_is=lambda version: legacy_vllm,
            )
        if name == "vllm_ascend.device.hardware_profile":
            return SimpleNamespace(
                HardwareCapability=SimpleNamespace(TRITON_BATCH_MEMCPY=object()),
                get_current_hardware_profile=lambda: SimpleNamespace(supports=lambda cap: copy_supported),
            )
        if name == "vllm_ascend.ops.triton.mamba.aligned_indices":
            assert triton_supported
            imported.append(name)
            return SimpleNamespace(compute_aligned_state_indices=aligned_indices)
        if name.startswith("vllm_ascend.ops.triton"):
            assert triton_supported and copy_supported
            imported.append(name)
            return SimpleNamespace(batch_memcpy_kernel=kernel, postprocess_mamba_fused_kernel=postprocess)
        return builtins.__import__(name, *args, **kwargs)

    source = REPO_ROOT / "vllm_ascend/patch/worker/patch_mamba_utils.py"
    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    if triton_supported and copy_supported:
        assert len(imported) == 2
        assert mamba_utils.batch_memcpy is namespace["_batch_memcpy_triton"]
        assert mamba_utils.postprocess_mamba_fused_kernel is postprocess
    else:
        assert not imported
        assert mamba_utils.batch_memcpy is original_copy
        assert mamba_utils.postprocess_mamba_fused_kernel is original_postprocess

    if triton_supported:
        assert MambaContext.compute_aligned_state_indices is namespace["_compute_aligned_state_indices"]
        lengths = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        context = MambaContext()
        result = MambaContext.compute_aligned_state_indices(context, lengths, 3)
        original_aligned_indices.assert_called_once_with(context, lengths, 3)
        assert result is original_aligned_indices.return_value
        device_lengths = SimpleNamespace(device=SimpleNamespace(type="npu"))
        result = MambaContext.compute_aligned_state_indices(context, device_lengths, 3)
        aligned_indices.assert_called_once_with(context, device_lengths, 3)
        assert result is aligned_indices.return_value
    else:
        assert MambaContext.compute_aligned_state_indices is original_aligned_indices


@pytest.mark.parametrize("triton_supported", [False, True])
def test_cache_binding_does_not_load_step5_on_unsupported_workers(triton_supported):
    """Import the real patch and bind caches across its model import boundary."""
    imported = []

    class CacheLayer:
        def __init__(self):
            self.bind_kv_cache = MagicMock()

    class Step5Ring(CacheLayer):
        pass

    class Step5Summary(CacheLayer):
        pass

    class HY4Attention(CacheLayer):
        pass

    worker_utils = SimpleNamespace(defaultdict=defaultdict, extract_layer_index=lambda *args: 0)

    def capture_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.v1.worker.utils":
            if fromlist:
                return worker_utils
            return SimpleNamespace(v1=SimpleNamespace(worker=SimpleNamespace(utils=worker_utils)))
        if name == "vllm.model_executor.layers.attention":
            return SimpleNamespace(Attention=object)
        if name in ("vllm.v1.kv_cache_interface", "vllm_ascend.core.kv_cache_compat"):
            return SimpleNamespace(KVCacheGroupSpec=object)
        if name == "vllm_ascend.attention.dsa_v41":
            return SimpleNamespace(DeepseekV41CacheLayer=CacheLayer)
        if name == "vllm_ascend.utils":
            return SimpleNamespace(supports_triton=lambda: triton_supported, vllm_version_is=lambda version: False)
        if name == "vllm_ascend.models.step5.sparse_attention":
            assert triton_supported, "Cache binding imported Step5's Triton dependency on an unsupported worker"
            imported.append(name)
            return SimpleNamespace(AscendStep5CSATailRing=Step5Ring, AscendStep5SparseSummaryCacheLayer=Step5Summary)
        if name == "vllm_ascend.models.hy_v4_flash.attention":
            assert triton_supported, "Cache binding imported HY4's Triton dependency on an unsupported worker"
            imported.append(name)
            return SimpleNamespace(AscendHYV4FlashAttention=HY4Attention)
        return builtins.__import__(name, globals, locals, fromlist, level)

    source = REPO_ROOT / "vllm_ascend/patch/worker/patch_bind_kv_cache.py"
    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": capture_import}}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    assert not imported

    ordinary = SimpleNamespace(kv_cache=None, bind_kv_cache=MagicMock())
    layers: dict[str, SimpleNamespace | CacheLayer] = {
        "model.layers.0.attn": ordinary,
        "model.layers.1.attn": CacheLayer(),
    }
    if triton_supported:
        layers.update(
            {"model.layers.2.ring": Step5Ring(), "model.layers.3.summary": Step5Summary(), "hy4": HY4Attention()}
        )
    caches = {name: object() for name in layers}
    namespace["bind_kv_cache_to_layers"](caches, layers)

    assert ordinary.kv_cache is caches["model.layers.0.attn"]
    ordinary.bind_kv_cache.assert_not_called()
    for name, layer in layers.items():
        if layer is not ordinary:
            layer.bind_kv_cache.assert_called_once_with(caches[name])
    assert bool(imported) is triton_supported


@pytest.mark.parametrize("device_type", ["_310P", None])
def test_plugin_310p_build_does_not_import_installed_triton(device_type):
    """Fail on a Triton import even if package discovery says it exists."""
    program = f"""
import builtins
import importlib.util
import sys
from types import ModuleType

build = ModuleType('vllm_ascend._build_info')
build.__device_type__ = {device_type!r}
build.__soc_version__ = 'ascend310p3'
sys.modules[build.__name__] = build
original_import = builtins.__import__
original_find_spec = importlib.util.find_spec

def guarded_import(name, *args, **kwargs):
    if name == 'triton' or name.startswith('triton.'):
        raise AssertionError('310P imported ' + name)
    if name == 'vllm_ascend.logger':
        return ModuleType(name)
    return original_import(name, *args, **kwargs)

def find_spec(name, *args, **kwargs):
    if name == 'triton':
        return importlib.util.spec_from_loader(name, loader=None)
    return original_find_spec(name, *args, **kwargs)

builtins.__import__ = guarded_import
importlib.util.find_spec = find_spec
import vllm_ascend
assert vllm_ascend._triton_available is False
"""
    subprocess.run([sys.executable, "-c", program], cwd=REPO_ROOT, check=True, timeout=30)
