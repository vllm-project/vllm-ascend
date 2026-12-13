# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly cache admission includes physical mirrors and fixed scratch storage."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.dfly import attention_metadata
from vllm_ascend.worker.v2.spec_decode.dfly import cache_config as cache_plan


def test_builder_accounts_mirror_and_fixed_scratch_physically(monkeypatch):
    """Core budgets the linear mirror; loaded fixed storage is non-KV memory."""
    name = "model.layers.3.self_attn.attn"
    spec = SimpleNamespace(block_size=64, cache_dtype_str="hy4_packed")
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dfly",
            num_speculative_tokens=5,
            draft_model_config=SimpleNamespace(hf_text_config=SimpleNamespace(target_kv_layers=[3, 3])),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="fp8",
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_layer_compact=True, is_block_compact=True),
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=128, max_num_batched_tokens=4096),
    )
    monkeypatch.setattr(cache_plan, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(cache_plan.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    monkeypatch.setattr(cache_plan, "get_group_layer_layouts", lambda _: {name: spec})
    monkeypatch.setattr(cache_plan, "_pool_bytes_per_block_from_builder", lambda *_: 64000)
    monkeypatch.setattr(cache_plan.AscendKVCacheConfigBuilder, "_get_pool_bytes_per_block", lambda *_: 64000)
    source = SimpleNamespace(
        layer_name=name,
        allocate_dfly_c8_cache=lambda *_: None,
        dfly_c8_scratch_pages=0,
        dfly_c8_cache=None,
    )
    # Imported KV bypasses the local mirror and never queries the source's cache API.
    config.kv_transfer_config = object()
    attention_metadata.prepare_scratch_storage(config, [source], torch.device("cpu"))
    assert source.dfly_c8_cache is None
    config.kv_transfer_config = None

    if vllm_version_is("0.34.0"):
        source.get_kv_cache_spec = lambda _: spec
    else:
        source.get_kv_cache_config = lambda _: SimpleNamespace(spec=spec)
    attention_metadata.prepare_scratch_storage(config, [source, source], torch.device("cpu"))
    per_block = cache_plan.DFlyKVCacheConfigBuilder()._get_pool_bytes_per_block(config, [object()])
    assert source.dfly_c8_scratch_pages == 8
    scratch_bytes = source.dfly_c8_cache.numel()
    assert scratch_bytes == 8 * 64 * C8_ROW_BYTES
    assert per_block == 64000 + 64 * C8_ROW_BYTES
    physical = 10_000_000
    blocks = (physical - scratch_bytes) // per_block
    assert blocks * per_block + scratch_bytes <= physical
    assert (blocks + 1) * per_block + scratch_bytes > physical


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly config requires paired vLLM main")
def test_model_declares_its_cache_builder():
    from vllm_ascend.models.hy_v4_flash.dfly_config import AscendFlashDFlyConfig

    config = SimpleNamespace(speculative_config=SimpleNamespace(speculator_config=AscendFlashDFlyConfig))
    selected = NPUPlatform.get_kv_cache_config_builder_cls(config)
    from vllm.utils.import_utils import resolve_obj_by_qualname

    assert resolve_obj_by_qualname(selected) is cache_plan.DFlyKVCacheConfigBuilder
    # A different drafter, even with the same method name, keeps the default.
    config.speculative_config.method = "dfly"
    config.speculative_config.speculator_config = SimpleNamespace()
    assert NPUPlatform.get_kv_cache_config_builder_cls(config).endswith(".AscendKVCacheConfigBuilder")
