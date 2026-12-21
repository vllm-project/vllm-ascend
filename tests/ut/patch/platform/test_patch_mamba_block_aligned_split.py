# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
from types import SimpleNamespace

import pytest
import vllm.v1.core.sched.scheduler as scheduler_module

import vllm_ascend.patch.platform.patch_mamba_block_aligned_split as mod
from vllm_ascend.patch.platform.patch_mamba_block_aligned_split import (
    _mamba_block_aligned_split,
    _original_mamba_block_aligned_split,
)


def _scheduler(
    *,
    is_kv_consumer: bool | None,
    is_kv_producer: bool | None = None,
    uses_sparse_index_kpool: bool = False,
    uses_store: bool = True,
):
    kv_transfer_config = None if is_kv_consumer is None else SimpleNamespace(is_kv_consumer=is_kv_consumer)
    if kv_transfer_config is not None:
        kv_transfer_config.kv_connector = "AscendStoreConnector" if uses_store else "MooncakeConnectorV2"
    if kv_transfer_config is not None and is_kv_producer is not None:
        kv_transfer_config.is_kv_producer = is_kv_producer
    # vLLM main added `mamba_has_prefill_checkpoint_blocks` (gated by
    # MambaSpec.num_prefill_checkpoint_blocks) to the boundary split.
    scheduler_kwargs: dict = {}
    scheduler_kwargs["mamba_has_prefill_checkpoint_blocks"] = False
    scheduler_kwargs["mamba_fine_grained_prefix_cache"] = False
    scheduler_kwargs["mamba_shared_prefix_checkpoint"] = False
    indexer_config = {"index_topk": 2048, "index_kpool": 4} if uses_sparse_index_kpool else {}
    cache_config = SimpleNamespace(block_size=384, enable_prefix_caching=False)
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=kv_transfer_config,
            cache_config=cache_config,
            speculative_config=None,
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(),
                hf_text_config=SimpleNamespace(**indexer_config),
            ),
        ),
        cache_config=cache_config,
        block_size=128,
        use_eagle=True,
        use_eagle_block_drop=True,
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        hash_block_size=384,
        mamba_partial_cache_hit=False,
        **scheduler_kwargs,
    )


def _request(
    *,
    num_computed_tokens: int = 379,
    num_prompt_tokens: int = 380,
    num_tokens: int = 380,
):
    return SimpleNamespace(
        num_computed_tokens=num_computed_tokens,
        num_prompt_tokens=num_prompt_tokens,
        num_tokens=num_tokens,
        shared_prefix_boundary=0,
    )


def test_patch_is_registered_with_upstream_signature():
    registered = scheduler_module.Scheduler._mamba_block_aligned_split
    assert registered is _mamba_block_aligned_split
    assert inspect.signature(_mamba_block_aligned_split) == inspect.signature(_original_mamba_block_aligned_split)


@pytest.mark.parametrize("consumer", [False, True])
def test_main_plain_pd_delegates_to_native(monkeypatch, consumer):
    scheduler = _scheduler(is_kv_consumer=consumer, uses_sparse_index_kpool=True, uses_store=False)
    observed = []

    def original(*args):
        observed.append(args)
        return 7

    monkeypatch.setattr(mod, "_original_mamba_block_aligned_split", original)
    request = _request()
    assert _mamba_block_aligned_split(scheduler, request, 8, 2, 3) == 7
    assert observed == [(scheduler, request, 8, 2, 3)]


def test_main_store_with_apc_delegates_to_native(monkeypatch):
    scheduler = _scheduler(is_kv_consumer=False, uses_sparse_index_kpool=True)
    scheduler.cache_config.enable_prefix_caching = True
    observed = []

    def original(*args):
        observed.append(args)
        return 7

    monkeypatch.setattr(mod, "_original_mamba_block_aligned_split", original)
    request = _request()
    assert _mamba_block_aligned_split(scheduler, request, 8) == 7
    assert observed == [(scheduler, request, 8, 0, 0)]


@pytest.mark.parametrize(
    ("start", "prompt", "width", "lookahead", "expected"),
    [
        (11776, 14757, 2981, 0, 2944),  # Save the fifth page before the suffix.
        (11776, 14721, 2945, 2, 2944),  # Only the kv_both replay stop preserves page five.
        (11776, 14720, 2944, 0, 2944),  # The previous replay checkpoint is already available.
        (14720, 14757, 37, 0, 37),  # Finish prefill after materializing its checkpoint.
        (14756, 14757, 6, 0, 6),  # Preserve the speculative verifier window.
    ],
)
@pytest.mark.parametrize("backend", ["mooncake", "memcache"])
def test_sparse_ascend_store_materializes_bulk_replay_checkpoint(start, prompt, width, lookahead, expected, backend):
    scheduler = _scheduler(is_kv_consumer=True, is_kv_producer=True, uses_sparse_index_kpool=True)
    transfer = scheduler.vllm_config.kv_transfer_config
    transfer.kv_connector = "AscendStoreConnector"
    transfer.kv_role = "kv_both"
    transfer.get_from_extra_config = {"backend": backend}.get
    scheduler.block_size = 2944
    scheduler.num_hash_lookahead_tokens = lookahead
    request = _request(num_computed_tokens=start, num_prompt_tokens=prompt, num_tokens=prompt)
    assert _mamba_block_aligned_split(scheduler, request, num_new_tokens=width) == expected
