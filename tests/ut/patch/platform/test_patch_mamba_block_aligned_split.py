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
from vllm_ascend.utils import vllm_version_is


def _scheduler(
    *,
    is_kv_consumer: bool | None,
    is_kv_producer: bool | None = None,
    uses_sparse_index_kpool: bool = False,
):
    kv_transfer_config = None if is_kv_consumer is None else SimpleNamespace(is_kv_consumer=is_kv_consumer)
    if kv_transfer_config is not None and is_kv_producer is not None:
        kv_transfer_config.is_kv_producer = is_kv_producer
    # vLLM main added `mamba_has_prefill_checkpoint_blocks` (gated by
    # MambaSpec.num_prefill_checkpoint_blocks) to the boundary split.
    scheduler_kwargs: dict = {}
    scheduler_kwargs["mamba_has_prefill_checkpoint_blocks"] = False
    scheduler_kwargs["mamba_fine_grained_prefix_cache"] = False
    scheduler_kwargs["mamba_shared_prefix_checkpoint"] = False
    indexer_config = {"index_topk": 2048, "index_kpool": 4} if uses_sparse_index_kpool else {}
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=kv_transfer_config,
            speculative_config=None,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(),
                hf_text_config=SimpleNamespace(**indexer_config),
            ),
        ),
        cache_config=SimpleNamespace(block_size=384),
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


def test_pd_consumer_preserves_complete_speculative_window():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=True),
        _request(),
        num_new_tokens=8,
    )

    assert result == 8


def test_producer_retains_upstream_mamba_boundary_split():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=False),
        _request(),
        num_new_tokens=8,
    )

    assert result == 5


def test_non_pd_request_retains_upstream_mamba_boundary_split():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=None),
        _request(),
        num_new_tokens=8,
    )

    assert result == 5


def test_pd_consumer_preserves_window_after_external_cache_hit():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=True),
        _request(num_computed_tokens=0),
        num_new_tokens=8,
        num_external_computed_tokens=379,
    )

    assert result == 8


def test_kv_both_cold_prefill_retains_mamba_boundary_split():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=True),
        _request(
            num_computed_tokens=0,
            num_prompt_tokens=4800,
            num_tokens=4800,
        ),
        num_new_tokens=4800,
    )

    # Release drops one verifier block. Native lookup uses the hash boundary.
    assert result == (4224 if vllm_version_is("0.34.0") else 4608)


def test_producer_splits_window_after_external_cache_hit():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=False),
        _request(num_computed_tokens=0),
        num_new_tokens=8,
        num_external_computed_tokens=379,
    )

    assert result == 5


def test_producer_decode_fast_path_remains_unsplit():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=False),
        _request(num_computed_tokens=380),
        num_new_tokens=8,
    )

    assert result == 8


@pytest.mark.parametrize("length,expected", [(384, 384), (768, 384), (1536, 1152), (1537, 1536)])
def test_producer_materializes_resend_checkpoint_for_aligned_prompt(length, expected):
    scheduler = _scheduler(is_kv_consumer=False, is_kv_producer=True)
    request = _request(num_computed_tokens=0, num_prompt_tokens=length, num_tokens=length)
    assert _mamba_block_aligned_split(scheduler, request, num_new_tokens=length) == expected


def test_producer_finishes_after_materializing_resend_checkpoint():
    scheduler = _scheduler(is_kv_consumer=False, is_kv_producer=True)
    request = _request(num_computed_tokens=384, num_prompt_tokens=768, num_tokens=768)
    assert _mamba_block_aligned_split(scheduler, request, num_new_tokens=384) == 384


def test_sparse_index_kpool_prefill_uses_resolved_common_block_size():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=False, uses_sparse_index_kpool=True),
        _request(
            num_computed_tokens=128,
            num_prompt_tokens=500,
            num_tokens=500,
        ),
        num_new_tokens=200,
    )

    assert result == 128


def test_sparse_index_kpool_stops_at_last_cacheable_boundary():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=False, uses_sparse_index_kpool=True),
        _request(
            num_computed_tokens=220,
            num_prompt_tokens=500,
            num_tokens=500,
        ),
        num_new_tokens=100,
    )

    assert result == (36 if vllm_version_is("0.34.0") else 100)


def test_sparse_index_kpool_does_not_round_small_chunk_to_zero():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=False, uses_sparse_index_kpool=True),
        _request(
            num_computed_tokens=128,
            num_prompt_tokens=500,
            num_tokens=500,
        ),
        num_new_tokens=64,
    )

    assert result == 64


def test_sparse_index_kpool_pd_consumer_still_preserves_verifier_window():
    result = _mamba_block_aligned_split(
        _scheduler(is_kv_consumer=True, uses_sparse_index_kpool=True),
        _request(),
        num_new_tokens=8,
    )

    assert result == 8


@pytest.mark.parametrize(
    ("prompt_len", "has_internal_checkpoint", "checkpoint_alignment", "expected_tokens"),
    [
        (1000, True, 64, 1000),
        (1500, True, 64, 1500),
        (1280, True, 64, 1280),
        (1000, False, 64, 640),
        (1500, False, 64, 1280),
        (1000, True, None, 640),
        (1000, True, 192, 640),
    ],
)
def test_sparse_index_kpool_uses_internal_prefill_checkpoint(
    prompt_len, has_internal_checkpoint, checkpoint_alignment, expected_tokens
):
    scheduler = _scheduler(is_kv_consumer=None, uses_sparse_index_kpool=True)
    scheduler.block_size = scheduler.cache_config.block_size = scheduler.hash_block_size = 640
    scheduler.use_eagle = scheduler.use_eagle_block_drop = False
    scheduler.mamba_has_prefill_checkpoint_blocks = has_internal_checkpoint
    scheduler.mamba_prefill_checkpoint_alignment = checkpoint_alignment
    request = _request(num_computed_tokens=0, num_prompt_tokens=prompt_len, num_tokens=prompt_len)

    assert _mamba_block_aligned_split(scheduler, request, num_new_tokens=prompt_len) == expected_tokens


def test_sparse_index_kpool_chunked_prefill_with_internal_checkpoint():
    scheduler = _scheduler(is_kv_consumer=None, uses_sparse_index_kpool=True)
    scheduler.block_size = scheduler.cache_config.block_size = scheduler.hash_block_size = 640
    scheduler.use_eagle = scheduler.use_eagle_block_drop = False
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_prefill_checkpoint_alignment = 64

    # Non-final chunk stays block-aligned; final chunk skips the extra split via internal checkpoint.
    first_chunk = _request(num_computed_tokens=0, num_prompt_tokens=3000, num_tokens=3000)
    assert _mamba_block_aligned_split(scheduler, first_chunk, num_new_tokens=2048) == 1920

    final_chunk = _request(num_computed_tokens=1920, num_prompt_tokens=3000, num_tokens=3000)
    assert _mamba_block_aligned_split(scheduler, final_chunk, num_new_tokens=1080) == 1080

    scheduler.mamba_has_prefill_checkpoint_blocks = False
    assert _mamba_block_aligned_split(scheduler, final_chunk, num_new_tokens=1080) == 640


@pytest.mark.parametrize(
    ("has_internal_checkpoint", "checkpoint_alignment", "expected_tokens"),
    [(False, 1, 32), (True, 1, 33), (True, 64, 32)],
)
def test_consumer_uses_internal_checkpoint_only_when_export_is_valid(
    has_internal_checkpoint, checkpoint_alignment, expected_tokens
):
    scheduler = _scheduler(is_kv_consumer=True)
    scheduler.block_size = scheduler.cache_config.block_size = scheduler.hash_block_size = 16
    scheduler.use_eagle = scheduler.use_eagle_block_drop = False
    scheduler.mamba_has_prefill_checkpoint_blocks = has_internal_checkpoint
    scheduler.mamba_prefill_checkpoint_alignment = checkpoint_alignment
    request = _request(num_computed_tokens=16, num_prompt_tokens=49, num_tokens=49)

    # A valid backend checkpoint exports state at 48 inside this final query.
    # Without that export, scheduling must stop at 48 before the final token.
    assert _mamba_block_aligned_split(scheduler, request, num_new_tokens=33) == expected_tokens


def test_patch_is_registered_with_upstream_signature():
    registered = scheduler_module.Scheduler._mamba_block_aligned_split
    # The producer/standalone EAGLE-backoff suppression is applied inline
    # inside _mamba_block_aligned_split; no separate wrapper remains.
    assert registered is _mamba_block_aligned_split
    assert inspect.signature(_mamba_block_aligned_split) == inspect.signature(_original_mamba_block_aligned_split)


# ---------------------------------------------------------------------------
# Inline producer/standalone suppression: the drop knobs are cleared for the
# duration of the upstream call and restored afterwards. The original is
# monkeypatched so the observed knobs are version-independent.
# ---------------------------------------------------------------------------


def _fake_original_recording(observed: dict):
    def _fake_original(self, request, num_new_tokens, nlc=0, nec=0):
        observed["use_eagle"] = self.use_eagle
        observed["use_eagle_block_drop"] = getattr(self, "use_eagle_block_drop", None)
        return 42

    return _fake_original


def test_producer_clears_drop_knobs_around_upstream_call(monkeypatch):
    monkeypatch.setattr(mod, "vllm_version_is", lambda _: True)
    observed: dict[str, bool | None] = {}
    monkeypatch.setattr(mod, "_original_mamba_block_aligned_split", _fake_original_recording(observed))
    scheduler = _scheduler(is_kv_consumer=False, is_kv_producer=True)
    result = _mamba_block_aligned_split(scheduler, _request(), num_new_tokens=8)
    assert result == 42
    # The original sees the EAGLE drop disabled...
    assert observed == {"use_eagle": False, "use_eagle_block_drop": False}
    # ...and the scheduler's own knobs are restored afterwards.
    assert scheduler.use_eagle is True
    assert scheduler.use_eagle_block_drop is True


def test_standalone_clears_drop_knobs_around_upstream_call(monkeypatch):
    monkeypatch.setattr(mod, "vllm_version_is", lambda _: True)
    observed: dict[str, bool | None] = {}
    monkeypatch.setattr(mod, "_original_mamba_block_aligned_split", _fake_original_recording(observed))
    scheduler = _scheduler(is_kv_consumer=None)
    result = _mamba_block_aligned_split(scheduler, _request(), num_new_tokens=8)
    assert result == 42
    assert observed == {"use_eagle": False, "use_eagle_block_drop": False}
    assert scheduler.use_eagle is True
    assert scheduler.use_eagle_block_drop is True


def test_consumer_keeps_drop_knobs_around_upstream_call(monkeypatch):
    observed: dict[str, bool | None] = {}
    monkeypatch.setattr(mod, "_original_mamba_block_aligned_split", _fake_original_recording(observed))
    # Decode consumer with a computed prefix: the verifier window is preserved
    # by the early return, the original is never reached.
    scheduler = _scheduler(is_kv_consumer=True)
    result = _mamba_block_aligned_split(scheduler, _request(), num_new_tokens=8)
    assert result == 8
    assert observed == {}

    # Cold kv_both prefill reaches the original with the knobs untouched.
    scheduler = _scheduler(is_kv_consumer=True, is_kv_producer=True)
    result = _mamba_block_aligned_split(
        scheduler,
        _request(num_computed_tokens=0),
        num_new_tokens=8,
    )
    assert result == 42
    assert observed == {"use_eagle": True, "use_eagle_block_drop": True}


def test_producer_restores_drop_knobs_on_exception(monkeypatch):
    def _boom(self, request, num_new_tokens, nlc=0, nec=0):
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "_original_mamba_block_aligned_split", _boom)
    scheduler = _scheduler(is_kv_consumer=False, is_kv_producer=True)
    with pytest.raises(RuntimeError, match="boom"):
        _mamba_block_aligned_split(scheduler, _request(), num_new_tokens=8)
    assert scheduler.use_eagle is True
    assert scheduler.use_eagle_block_drop is True


def test_producer_handles_missing_drop_attributes(monkeypatch):
    monkeypatch.setattr(
        mod,
        "_original_mamba_block_aligned_split",
        lambda self, request, num_new_tokens, nlc=0, nec=0: 42,
    )
    scheduler = _scheduler(is_kv_consumer=False, is_kv_producer=True)
    del scheduler.use_eagle
    del scheduler.use_eagle_block_drop
    result = _mamba_block_aligned_split(scheduler, _request(), num_new_tokens=8)
    assert result == 42
    assert not hasattr(scheduler, "use_eagle")
    assert not hasattr(scheduler, "use_eagle_block_drop")


@pytest.mark.parametrize(
    ("start", "prompt", "width", "expected"),
    [
        (11776, 14757, 2981, 2944),  # Save the fifth page before the suffix.
        (11776, 14720, 2944, 2944),  # The previous replay checkpoint is already available.
        (14720, 14757, 37, 37),  # Finish prefill after materializing its checkpoint.
        (14756, 14757, 6, 6),  # Preserve the speculative verifier window.
    ],
)
@pytest.mark.parametrize("backend", ["mooncake", "memcache"])
def test_sparse_ascend_store_materializes_bulk_replay_checkpoint(start, prompt, width, expected, backend):
    scheduler = _scheduler(is_kv_consumer=True, is_kv_producer=True, uses_sparse_index_kpool=True)
    transfer = scheduler.vllm_config.kv_transfer_config
    transfer.kv_connector = "AscendStoreConnector"
    transfer.kv_role = "kv_both"
    transfer.get_from_extra_config = {"backend": backend}.get
    scheduler.block_size = 2944
    request = _request(num_computed_tokens=start, num_prompt_tokens=prompt, num_tokens=prompt)
    assert _mamba_block_aligned_split(scheduler, request, num_new_tokens=width) == expected
