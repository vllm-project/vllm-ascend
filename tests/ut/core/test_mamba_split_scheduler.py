# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    create_request,
    create_vllm_config,
)


def _make_scheduler(
    monkeypatch,
    tmp_path,
    scheduler_cls,
    *,
    has_mamba,
    cache_mode,
    budget,
    role="kv_both",
    speculative_method=None,
    num_speculative_tokens=2,
    eagle_block_drop=True,
    checkpoint_alignment=None,
):
    def finalize_config(**kwargs):
        # Set fixture inputs before VllmConfig resolves connector capabilities
        # and speculative lookahead. Avoid mutating derived config afterwards.
        spec = kwargs["speculative_config"]
        if spec is not None:
            spec.draft_model_config.hf_config.num_nextn_predict_layers = 1
            spec.disable_eagle_block_drop = not eagle_block_drop
        kwargs["model_config"].max_model_len = 128
        scheduler_config = kwargs["scheduler_config"]
        scheduler_config.max_model_len = 128
        scheduler_config.max_num_batched_tokens = budget
        scheduler_config.async_scheduling = scheduler_cls is AsyncScheduler
        cache_config = kwargs["cache_config"]
        cache_config.enable_prefix_caching = not has_mamba or cache_mode == "align"
        cache_config.num_gpu_blocks = 128
        kwargs["kv_transfer_config"] = (
            None if role is None else KVTransferConfig(kv_connector="MooncakeConnector", kv_role=role)
        )
        # Keep runtime reporting off the read-only source.
        kwargs["additional_config"] = {
            "runtime_config_path": str(tmp_path / "runtime_config.json"),
            "runtime_report_dir": str(tmp_path / "report"),
            "runtime_config_hot_reload": False,
        }
        return VllmConfig(**kwargs)

    with patch("tests.ut.distributed.kv_transfer.kv_connector_utils.VllmConfig", new=finalize_config):
        config = create_vllm_config(
            max_num_batched_tokens=128,
            block_size=16,
            speculative_method=speculative_method,
            num_speculative_tokens=num_speculative_tokens,
        )
    connector = MagicMock(spec=KVConnectorBase_V1)
    connector.requires_kv_delivery = False
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    monkeypatch.setattr(scheduler_module.KVConnectorFactory, "create_connector", lambda **kwargs: connector)

    groups = [
        KVCacheGroup.from_layers(
            {
                "attention": FullAttentionManager.layer_config(
                    AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
                )
            }
        )
    ]
    if has_mamba:
        groups.append(
            KVCacheGroup.from_layers(
                {
                    "state": MambaManager.layer_config(
                        MambaSpec(block_size=16, shapes=((1,),), dtypes=(torch.float32,)),
                        enable_prefix_caching=cache_mode == "align",
                        num_prefill_checkpoint_blocks=int(checkpoint_alignment is not None),
                        prefill_checkpoint_alignment=checkpoint_alignment,
                    )
                }
            )
        )
    kv_cache_config = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups)
    return scheduler_cls(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=16,
        structured_output_manager=StructuredOutputManager(config),
    )


@pytest.mark.parametrize(
    "drafts, threshold, prompt_len, has_mamba, cache_mode, shared, boundary, expected",
    [
        (k, limit, length, True, "align", False, 0, 1 if limit == k else k + 1)
        for k in (1, 2, 3, 4, 8)
        for limit in (0, k, k + 1)
        for length in (29, 30, 31, 32, 33, 36)
    ]
    + [
        pytest.param(3, 0, 32, False, "none", False, 0, 4, id="attention-only"),
        pytest.param(3, 0, 32, True, "none", False, 0, 4, id="prefix-cache-disabled"),
        pytest.param(3, 0, 32, True, "align", True, 32, 1, id="mandatory-prompt-checkpoint"),
        pytest.param(3, 0, 32, True, "align", True, 16, 4, id="earlier-checkpoint"),
        pytest.param(3, 0, 32, True, "align", False, 32, 4, id="checkpoint-disabled"),
    ],
)
def test_cached_final_token_preserves_full_draft_width(
    monkeypatch, tmp_path, drafts, threshold, prompt_len, has_mamba, cache_mode, shared, boundary, expected
):
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        RecomputeScheduler,
        has_mamba=has_mamba,
        cache_mode=cache_mode,
        budget=32,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=drafts,
    )
    if boundary:
        local_hit = scheduler._get_local_prefix_cache_hit

        def lookup(request, max_cache_hit_length):
            blocks, count, _, diverged = local_hit(request, max_cache_hit_length)
            return blocks, count, boundary, diverged

        monkeypatch.setattr(scheduler, "_get_local_prefix_cache_hit", lookup)
        monkeypatch.setattr(scheduler, "mamba_shared_prefix_checkpoint", shared)
    if not has_mamba or cache_mode != "align":
        monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", Mock(side_effect=AssertionError))
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    # Use the generic fixture connector, without a Mooncake-specific type.
    scheduler.connector.get_num_new_matched_tokens.return_value = (prompt_len - 1, False)
    request = create_request(5, num_tokens=prompt_len, block_size=16)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == expected
    assert output.scheduled_spec_decode_tokens.get(request.request_id, []) == [-1] * (expected - 1)
