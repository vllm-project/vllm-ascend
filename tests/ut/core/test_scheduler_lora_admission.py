# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from vllm import SamplingParams
from vllm.config import LoRAConfig
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_model_runner_output
from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBScheduler
from vllm_ascend.core.recompute_scheduler import RecomputeScheduler
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler

PROMPT_LENGTH = 32
IMAGE_LENGTH = 8


def _scheduler(scheduler_cls: type[Scheduler], *, max_loras: int, pp_size: int = 1) -> Scheduler:
    config = make_dyntra_test_config(block_size=16)
    config.lora_config = LoRAConfig(max_loras=max_loras)
    config.parallel_config.pipeline_parallel_size = pp_size
    config.parallel_config.data_parallel_size = 2
    config.scheduler_config.async_scheduling = False
    config.cache_config.enable_prefix_caching = False
    config.additional_config = {
        "scheduler_config": {
            "dyntra_lb_config": {"enabled": scheduler_cls is DyntraLBScheduler},
            "recompute_scheduler_enable": scheduler_cls is RecomputeScheduler,
            "enable_balance_scheduling": scheduler_cls is BalanceScheduler,
        }
    }
    if scheduler_cls is BalanceScheduler:
        config.kv_transfer_config = None
    else:
        config.kv_transfer_config.kv_role = "kv_consumer"
    return create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls)


def _request(name: str, adapter_id: int, image_offsets: tuple[int, ...] = ()) -> Request:
    return Request(
        request_id=name,
        prompt_token_ids=[1] * PROMPT_LENGTH,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        lora_request=LoRARequest(str(adapter_id), adapter_id, f"/adapter/{adapter_id}"),
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=f"{name}-{offset}",
                mm_position=PlaceholderRange(offset=offset, length=IMAGE_LENGTH),
            )
            for offset in image_offsets
        ],
    )


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, RecomputeScheduler, BalanceScheduler])
def test_running_lora_awaiting_pipeline_output(scheduler_cls):
    scheduler = _scheduler(scheduler_cls, max_loras=1, pp_size=2)
    first, waiting, shared = _request("first", 1), _request("waiting", 2), _request("shared", 1)
    scheduler.add_request(first)
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {"first": PROMPT_LENGTH}

    scheduler.add_request(waiting)
    scheduler.add_request(shared)
    assert scheduler.schedule().num_scheduled_tokens == {"shared": PROMPT_LENGTH}
    assert waiting.status == RequestStatus.WAITING

    scheduler.update_from_output(prefill, create_model_runner_output([first]))
    assert scheduler.schedule().num_scheduled_tokens == {"first": 1}
    scheduler.finish_requests([first.request_id, shared.request_id], RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().num_scheduled_tokens == {"waiting": PROMPT_LENGTH}


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, RecomputeScheduler, BalanceScheduler])
def test_running_lora_skipped_for_encoder_budget(scheduler_cls):
    scheduler = _scheduler(scheduler_cls, max_loras=2)
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=4 * IMAGE_LENGTH)
    scheduler.max_num_encoder_input_tokens = IMAGE_LENGTH
    first = _request("first", 1, (0, 16))
    skipped = _request("skipped", 2, (8,))
    waiting = _request("waiting", 3)
    scheduler.add_request(first)
    scheduler.add_request(skipped)
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {"first": 16, "skipped": 8}
    scheduler.update_from_output(prefill, ModelRunnerOutput(req_ids=["first", "skipped"], sampled_token_ids=[[], []]))

    # The first request consumes the encoder budget again. The second still
    # owns its adapter while it waits to encode its image on the next step.
    scheduler.add_request(waiting)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"first": 16}
    assert waiting.status == RequestStatus.WAITING
    scheduler.update_from_output(output, create_model_runner_output([first]))
    assert scheduler.schedule().num_scheduled_tokens == {"first": 1, "skipped": 24}
