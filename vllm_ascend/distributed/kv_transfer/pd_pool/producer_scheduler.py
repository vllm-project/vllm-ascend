# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Handle producer lease failures before Core constructs the prefill response."""

from typing import TYPE_CHECKING

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDMetadata, PoolPDWorkerMetadata


def _has_pool_producer(config: KVTransferConfig) -> bool:
    if config.kv_connector == "MultiConnector":
        return any(
            _has_pool_producer(KVTransferConfig(**child))
            for child in config.kv_connector_extra_config.get("connectors", ())
        )
    return config.kv_connector == "LayerwisePoolConnector" and config.is_kv_producer


def configure_producer_scheduler(config) -> None:
    if not _has_pool_producer(config.kv_transfer_config):
        return
    scheduler = config.scheduler_config
    base = scheduler.get_scheduler_cls()
    if issubclass(base, PoolPDProducerSchedulerMixin):
        return
    if base not in (Scheduler, AsyncScheduler):
        raise ValueError(
            "A custom scheduler used with a pool PD producer must inherit PoolPDProducerSchedulerMixin "
            "before its scheduler base class to handle handoff failures before response construction"
        )
    selected = PoolPDProducerAsyncScheduler if base is AsyncScheduler else PoolPDProducerScheduler
    scheduler.scheduler_cls = f"{selected.__module__}.{selected.__name__}"


def _failed_handoffs(connector, scheduled, worker_meta):
    if isinstance(scheduled, MultiKVConnectorMetadata):
        failed = set()
        for i, (child, child_step) in enumerate(zip(connector.sub_connectors, scheduled.metadata, strict=True)):
            child_result = worker_meta.metadata[i] if worker_meta is not None else None
            failed.update(_failed_handoffs(child, child_step, child_result))
        return failed
    failed = set(worker_meta.failed_handoffs) if isinstance(worker_meta, PoolPDWorkerMetadata) else set()
    if isinstance(scheduled, PoolPDMetadata) and scheduled.tails:
        tails = [req.request_id for req in scheduled.tails if req.handoff_ttl_s]
        ready = worker_meta.ready_ranks if isinstance(worker_meta, PoolPDWorkerMetadata) else {}
        failed.update(rid for rid in tails if ready.get(rid, 0) != connector.scheduler.producer_rank_mask)
    return failed


if TYPE_CHECKING:
    # The concrete scheduler supplies the next implementation in the runtime MRO.
    from vllm.v1.core.sched.scheduler import Scheduler as _ProducerSchedulerBase
else:
    _ProducerSchedulerBase = object


class PoolPDProducerSchedulerMixin(_ProducerSchedulerBase):
    def update_from_output(self, scheduler_output, model_runner_output):
        # Core calls update_connector_output after it has built terminal outputs.
        # Use its scheduler extension point on the producer engine only.
        output = model_runner_output.kv_connector_output
        worker_meta = output.kv_connector_worker_meta if output is not None else None
        failed_ids = _failed_handoffs(self.connector, scheduler_output.kv_connector_metadata, worker_meta)
        failed = self.finish_requests(failed_ids, RequestStatus.FINISHED_ERROR) if failed_ids else ()
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        for req in failed:
            client = outputs.setdefault(req.client_index, EngineCoreOutputs())
            client.outputs.append(
                EngineCoreOutput(
                    request_id=req.request_id,
                    new_token_ids=[],
                    finish_reason=req.get_finished_reason(),
                    events=req.take_events(),
                    trace_headers=req.trace_headers,
                )
            )
        return outputs


class PoolPDProducerScheduler(PoolPDProducerSchedulerMixin, Scheduler):
    pass


class PoolPDProducerAsyncScheduler(PoolPDProducerSchedulerMixin, AsyncScheduler):
    pass
