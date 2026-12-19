# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


def kv_connector_tree(connector: Any) -> Iterator[Any]:
    """Include connectors nested in a vLLM MultiConnector."""
    yield connector
    for child in getattr(connector, "sub_connectors", ()):
        yield from kv_connector_tree(child)


def needs_mamba_state_copy_after_load(connector: Any) -> bool:
    """Check whether any connector requires Mamba copying after its KV load."""
    return any(getattr(child, "requires_mamba_state_copy_after_load", False) for child in kv_connector_tree(connector))


def maybe_wrap_c8_v_scale_connector(model_runner: Any, kv_cache_config: "KVCacheConfig", transfer_config: Any) -> None:
    """Install V-scale restoration for MRv2 Mooncake Pull consumers."""
    from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    if (
        not isinstance(model_runner, NPUModelRunner)
        or transfer_config is None
        or not transfer_config.is_kv_consumer
        or not has_kv_transfer_group()
    ):
        return
    if any(isinstance(connector, MooncakePullConnector) for connector in kv_connector_tree(get_kv_transfer_group())):
        wrapper = C8VScaleKVConnector(
            model_runner.kv_connector, kv_cache_config, model_runner.compilation_config.static_forward_context
        )
        if wrapper.requires_restore:
            model_runner.kv_connector = wrapper


class _ForwardingKVConnector(KVConnector):
    """Base wrapper that delegates the full vLLM MRv2 KVConnector contract."""

    def __init__(self, connector: KVConnector) -> None:
        self._connector = connector

    @property
    def requires_step_completion(self) -> bool:
        return getattr(self._connector, "requires_step_completion", False)

    @requires_step_completion.setter
    def requires_step_completion(self, value: bool) -> None:
        setattr(self._connector, "requires_step_completion", value)

    def handle_preemptions(self, scheduler_output: "SchedulerOutput") -> None:
        self._connector.handle_preemptions(scheduler_output)

    def pre_forward(self, scheduler_output: "SchedulerOutput", *args: Any, **kwargs: Any) -> None:
        self._connector.pre_forward(scheduler_output, *args, **kwargs)

    def finish_forward(self) -> None:
        self._connector.finish_forward()

    def finalize_step(self) -> None:
        self._connector.finalize_step()

    def post_forward(self, finished_req_ids: set[str], *args: Any, **kwargs: Any) -> "KVConnectorOutput | None":
        return self._connector.post_forward(finished_req_ids, *args, **kwargs)

    def record_mrope_position_delta(self, req_id: str, delta: int) -> None:
        self._connector.record_mrope_position_delta(req_id, delta)

    def add_kv_checksums(self, output: Any) -> Any:
        return self._connector.add_kv_checksums(output)

    def no_forward(self, scheduler_output: "SchedulerOutput") -> "ModelRunnerOutput":
        # No state preprocessing or model execution on this path.
        return self._connector.no_forward(scheduler_output)

    def next_poll_time(self) -> float | None:
        return self._connector.next_poll_time()

    def poll(self) -> None:
        self._connector.poll()

    def transfer_results_taker(self) -> Callable[["ModelRunnerOutput"], None] | None:
        return self._connector.transfer_results_taker()

    def set_disabled(self, disabled: bool) -> None:
        self._connector.set_disabled(disabled)

    def reset_capture_state(self) -> None:
        self._connector.reset_capture_state()


class MambaCopyKVConnector(_ForwardingKVConnector):
    """Keep Mamba bulk copies between synchronous KV loads and forward.

    Wrap only this runner's connector. In particular, do not mutate the
    upstream class or the shared no-op connector used during profiling.
    """

    def __init__(self, connector: KVConnector, copy_mamba_state: Callable[[], None]) -> None:
        super().__init__(connector)
        self._copy_mamba_state = copy_mamba_state

    def pre_forward(self, scheduler_output: "SchedulerOutput", *args: Any, **kwargs: Any) -> None:
        super().pre_forward(scheduler_output, *args, **kwargs)
        self._copy_mamba_state()


class C8VScaleKVConnector(_ForwardingKVConnector):
    """Restore static C8 V scales after Pull admission and Mamba copies.

    Async Pull requests reach this hook only after their receive has completed.
    Wrapping the runner's connector keeps the restore before eager execution
    and FULL graph replay without modifying vLLM's shared connector class.
    """

    def __init__(
        self,
        connector: KVConnector,
        kv_cache_config: "KVCacheConfig",
        static_forward_context: dict[str, Any],
    ) -> None:
        super().__init__(connector)
        self._pages_by_group: dict[int, MXFPScalePages] = {}
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            layers = (static_forward_context[name] for name in group.layer_names if name in static_forward_context)
            pages = MXFPScalePages(layers, kv_cache_config.num_blocks)
            if pages.layouts:
                self._pages_by_group[group_id] = pages

    @property
    def requires_restore(self) -> bool:
        # QSA transfers its separate scale region. Only dense MXFP8 Pull
        # entries require filling scale tails after admission.
        return bool(self._pages_by_group)

    def pre_forward(self, scheduler_output: "SchedulerOutput", *args: Any, **kwargs: Any) -> None:
        super().pre_forward(scheduler_output, *args, **kwargs)
        self._restore(scheduler_output)

    def _restore(self, scheduler_output: "SchedulerOutput") -> None:
        """Restore untransferred V-scale tails on newly admitted Pull pages."""
        # A synchronous load on one request must not suppress restoration
        # for another request admitted after an asynchronous Pull.
        if not self._pages_by_group:
            return
        blocks_by_group: dict[int, set[int]] = {}
        for request in scheduler_output.scheduled_new_reqs:
            for group_id, blocks in enumerate(getattr(request, "block_ids", None) or ()):
                blocks_by_group.setdefault(group_id, set()).update(
                    block_id for block_id in (blocks or ()) if block_id is not None
                )
        if not blocks_by_group:
            return
        zeroed = set(scheduler_output.new_block_ids_to_zero or ())
        restore_blocks_by_group = {
            group_id: sorted(block_id for block_id in blocks - zeroed if block_id > 0)
            for group_id, blocks in blocks_by_group.items()
        }
        for group_id, pages in self._pages_by_group.items():
            block_ids = restore_blocks_by_group.get(group_id)
            if block_ids:
                pages.validate(block_ids)
                pages.refill(block_ids)
