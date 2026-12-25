# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


# Scoped to the current NPU runner's initialization, including nested calls.
INITIALIZING_RUNNER: ContextVar["NPUModelRunner | None"] = ContextVar("ascend_kv_runner", default=None)


@contextmanager
def kv_cache_runner(runner: "NPUModelRunner"):
    """Limit the Core allocation and connector adapters to this runner initialization."""
    token = INITIALIZING_RUNNER.set(runner)
    try:
        yield
    finally:
        INITIALIZING_RUNNER.reset(token)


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


class MambaCopyKVConnector(KVConnector):
    """Keep Mamba bulk copies between synchronous KV loads and forward.

    Wrap only this runner's connector. In particular, do not mutate the
    upstream class or the shared no-op connector used during profiling.
    """

    def __init__(self, connector: KVConnector, copy_mamba_state: Callable[[], None]) -> None:
        self._connector = connector
        self._copy_mamba_state = copy_mamba_state

    def pre_forward(self, scheduler_output: "SchedulerOutput", *args: Any, **kwargs: Any) -> None:
        self._connector.pre_forward(scheduler_output, *args, **kwargs)
        self._copy_mamba_state()

    def finish_forward(self) -> None:
        self._connector.finish_forward()

    def finalize_step(self) -> None:
        self._connector.finalize_step()

    def post_forward(self, finished_req_ids: set[str], *args: Any, **kwargs: Any) -> "KVConnectorOutput | None":
        return self._connector.post_forward(finished_req_ids, *args, **kwargs)

    def no_forward(self, scheduler_output: "SchedulerOutput") -> "ModelRunnerOutput":
        # No state preprocessing or model execution on this path.
        return self._connector.no_forward(scheduler_output)

    def set_disabled(self, disabled: bool) -> None:
        self._connector.set_disabled(disabled)

    def reset_capture_state(self) -> None:
        self._connector.reset_capture_state()


class C8VScaleKVConnector(KVConnector):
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
        self._connector = connector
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
        self._connector.pre_forward(scheduler_output, *args, **kwargs)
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

    def finish_forward(self) -> None:
        self._connector.finish_forward()

    def finalize_step(self) -> None:
        self._connector.finalize_step()

    def post_forward(self, finished_req_ids: set[str], *args: Any, **kwargs: Any) -> "KVConnectorOutput | None":
        return self._connector.post_forward(finished_req_ids, *args, **kwargs)

    def no_forward(self, scheduler_output: "SchedulerOutput") -> "ModelRunnerOutput":
        return self._connector.no_forward(scheduler_output)

    def set_disabled(self, disabled: bool) -> None:
        self._connector.set_disabled(disabled)

    def reset_capture_state(self) -> None:
        self._connector.reset_capture_state()
