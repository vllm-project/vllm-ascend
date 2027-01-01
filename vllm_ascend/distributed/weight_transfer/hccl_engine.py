# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCCL adapters for upstream vLLM's dense NCCL weight-transfer engines.

Workers reuse the upstream reload lifecycle and load planner for dense HCCL
updates. The trainer passes the source metadata during the initial handshake.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from typing_extensions import Self
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.nccl_common import worker_init_payload
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
    NCCLWeightTransferUpdateInfo,
)

from vllm_ascend.distributed.weight_transfer import hccl_common
from vllm_ascend.distributed.weight_transfer.hccl_common import (
    HCCLWeightTransferInitInfo,
    _validate_packed_params,
)
from vllm_ascend.distributed.weight_transfer.packed_tensor import (
    DEFAULT_PACKED_BUFFER_SIZE_BYTES,
    DEFAULT_PACKED_NUM_BUFFERS,
    packed_broadcast_consumer,
    packed_broadcast_producer,
)
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator


try:
    from vllm.distributed.weight_transfer.nccl_common import (
        build_manifest,
        check_manifest,
        metadata_payload,
        parse_metadata,
    )
except ImportError:
    # TODO: Drop the private helpers and local decoder once the oldest supported
    # vLLM exposes the manifest API in nccl_common (missing in v0.36.0).
    from vllm.distributed.weight_transfer.nccl_engine import _check_manifest as check_manifest
    from vllm.distributed.weight_transfer.nccl_engine import _manifest as build_manifest
    from vllm.distributed.weight_transfer.nccl_engine import _metadata_payload as metadata_payload

    def parse_metadata(payload: list[tuple[str, str, list[int]]]) -> list[ParamMeta]:
        return [ParamMeta(name, getattr(torch, dtype), tuple(shape)) for name, dtype, shape in payload]


@dataclass
class HCCLTrainerInitInfo(NCCLTrainerInitInfo):
    """Upstream trainer contract, including packed transfers by default."""

    backend: ClassVar[str] = "hccl"

    def __post_init__(self) -> None:
        _validate_packed_params(self)


@dataclass
class HCCLWeightTransferUpdateInfo(NCCLWeightTransferUpdateInfo):
    """Upstream metadata plus the legacy per-update packed wire params."""

    packed: bool | None = None
    packed_buffer_size_bytes: int | None = None
    packed_num_buffers: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_packed_params(self)
        for name in self.dtype_names:
            if not isinstance(getattr(torch, name, None), torch.dtype):
                raise ValueError(f"unknown torch dtype name {name!r}")


class HCCLWeightTransferEngine(NCCLWeightTransferEngine):
    """Inherit the reload lifecycle; adapt the rendezvous and the NPU data plane."""

    if TYPE_CHECKING:
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    init_info_cls = HCCLWeightTransferInitInfo
    update_info_cls = HCCLWeightTransferUpdateInfo
    # Tests and alternate HCCL transports can swap the group constructor.
    _stateless_init_process_group = staticmethod(hccl_common.stateless_init_process_group)

    def init_transfer_engine(self, init_info: HCCLWeightTransferInitInfo) -> None:  # type: ignore[override]
        """Open the trainer<->worker HCCL group and remember the wire params.

        The init info stays around so `_wire_params` can tell "fixed at init"
        from "left to the update", which is what legacy trainers rely on.
        """
        self.shutdown()
        # v0.32 has no metadata cache in the parent; initialize it here for both
        # versions and never reuse metadata across transfer sessions.
        self._last_hccl_update_info: dict[torch.nn.Module, HCCLWeightTransferUpdateInfo] = {}
        if init_info.world_size < 2:
            raise ValueError("HCCL weight transfer requires at least one trainer and one worker")
        self._init_info = init_info
        # Preserve the parent's handshake attributes, resetting omitted values
        # on re-init. _wire_params still supports legacy per-update overrides.
        self.packed = init_info.packed if init_info.packed is not None else False
        self.packed_buffer_size_bytes = (
            init_info.packed_buffer_size_bytes
            if init_info.packed_buffer_size_bytes is not None
            else DEFAULT_PACKED_BUFFER_SIZE_BYTES
        )
        self.packed_num_buffers = (
            init_info.packed_num_buffers if init_info.packed_num_buffers is not None else DEFAULT_PACKED_NUM_BUFFERS
        )
        # Unique rank across data-parallel groups; the trainer occupies the
        # ranks before `rank_offset`.
        parallel = self.parallel_config
        rank = parallel.data_parallel_index * parallel.world_size + parallel.rank + init_info.rank_offset
        with torch.npu.device(self.device):
            group = self._stateless_init_process_group(
                init_info.master_address,
                init_info.master_port,
                rank,
                init_info.world_size,
                device=torch.accelerator.current_device_index(),
            )
            self.model_update_group = group

        # A refusal must reach the trainer after rendezvous, before start_reload
        # changes the live model. The inherited start_weight_update builds the plan.
        if init_info.use_load_plan:
            try:
                from vllm.model_executor.model_loader.reload import check_plannable

                if not init_info.metadata:
                    raise ValueError("HCCL use_load_plan requires metadata from the trainer")
                check_plannable(self._default_model)
                self._plan_metadata = parse_metadata(init_info.metadata)
                self._plan_manifest = build_manifest(self._plan_metadata)
                # Only the wire options are needed after parsing the manifest.
                self._init_info = copy(init_info)
                self._init_info.metadata = None
            except Exception:
                self.shutdown()
                raise

    def _wire_params(self, update: HCCLWeightTransferUpdateInfo) -> dict[str, Any]:
        """Resolve the packed wire params for one update.

        A value fixed at init wins and rejects a conflicting update; otherwise
        the update's value (legacy trainer) or the backend default applies.
        """
        params: dict[str, Any] = dict(
            packed=False,
            packed_buffer_size_bytes=DEFAULT_PACKED_BUFFER_SIZE_BYTES,
            packed_num_buffers=DEFAULT_PACKED_NUM_BUFFERS,
        )
        for name in params:
            fixed, requested = getattr(self._init_info, name), getattr(update, name)
            if fixed is not None and requested is not None and fixed != requested:
                raise ValueError(
                    f"HCCL update `{name}` conflicts with the value fixed at init: init={fixed!r}, update={requested!r}"
                )
            if fixed is not None or requested is not None:
                params[name] = fixed if fixed is not None else requested
        return params

    def receive_weights(self, update_info: HCCLWeightTransferUpdateInfo) -> None:  # type: ignore[override]
        """Receive a checkpoint update, using the target's plan when available."""
        if self.model_update_group is None:
            raise RuntimeError("HCCL weight transfer not initialized. Call init_transfer_engine() first.")
        params = self._wire_params(update_info)
        model = self.model
        load_weights = model.load_weights
        plan = self._plan
        if plan is not None and model is not self._default_model:
            plan = None
        if plan is not None:
            from vllm.model_executor.model_loader.reload import load_planned

            if update_info.src != 0:
                raise ValueError(f"HCCL load plans require src=0, got {update_info.src}")
            # Validate new metadata before caching it. Empty updates reuse a validated set.
            if update_info.names:
                assert self._plan_manifest is not None
                check_manifest(
                    self._plan_manifest,
                    (
                        (name, getattr(torch, dtype), shape)
                        for name, dtype, shape in zip(update_info.names, update_info.dtype_names, update_info.shapes)
                    ),
                )
            load_weights = partial(load_planned, model, plan)

        # Upstream main omits unchanged metadata after the first update. Keep
        # the cache model-specific, while resolving this round's wire params
        # above independently of the cached parameter metadata.
        if update_info.names:
            self._last_hccl_update_info[self.model] = update_info
        else:
            update_info = self._last_hccl_update_info.get(self.model, update_info)

        # The worker is handed an explicit NPU device, so bind it before touching
        # any stream: the packed helpers resolve the ambient device.
        with torch.npu.device(self.device):
            metadata = zip(update_info.names, update_info.shapes, update_info.dtype_names)
            if params["packed"]:
                packed_broadcast_consumer(
                    iterator=((name, (shape, getattr(torch, dtype))) for name, shape, dtype in metadata),
                    group=self.model_update_group,
                    src=0,
                    post_unpack_func=load_weights,
                    load_plan=plan,
                    buffer_size_bytes=params["packed_buffer_size_bytes"],
                    num_buffers=params["packed_num_buffers"],
                )
            else:
                for name, shape, dtype in metadata:
                    weight = torch.empty(shape, dtype=getattr(torch, dtype), device=self.device)
                    self.model_update_group.broadcast(weight, src=0, stream=torch.npu.current_stream())
                    load_weights([(name, weight)])

    def update_weights(self, update_info: dict[str, Any]) -> None:
        """Run the inherited wrapper on the worker's assigned NPU."""
        # The inherited wrapper synchronizes the ambient device at the end.
        with torch.npu.device(self.device):
            super().update_weights(update_info)

    def shutdown(self) -> None:
        # The plan holds views of live parameters for this transfer session.
        self._plan = self._plan_metadata = self._plan_manifest = None
        # PyHcclCommunicator releases its comm through `close()`, not `destroy()`.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is not None:
            group.close()


class HCCLTrainerWeightTransferEngine(NCCLTrainerWeightTransferEngine):
    """Reuse upstream's send orchestration and metadata checks, not its CUDA calls."""

    init_info_cls = HCCLTrainerInitInfo

    if TYPE_CHECKING:
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource,
        is_sender: bool = True,
        device: torch.device | None = None,
        packed: bool = True,
        packed_buffer_size_bytes: int = DEFAULT_PACKED_BUFFER_SIZE_BYTES,
        packed_num_buffers: int = DEFAULT_PACKED_NUM_BUFFERS,
    ) -> None:
        super().__init__(
            client=client,
            source=source,
            is_sender=is_sender,
            packed=packed,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
            packed_num_buffers=packed_num_buffers,
        )
        if device is None:
            index = torch.accelerator.current_device_index()
            if index is None:
                raise ValueError("HCCL trainer requires a current NPU device")
            device = torch.device("npu", index)
        self.device = device
        self.model_update_group = None
        self._state = "ready"

    # Mirror NCCLTrainerWeightTransferEngine.trainer_init orchestration until
    # upstream exposes a hook for the endpoint opener and worker init-info type.
    @classmethod
    def trainer_init(  # type: ignore[override]
        cls,
        init_info: HCCLTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        if source is None:
            raise ValueError("HCCL trainer weight transfer requires a WeightSource.")
        if init_info.world_size < 2:
            raise ValueError("HCCL trainer weight transfer requires at least one worker")
        engine = cls(
            client=client,
            source=source,
            is_sender=init_info.is_sender,
            packed=init_info.packed,
            packed_buffer_size_bytes=init_info.packed_buffer_size_bytes,
            packed_num_buffers=init_info.packed_num_buffers,
        )
        if not vllm_version_is("0.36.0"):
            engine._apply_pause_config(init_info)
        plan_meta = source.metadata if init_info.use_load_plan else None
        if plan_meta is not None:
            # Check the same sender constraint at handshake and on each send.
            cls._broadcast_plan(plan_meta)
            engine._plan_manifest = build_manifest(plan_meta)
        # Only the sender joins the trainer-to-worker group and drives the
        # inference side; the other trainer ranks just join the trainer-side
        # collectives in `_broadcast`.
        if not engine.is_sender:
            return engine
        # Upstream's `NCCLTrainerInitInfo` has no `rank_offset`: the single
        # trainer sender is rank 0, so the workers start at rank 1.
        worker_init_info = HCCLWeightTransferInitInfo(
            master_address=init_info.master_address,
            master_port=init_info.master_port,
            rank_offset=1,
            world_size=init_info.world_size,
            use_load_plan=init_info.use_load_plan,
            metadata=metadata_payload(plan_meta) if plan_meta is not None else None,
            packed=init_info.packed,
            packed_buffer_size_bytes=init_info.packed_buffer_size_bytes,
            packed_num_buffers=init_info.packed_num_buffers,
        )
        # The worker-side init blocks inside the HCCL rendezvous, so drive the
        # RPC on a side thread while this rank opens rank 0.
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            # Keep the HCCL warmup collective separate from live inference.
            with nullcontext() if vllm_version_is("0.36.0") else engine._pause_for_init():
                future = executor.submit(client.init_weight_transfer_engine, worker_init_payload(worker_init_info))
                engine.model_update_group = hccl_common.trainer_init(init_info, rank=init_info.rank)
                future.result()
        except BaseException:
            with suppress(Exception):
                engine.shutdown()
            raise
        finally:
            executor.shutdown(wait=False)
        return engine

    @staticmethod
    def _broadcast_plan(meta: list[ParamMeta]) -> tuple[list[int], list[tuple[int, list[ParamMeta]]]]:
        # The manifest covers names, shapes and dtypes. Ownership can still change.
        ranks, slices = NCCLTrainerWeightTransferEngine._broadcast_plan(meta)
        if ranks != [0]:
            raise ValueError("HCCL requires trainer rank 0 as the first owner of every parameter")
        return ranks, slices

    def send_weights(self) -> None:
        """Drive one round trip through upstream, refusing a dead group.

        A failed round trip leaves the HCCL group unusable, so the engine
        refuses further sends instead of hanging on a peer that never arrives.
        """
        if self._state != "ready":
            raise RuntimeError(f"HCCL trainer is {self._state}; create a new engine before sending again")
        try:
            super().send_weights()
        except BaseException:
            self._state = "failed"
            with suppress(Exception):
                self._release_group()
            raise

    def _broadcast(self, meta: list[ParamMeta], src: int) -> None:  # type: ignore[misc]
        """Broadcast one update slice from the single HCCL trainer sender.

        Upstream calls `_broadcast(meta, src)` once per broadcasting rank.
        HCCL keeps a single sender at group rank 0, which also drives the
        worker RPC in `_send_update`.
        """
        with torch.npu.device(self.device):
            if not self.is_sender:
                # Non-sender trainer ranks hold no HCCL communicator. They
                # still have to replay the source so the trainer-side
                # gather (an FSDP `full_tensor()`, say) keeps every rank in
                # the collective; only the rank-0 sender ships weights.
                source = self.source
                if source is not None:
                    for _ in source.iter_full():
                        pass
                return
            if self.model_update_group is None:
                raise RuntimeError("HCCL trainer communicator is not initialized")
            if src != 0:
                raise RuntimeError(f"HCCL weight transfer has a single trainer sender at group rank 0, got {src}.")
            assert self.source is not None
            pairs = self._checked_iter(self.source, meta)
            if self.packed:
                packed_broadcast_producer(
                    iterator=pairs,
                    group=self.model_update_group,
                    src=0,
                    post_iter_func=lambda item: item[1].detach().to(self.device).contiguous(),
                    buffer_size_bytes=self.packed_buffer_size_bytes,
                    num_buffers=self.packed_num_buffers,
                )
            else:
                stream = torch.npu.current_stream()
                for _name, tensor in pairs:
                    send = tensor.detach().to(self.device).contiguous()
                    self.model_update_group.broadcast(send, src=0, stream=stream)
                    # Keep the staging storage alive until HCCL has read it.
                    stream.synchronize()

    def _post_send_sync(self) -> None:
        """Wait for this rank's transfer work to land before returning."""
        if torch.npu.is_available():
            with torch.npu.device(self.device):
                torch.npu.current_stream().synchronize()

    def _release_group(self) -> None:
        # HCCL counterpart of NCCLTrainerWeightTransferEngine.shutdown: close
        # the communicator explicitly before dropping the reference.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is not None:
            group.close()

    def shutdown(self) -> None:
        self._state = "closed"
        self._release_group()
