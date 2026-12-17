# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Prefill-side worker: pushes NPU-computed KV to an upstream-vLLM GPU decoder."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    get_mooncake_bootstrap_addr,
    should_launch_bootstrap_server,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
    group_concurrent_contiguous,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.adapter import (
    MooncakeHeterogeneousXferAdapter,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.config import (
    ADVERTISE_HOST_KEY,
    BIND_ANY,
    BIND_HOST_KEY,
    DEFAULT_METADATA_POLL_INTERVAL_S,
    DEFAULT_METADATA_TIMEOUT_S,
    DEVICE_NAME_KEY,
    METADATA_POLL_INTERVAL_KEY,
    METADATA_TIMEOUT_KEY,
    PORT_OFFSET_KEY,
    RDMA_HOST_KEY,
    VERIFY_BUILD_KEY,
    extra_config_of,
    read_flag,
    read_number,
    read_str,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.metadata import (
    LayerMeta,
    MooncakeHeterogeneousConnectorMetadata,
    SendReq,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

# The bootstrap server may still be starting when the first rank registers.
_BOOTSTRAP_RETRIES = 30
_BOOTSTRAP_INTERVAL_S = 1.0
# Per-block attention cache view is (blocks, tokens, heads, dim).
_ATTENTION_CACHE_NDIM = 4
_HEAD_DIM_INDEX = 2
_SPLIT_CACHE_TENSORS = 2


class MooncakeHeterogeneousConnectorWorker(MooncakeBaseConnectorWorker):
    """Push KV computed on Ascend NPU to an upstream-vLLM GPU decoder."""

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig) -> None:
        extra_config = extra_config_of(vllm_config)
        # Resolved before super().__init__ because the base creates the engine.
        self._rdma_host = read_str(extra_config, RDMA_HOST_KEY)
        self._advertise_host = read_str(extra_config, ADVERTISE_HOST_KEY)
        self._device_name = read_str(extra_config, DEVICE_NAME_KEY)
        self._port_offset = read_number(extra_config, PORT_OFFSET_KEY, 0.0)
        self._metadata_timeout_s = read_number(extra_config, METADATA_TIMEOUT_KEY, DEFAULT_METADATA_TIMEOUT_S)
        self._metadata_poll_interval_s = read_number(
            extra_config, METADATA_POLL_INTERVAL_KEY, DEFAULT_METADATA_POLL_INTERVAL_S
        )
        self._verify_build = read_flag(extra_config, VERIFY_BUILD_KEY, True)
        if self._metadata_timeout_s <= 0 or self._metadata_poll_interval_s <= 0:
            raise ValueError("kv_connector_extra_config metadata timeouts must be positive.")
        super().__init__(vllm_config, engine_id, kv_cache_config)

        assert vllm_config.model_config is not None
        self.adapter_port = self.kv_transfer_config.kv_port + self.tp_rank + int(self._port_offset)
        self.adapter = MooncakeHeterogeneousXferAdapter(
            read_str(extra_config, BIND_HOST_KEY) or BIND_ANY,
            self.adapter_port,
        )
        self.layer_metadata: dict[str, LayerMeta] = {}
        self.bootstrap_server: MooncakeBootstrapServer | None = None
        self._transfer_to_request: dict[str, str] = {}
        self._completed: set[str] = set()
        self._failed: set[str] = set()
        # Merged staging buffers, kept alive until the async write that reads them finishes.
        self._staging: dict[str, list[torch.Tensor]] = {}
        logger.info("Initializing Mooncake heterogeneous worker %s", engine_id)

    @property
    def transfer_engine_host(self) -> str:
        return self._rdma_host or self.side_channel_host

    @property
    def advertise_host(self) -> str:
        return self._advertise_host or self.transfer_engine_host

    def _get_transfer_engine(self, device_name: str | None) -> Any:
        """Create the cross-vendor engine; only this connector asks for it."""
        return global_te.get_transfer_engine(
            self.transfer_engine_host,
            device_name=self._device_name or device_name,
            heterogeneous=True,
            verify_heterogeneous_build=self._verify_build,
        )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        """Reuse the shared registration, then publish the heterogeneous layout."""
        super().register_kv_caches(kv_caches)
        # Decode learns this node's addresses from the bootstrap server, so the
        # Mooncake V2 handshake payload is not used.
        self.xfer_handshake_metadata = None
        self._build_layer_metadata(kv_caches)
        self._validate_supported_specs()
        self.adapter.start()
        self._start_bootstrap()
        logger.info(
            "Mooncake heterogeneous worker ready: te_rpc_port=%d, adapter_port=%d, layers=%d",
            self.te_rpc_port,
            self.adapter_port,
            len(self.layer_metadata),
        )

    def _build_layer_metadata(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        for layer_name, cache_or_caches in kv_caches.items():
            descriptor = LayerMeta()
            for cache in as_kv_cache_tensors(cache_or_caches):
                descriptor.kv_caches_base_addr.append(cache.data_ptr())
                descriptor.block_len.append(cache.stride(0) * cache.element_size())
            self.layer_metadata[layer_name] = descriptor

    def _validate_supported_specs(self) -> None:
        """Reject cache types whose state this connector cannot address on Decode."""
        unsupported = [
            layer_name
            for layer_name, spec_index in self.layer_name_to_spec_index.items()
            if isinstance(self.kv_cache_specs[spec_index], MambaSpec)
        ]
        if unsupported:
            raise NotImplementedError(
                "MooncakeHeterogeneousConnector does not support Mamba/SSM state transfer; "
                f"unsupported layers: {unsupported[:4]}{'...' if len(unsupported) > 4 else ''}."
            )

    def _start_bootstrap(self) -> None:
        """Start the bootstrap server on rank 0 and register this rank's address.

        The server binds every interface because Decode reaches it through
        ``advertise_host``.
        """
        import httpx

        bootstrap_host, bootstrap_port = get_mooncake_bootstrap_addr(self.vllm_config)
        if should_launch_bootstrap_server(self.vllm_config):
            self.bootstrap_server = MooncakeBootstrapServer(BIND_ANY, bootstrap_port)
            self.bootstrap_server.start()
            logger.info("Mooncake heterogeneous bootstrap server started on %s:%d", BIND_ANY, bootstrap_port)

        worker_address = make_zmq_path("tcp", self.advertise_host, self.adapter_port)
        register_url = make_zmq_path("http", bootstrap_host, bootstrap_port) + "/register"
        payload = RegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
            tp_rank=self.tp_rank,
            pp_rank=0,
            addr=worker_address,
        )
        for _ in range(_BOOTSTRAP_RETRIES):
            try:
                with httpx.Client(timeout=5.0) as client:
                    client.post(register_url, json=payload.model_dump()).raise_for_status()
                logger.info("Registered heterogeneous adapter address %s at %s", worker_address, register_url)
                return
            except httpx.RequestError:
                # Covers ConnectError plus the timeout family (ConnectTimeout,
                # ReadTimeout), all of which are worth retrying while the
                # bootstrap server is still coming up.
                time.sleep(_BOOTSTRAP_INTERVAL_S)
            except httpx.HTTPError as error:
                logger.error("Heterogeneous bootstrap registration failed: %s", error)
                return
        logger.error("Heterogeneous bootstrap registration timed out; Decode cannot discover %s", register_url)

    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        """Push every request the scheduler queued for this step."""
        if not isinstance(metadata, MooncakeHeterogeneousConnectorMetadata):
            raise TypeError(f"Unexpected connector metadata type {type(metadata).__name__}.")
        # Ready transfers go first: a request whose layout already arrived must
        # not queue behind one that never will. The waiting below then shares a
        # single deadline, so the worst case stays one timeout for the whole
        # batch instead of one timeout per request.
        deadline = time.monotonic() + self._metadata_timeout_s
        waiting: list[tuple[str, SendReq]] = []
        for request_id, send_request in metadata.send_requests.items():
            layout = self.adapter.get_remote_metadata(send_request.transfer_id)
            if layout is None:
                waiting.append((request_id, send_request))
                continue
            self._transfer_request(request_id, send_request.transfer_id, list(send_request.local_block_ids), layout)

        for request_id, send_request in waiting:
            remaining = deadline - time.monotonic()
            layout = (
                self.adapter.wait_for_metadata(send_request.transfer_id, remaining, self._metadata_poll_interval_s)
                if remaining > 0
                else None
            )
            if layout is None:
                # Report the request so the scheduler releases the Prefill blocks,
                # and tell the adapter to refuse this transfer's late metadata.
                logger.warning(
                    "No decode metadata for transfer %s (request %s) within %.1fs; failing the transfer",
                    send_request.transfer_id,
                    request_id,
                    self._metadata_timeout_s,
                )
                self.adapter.abandon_transfer(send_request.transfer_id)
                self._transfer_to_request[send_request.transfer_id] = request_id
                self._failed.add(send_request.transfer_id)
                continue
            self._transfer_request(request_id, send_request.transfer_id, list(send_request.local_block_ids), layout)

    def _transfer_request(
        self, request_id: str, transfer_id: str, local_block_ids: list[int], layout: dict[str, Any]
    ) -> None:
        """Copy one request into the decoder's fused KV layout."""
        # Recorded before any early return so completion always releases blocks.
        self._transfer_to_request[transfer_id] = request_id
        destination_block_ids = self._destination_block_ids(layout, transfer_id)
        aligned = self._align_block_ids(request_id, transfer_id, local_block_ids, destination_block_ids)
        if aligned is None:
            self.adapter.mark_transfer_done(transfer_id, ok=False)
            self._failed.add(transfer_id)
            return
        addresses = self._build_transfer_addresses(transfer_id, aligned, destination_block_ids, layout)
        if addresses is None:
            # A partially copied request must never look successful: Decode would
            # decode on KV that was never written.
            logger.error(
                "Request %s (transfer %s) cannot be transferred completely; failing it instead of "
                "sending a partial KV set",
                request_id,
                transfer_id,
            )
            self.adapter.mark_transfer_done(transfer_id, ok=False)
            self._failed.add(transfer_id)
            return
        sources, destinations, lengths = addresses
        session_id = f"{layout['remote_hostname']}:{layout['te_rpc_port']}"
        logger.info(
            "Transferring request %s (transfer %s): %d entries to %s",
            request_id,
            transfer_id,
            len(sources),
            session_id,
        )
        # The cross-vendor transport copies device-to-host on a stream that is
        # independent of the compute stream that filled the staging buffer, so
        # the forward pass must be synchronized first; otherwise Decode receives
        # partially written KV.
        torch.npu.synchronize()
        try:
            return_code = self.engine.batch_transfer_sync_write(session_id, sources, destinations, lengths)
        except Exception:  # noqa: BLE001 - the native call can raise anything
            # Nothing below may be skipped: an unreported transfer makes Decode
            # wait forever and leaks the Prefill blocks that request_finished
            # kept alive.
            logger.exception("batch_transfer_sync_write raised for request %s", request_id)
            succeeded = False
        else:
            succeeded = return_code >= 0
            if not succeeded:
                logger.error("batch_transfer_sync_write failed for request %s, ret=%d", request_id, return_code)
        if not succeeded:
            self._failed.add(transfer_id)
        self.adapter.mark_transfer_done(transfer_id, ok=succeeded)
        if succeeded:
            self._completed.add(transfer_id)

    @staticmethod
    def _destination_block_ids(layout: dict[str, Any], transfer_id: str) -> list[int]:
        """Decode block ids for ``transfer_id``.

        Matched by transfer id rather than "first entry": one Decode message may
        batch several requests, and picking the wrong one would overwrite another
        request's blocks.
        """
        for _request_id, (candidate_id, block_groups) in (layout.get("req_blocks") or {}).items():
            if candidate_id == transfer_id:
                return list(block_groups[0]) if block_groups else []
        return []

    @staticmethod
    def _align_block_ids(
        request_id: str, transfer_id: str, local_block_ids: list[int], destination_block_ids: list[int]
    ) -> list[int] | None:
        """Reconcile block counts before transferring.

        Both sides allocate independently. When Prefill holds more blocks (a
        partial remote-prefix hit on Decode) the trailing blocks are the ones
        Decode asked for, matching upstream. Fewer Prefill blocks cannot be served.
        """
        if not destination_block_ids:
            return None
        if len(local_block_ids) > len(destination_block_ids):
            return local_block_ids[-len(destination_block_ids) :]
        if len(local_block_ids) < len(destination_block_ids):
            logger.error(
                "Request %s (transfer %s): prefill has %d blocks but decode needs %d; cannot transfer",
                request_id,
                transfer_id,
                len(local_block_ids),
                len(destination_block_ids),
            )
            return None
        return local_block_ids

    def _build_transfer_addresses(
        self, transfer_id: str, local_block_ids: list[int], destination_block_ids: list[int], layout: dict[str, Any]
    ) -> tuple[list[int], list[int], list[int]] | None:
        """Build ``(src, dst, length)`` triples for one request.

        Returns ``None`` when Decode did not describe every layer this node holds,
        because a partial copy would be reported as a success.
        """
        remote_layers = layout.get("layer_metadata", {})
        missing = [layer_name for layer_name in self.layer_metadata if layer_name not in remote_layers]
        if missing:
            logger.error(
                "Decode metadata lacks %d of %d local layers (first missing: %s); refusing a partial transfer",
                len(missing),
                len(self.layer_metadata),
                missing[0],
            )
            return None
        sources: list[int] = []
        destinations: list[int] = []
        lengths: list[int] = []
        staging_buffers = self._staging.setdefault(transfer_id, [])
        for layer_name, descriptor in self.layer_metadata.items():
            remote_descriptor = remote_layers[layer_name]
            destination_base = remote_descriptor["kv_caches_base_addr"][0] or 0
            destination_block_len = remote_descriptor["block_len"][0] or 0
            staged = self._merge_into_destination_layout(layer_name, local_block_ids)
            if staged is None:
                self._append_raw_addresses(
                    descriptor,
                    remote_descriptor,
                    destination_base,
                    destination_block_len,
                    local_block_ids,
                    destination_block_ids,
                    sources,
                    destinations,
                    lengths,
                )
                continue
            staging_buffers.append(staged)
            # Source uses the real staging stride, destination Decode's own
            # block size: they diverge when the ends differ in dtype or heads.
            transfer_len = staged.stride(0) * staged.element_size()
            if transfer_len != destination_block_len:
                logger.warning(
                    "Layer %s: staged block size %d differs from decode block size %d; "
                    "check that both ends use the same model and dtype",
                    layer_name,
                    transfer_len,
                    destination_block_len,
                )
            # Merge runs that stay contiguous on both ends into one transfer
            # entry (block_size 16 turns a 2k-token prompt into 128 entries per
            # layer otherwise).
            source_groups, destination_groups = group_concurrent_contiguous(
                list(range(len(destination_block_ids))),
                destination_block_ids,
                src_block_stride=transfer_len,
                dst_block_stride=destination_block_len,
                block_len=transfer_len,
            )
            staging_base = staged.data_ptr()
            for source_group, destination_group in zip(source_groups, destination_groups):
                sources.append(staging_base + source_group[0] * transfer_len)
                destinations.append(destination_base + destination_group[0] * destination_block_len)
                lengths.append(len(source_group) * transfer_len)
        return sources, destinations, lengths

    def _merge_into_destination_layout(self, layer_name: str, local_block_ids: list[int]) -> torch.Tensor | None:
        """Merge a split k/v (or MLA) cache into Decode's fused block layout.

        Returns ``None`` for caches that are not a pair of 4-D tensors, which the
        caller then transfers without conversion.
        """
        cache_or_caches = self.kv_caches.get(layer_name)
        if not isinstance(cache_or_caches, (list, tuple)) or len(cache_or_caches) < _SPLIT_CACHE_TENSORS:
            return None
        first, second = cache_or_caches[0], cache_or_caches[1]
        if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
            return None
        if first.dim() != _ATTENTION_CACHE_NDIM or second.dim() != _ATTENTION_CACHE_NDIM:
            return None
        block_index = torch.tensor(local_block_ids, device=first.device)
        # (blocks, tokens, heads, dim) -> (selected, heads, tokens, dim), then
        # interleave k and v along the head dimension, k first.
        gathered = [cache.index_select(0, block_index).permute(0, _HEAD_DIM_INDEX, 1, 3) for cache in (first, second)]
        return torch.cat(gathered, dim=-1).contiguous()

    @staticmethod
    def _append_raw_addresses(
        descriptor: LayerMeta,
        remote_descriptor: dict[str, Any],
        destination_base: int,
        destination_block_len: int,
        local_block_ids: list[int],
        destination_block_ids: list[int],
        sources: list[int],
        destinations: list[int],
        lengths: list[int],
    ) -> None:
        """Transfer a layer whose caches already match the Decode layout."""
        region_count = min(len(descriptor.kv_caches_base_addr), len(remote_descriptor["kv_caches_base_addr"]))
        for region_index in range(region_count):
            local_base = descriptor.kv_caches_base_addr[region_index]
            local_block_len = descriptor.block_len[region_index] if region_index < len(descriptor.block_len) else 0
            source_groups, destination_groups = group_concurrent_contiguous(
                local_block_ids,
                destination_block_ids,
                src_block_stride=local_block_len,
                dst_block_stride=destination_block_len,
                block_len=local_block_len,
            )
            for source_group, destination_group in zip(source_groups, destination_groups):
                sources.append(local_base + source_group[0] * local_block_len)
                destinations.append(destination_base + destination_group[0] * destination_block_len)
                lengths.append(len(source_group) * local_block_len)

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Report pushed requests on ``finished_sending``, which frees their blocks."""
        finished_sending: set[str] = set()
        for transfer_id in list(self._completed) + list(self._failed):
            request_id = self._transfer_to_request.pop(transfer_id, None)
            if request_id is not None:
                finished_sending.add(request_id)
            self._staging.pop(transfer_id, None)
            self._completed.discard(transfer_id)
            self._failed.discard(transfer_id)
        return KVConnectorTransferResults(finished_sending=finished_sending)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """The Prefill side never loads KV."""
        return set()

    def shutdown(self) -> None:
        self.adapter.stop()
        if self.bootstrap_server is not None:
            self.bootstrap_server.shutdown()
            self.bootstrap_server = None
