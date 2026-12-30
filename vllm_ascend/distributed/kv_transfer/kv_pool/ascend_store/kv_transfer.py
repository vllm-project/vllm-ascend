from __future__ import annotations

import ctypes
import queue
import threading
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

import numpy as np
from vllm.distributed.kv_events import BlockStored
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    Backend,
    BatchResultShapeError,
    require_aligned_batch_results,
    writer_state_getter,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    kv_load_attestation_class,
    quarantine_contract_available,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence import AscendStoreAttemptEvidence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    block_hash_to_str,
    get_block_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import (
    ChunkedTokenDatabase,
)

_TRANSFER_SHUTDOWN_POLL_S = 0.1
_MEMCACHE_GET_DATA_FOR_LAYER_WISE = 1


def _aligned_result_codes(ret: Any, expected: int) -> list[int]:
    """Return one status per requested key, failing every key on a bad shape."""
    if ret is None:
        return [1] * expected
    try:
        codes = list(ret)
    except TypeError:
        return [1] * expected
    if len(codes) != expected:
        return [1] * expected
    return codes


def get_bulk_by_memory_location(
    backend: Backend,
    keys: list[str],
    addrs: list[list[int]],
    sizes: list[list[int]],
    *,
    memory_locations: list[MemoryLocation],
    tp_rank: int = 0,
) -> list[int] | None:
    """Group and rotate homogeneous batches, then restore input key order."""
    return _get_bulk_by_memory_location_with_state(
        backend, keys, addrs, sizes, memory_locations=memory_locations, tp_rank=tp_rank
    )[0]


def _get_bulk_by_memory_location_with_state(
    backend: Backend,
    keys: list[str],
    addrs: list[list[int]],
    sizes: list[list[int]],
    *,
    memory_locations: list[MemoryLocation],
    tp_rank: int = 0,
) -> tuple[list[int] | None, bool]:
    """`get_bulk_by_memory_location` plus the writer-state classification."""
    if not len(keys) == len(addrs) == len(sizes) == len(memory_locations):
        raise ValueError("Bulk GET requires one buffer list and memory location per key")
    indices_by_location: dict[MemoryLocation, list[int]] = {MemoryLocation.DEVICE: [], MemoryLocation.HOST: []}
    for index, location in enumerate(memory_locations):
        if location not in indices_by_location:
            raise ValueError(f"Unsupported bulk GET memory location: {location!r}")
        indices_by_location[location].append(index)

    results = [-1] * len(keys)
    writer_unknown = False
    get_with_state = writer_state_getter(backend)
    for memory_location, indices in indices_by_location.items():
        if not indices:
            continue
        # Start each TP rank at a different key to spread concurrent reads across the pool.
        rotation = tp_rank % len(indices)
        indices = indices[rotation:] + indices[:rotation]
        batch_keys = [keys[i] for i in indices]
        batch_addrs = [addrs[i] for i in indices]
        batch_sizes = [sizes[i] for i in indices]
        if get_with_state is not None:
            codes, uncertain = get_with_state(batch_keys, batch_addrs, batch_sizes, memory_location=memory_location)
            writer_unknown = writer_unknown or bool(uncertain)
        else:
            codes = backend.get(batch_keys, batch_addrs, batch_sizes, memory_location=memory_location)
        if codes is None:
            return None, writer_unknown
        for i, code in zip(indices, require_aligned_batch_results("Bulk GET", batch_keys, codes), strict=True):
            results[i] = code
    return results, writer_unknown


def dcp_write_layout(
    tp_rank: int,
    tp_size: int,
    pcp_rank: int,
    pcp_size: int,
    dcp_size: int,
    put_step: int,
    align_state: bool = False,
) -> tuple[int, int, int]:
    """Return (shard_rank, shard_size, block_stored_factor) for DCP block writes.

    DCP stores a block as ``dcp_size`` interleaved context shards, and a
    lookup counts a hit only when all shards exist. Ranks are grouped by
    transposing the PCP/TP dims and chunking ``tp_size * pcp_size`` ranks by
    ``dcp_size`` ("DCP spans PCP first, then TP"), so one group covers every
    shard of a block, while different groups are full replicas of each other
    when all TP ranks hold identical KV (``put_step == tp_size``, e.g. MLA
    with a single KV head). Block ownership then rotates across the replica
    groups: every shard key gets exactly one writer, and ``factor = groups``
    closes the BlockStored quorum exactly when the duty group's ``dcp_size``
    members have each reported (``count * factor >= num_workers`` with
    ``num_workers = tp*pcp*pp`` ⟺ ``count >= dcp*pp``).

    Align-state groups key by ``tp_rank``, and models with
    ``put_step < tp_size`` have per-rank-unique keys (or only a pre-existing
    non-DCP replication overlap for ``1 < put_step < tp_size``): all ranks
    write every block and the factor is 1.
    """
    if not align_state and put_step == tp_size:
        assert (tp_size * pcp_size) % dcp_size == 0, (
            f"dcp_size={dcp_size} must divide tp_size*pcp_size={tp_size * pcp_size}"
        )
        groups = (tp_size * pcp_size) // dcp_size
        my_group = (tp_rank * pcp_size + pcp_rank) // dcp_size
        return my_group, groups, groups
    return 0, 1, 1


class KeyHeadMode(Enum):
    """How a cache group's ``head_or_tp_rank`` key field derives from a rank.

    The write side (key metadata) and the lookup expansion must share this
    single mapping: expanding the key fields independently of it invents
    coordinates no rank ever writes.
    """

    # Regular attention: tp_rank // put_step (MLA collapses to 0 because
    # put_step == tp_size).
    TP_STEP = "tp_step"
    # Align-state groups and layerwise sharded Mamba: tp_rank.
    TP_RANK = "tp_rank"
    # Head-sharded Mamba/KDA: the flattened TP-major index
    # tp_rank * pcp_size + pcp_rank.
    TP_PCP_IDX = "tp_pcp_idx"
    # KVPP: the flattened PCP-major index pcp_rank * tp_size + tp_rank.
    PCP_TP_IDX = "pcp_tp_idx"


def key_head_or_tp_rank(
    mode: KeyHeadMode,
    tp_rank: int,
    pcp_rank: int,
    tp_size: int,
    pcp_size: int,
    put_step: int = 1,
) -> int:
    """Return one rank's ``head_or_tp_rank`` key field for a group."""
    if mode is KeyHeadMode.TP_PCP_IDX:
        return tp_rank * pcp_size + pcp_rank
    if mode is KeyHeadMode.PCP_TP_IDX:
        return pcp_rank * tp_size + tp_rank
    if mode is KeyHeadMode.TP_RANK:
        return tp_rank
    return tp_rank // put_step


def group_lookup_key_coordinates(
    mode: KeyHeadMode,
    tp_size: int,
    pcp_size: int,
    dcp_size: int,
    put_step: int = 1,
) -> list[tuple[int, int]]:
    """Return the ``(head_or_tp_rank, dcp_rank)`` pairs ranks actually write.

    A rank's DCP shard is ``idx % dcp_size`` with the same flattened index
    ``idx = tp_rank * pcp_size + pcp_rank`` that DCP group creation uses
    ("DCP spans PCP first, then TP"). For head-sharded Mamba/KDA both key
    fields derive from that one index, so only the diagonal of the
    head x dcp grid ever exists in the pool -- e.g. TP2/PCP2/DCP4 writes
    exactly (0, 0), (1, 1), (2, 2), (3, 3). Lookup must check exactly this
    set: the hit check requires every variant to exist, and a cross-product
    expansion invents phantom pairs whose permanent absence structurally
    zeroes the prefix hit rate.

    Pairs are sorted by ``(dcp_rank, head_or_tp_rank)`` so the expansion
    keeps the legacy shard ordering whenever the sets coincide.
    """
    pairs: set[tuple[int, int]] = set()
    for tp_rank in range(tp_size):
        for pcp_rank in range(pcp_size):
            idx = tp_rank * pcp_size + pcp_rank
            pairs.add(
                (
                    key_head_or_tp_rank(mode, tp_rank, pcp_rank, tp_size, pcp_size, put_step),
                    idx % dcp_size,
                )
            )
    return sorted(pairs, key=lambda pair: (pair[1], pair[0]))


class KVTransferThread(threading.Thread):
    _invalid_block_ids: set[int]
    _invalid_block_ids_lock: threading.Lock

    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int = 1,
        ready_event: threading.Event | None = None,
        name: str = "KVTransferThread",
    ):
        super().__init__(daemon=True, name=name)
        self.m_store = m_store
        self.ready_event = ready_event or threading.Event()
        self.block_size = block_size
        self.tp_rank = tp_rank
        self.dcp_size = dcp_size
        self.token_database = token_database
        self.done_task_lock = threading.Lock()
        # Serialize request submission with the transition to a fatal state.
        # Otherwise a producer can enqueue immediately after the failed
        # consumer has drained the queue, leaving work with no live consumer.
        self._request_submit_lock = threading.Lock()
        self._stopping = threading.Event()
        self.request_queue: queue.Queue[Any] = queue.Queue()
        self.finished_requests: set[str] = set()
        # req_id -> transfer-attempt generation captured when the receive
        # started (only on a Core with the terminal-identity contract). Kept
        # beside finished_requests and drained atomically with it: the
        # scheduler matches a terminal record to the attempt it settles.
        self.finished_request_generations: dict[str, int] = {}
        self.failed_requests: set[str] = set()
        self.kv_event_lock = threading.Lock()
        self.kv_events: list[BlockStored] = []
        self._fatal_error: BaseException | None = None
        self.save_disabled = threading.Event()
        self.load_disabled = threading.Event()
        # The repair-evidence hand-off buffer: installed by the receiving
        # subclass (KVCacheStoreRecvingThread) when the evidence path is on;
        # None here means the path is disabled for a plain transfer thread.
        self._evidence_buffer: Any | None = None
        # Liveness statements of receives that failed with an unknown transport
        # writer state; drained by the worker's get_load_attestations().
        self.non_terminal_attestations: list = []
        # Requests whose GET failed with an unknown writer state on a Core
        # that cannot express permanent quarantine: they must never appear in
        # the finished/failed sets, and the worker stops the engine.
        self._uncertain_writer_req_ids: set[str] = set()
        self._restart_required_error: RuntimeError | None = None

    def _mark_failed_requests(self, requests: list[ReqMeta]) -> None:
        logger.error("Memcache transfer failed for requests=%s", [request.req_id for request in requests])
        for request in requests:
            request.can_save = False
        with self.done_task_lock:
            self.failed_requests.update(request.req_id for request in requests if len(request.block_ids_by_group) > 1)
        self.save_disabled.set()
        self._invalidate_failed_request_blocks(requests)

    def _invalidate_failed_request_blocks(self, requests: list[ReqMeta]) -> None:
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(
                block_id
                for request in requests
                if len(request.block_ids_by_group) == 1
                for group in request.block_ids_by_group
                for block_id in group
                if block_id != NULL_BLOCK_ID
            )

    def get_and_clear_failed_requests(self) -> set[str]:
        with self.done_task_lock:
            failed = self.failed_requests.copy()
            self.failed_requests.clear()
        return failed

    def _get_block_size(self, kv_cache_group_id: int = 0) -> int:
        if isinstance(self.block_size, list):
            if kv_cache_group_id >= len(self.block_size):
                return self.block_size[0]
            return self.block_size[kv_cache_group_id]
        return self.block_size

    def add_request(self, request: Any) -> None:
        with self._request_submit_lock:
            if self._stopping.is_set():
                return
            if self._fatal_error is not None:
                self._reject_failed_submission(request)
                return
            self.request_queue.put(request)

    def stop(self) -> None:
        with self._request_submit_lock:
            if not self._stopping.is_set():
                self._stopping.set()
                if self.is_alive():
                    self.request_queue.put(None)

    def _wait_for_event(
        self,
        event: threading.Event | AttentionLoadGate,
        failure_checker: Callable[[], None] | None = None,
    ) -> bool:
        while not self._stopping.is_set():
            if event.wait(timeout=_TRANSFER_SHUTDOWN_POLL_S):
                return not self._stopping.is_set()
            if failure_checker is not None:
                failure_checker()
        return False

    def get_and_clear_finished_requests(
        self,
        req_ids: set[str] | None = None,
    ) -> set[str]:
        """
        Get and clear the requests that have been completed.
        Returns:
            A set of request IDs that have been completed.
        """
        finished_requests, _ = self.get_and_clear_finished_requests_with_generations(req_ids)
        return finished_requests

    def get_and_clear_finished_requests_with_generations(
        self,
        req_ids: set[str] | None = None,
    ) -> tuple[set[str], dict[str, int]]:
        """Drain the finished set and its attempt generations under one lock."""
        with self.done_task_lock:
            generation_map = getattr(self, "finished_request_generations", None)
            if generation_map is None:
                generation_map = {}
                self.finished_request_generations = generation_map
            if req_ids is None:
                finished_requests = self.finished_requests.copy()
                self.finished_requests.clear()
                generations = generation_map.copy()
                generation_map.clear()
            else:
                finished_requests = self.finished_requests & req_ids
                self.finished_requests -= finished_requests
                generations = {
                    req_id: generation for req_id, generation in generation_map.items() if req_id in finished_requests
                }
                for req_id in finished_requests:
                    generation_map.pop(req_id, None)
        return finished_requests, generations

    def discard_finished_requests(self, req_ids: set[str]) -> None:
        with self.done_task_lock:
            self.finished_requests -= req_ids
            generation_map = getattr(self, "finished_request_generations", None)
            if generation_map is not None:
                for req_id in req_ids:
                    generation_map.pop(req_id, None)

    def raise_if_failed(self) -> None:
        if self._fatal_error is not None:
            raise RuntimeError(f"{self.name} failed during asynchronous transfer") from self._fatal_error

    def restart_required_error(self) -> RuntimeError | None:
        """The fail-closed error of an unknown-writer receive, if any.

        Set only on a Core without the permanent-quarantine contract: the
        scheduler cannot hold the possibly-live writer's claim, so the engine
        must stop instead of releasing it.
        """
        return self._restart_required_error

    def take_non_terminal_attestations(self) -> list:
        """Drain the statements of receives that failed with an unknown
        transport writer state (see _quarantine_uncertain_receive)."""
        with self.done_task_lock:
            statements, self.non_terminal_attestations = self.non_terminal_attestations, []
        return statements

    def _handle_uncertain_writer(
        self,
        req_meta: ReqMeta,
        key_list: list[str],
        block_id_list: list[int],
        ret,
        evidence,
        elapsed: float,
        generation: int | None,
    ) -> None:
        """A GET failed without the transport being known to be finished.

        On a Core with the permanent-quarantine contract the receive thread
        publishes a non-terminal attestation (carrying the attempt generation
        and rank) and no finished record; the scheduler quarantines the claim
        for the rest of the engine's life. On a pin without that contract the
        claim cannot be expressed safely, so the engine fails closed: no
        finished/failed record is published and the worker raises.
        """
        if quarantine_contract_available():
            self._quarantine_uncertain_receive(req_meta, key_list, block_id_list, ret, evidence, elapsed, generation)
            return
        self._fail_closed_uncertain_writer(req_meta, key_list, block_id_list, ret, evidence, elapsed, generation)

    def _quarantine_uncertain_receive(
        self,
        req_meta: ReqMeta,
        key_list: list[str],
        block_id_list: list[int],
        ret,
        evidence,
        elapsed: float,
        generation: int | None,
    ) -> None:
        """Record the non-terminal statement; publish no finished record."""
        req_id = req_meta.req_id
        attestation_cls = kv_load_attestation_class()
        if attestation_cls is None:
            # Defensive: the probe said the contract exists; never fabricate
            # an attestation if it does not.
            self._fail_closed_uncertain_writer(req_meta, key_list, block_id_list, ret, evidence, elapsed, generation)
            return
        codes = _aligned_result_codes(ret, len(key_list))
        failed_blocks = sorted(
            {block_id for block_id, code in zip(block_id_list, codes, strict=True) if code != 0 and block_id > 0}
        )
        loaded = sum(1 for code in codes if code == 0)
        evidence_buffer = self._evidence_buffer
        if evidence is not None and evidence_buffer is not None:
            evidence_buffer.drop_if_identity(req_id, evidence.transfer_generation)
        with self.done_task_lock:
            self.non_terminal_attestations.append(
                attestation_cls(
                    request_id=req_id,
                    expected_objects=len(key_list),
                    loaded_objects=loaded,
                    failed_objects=len(key_list) - loaded,
                    certification="none",
                    certified_objects=0,
                    certification_failures=0,
                    terminal=False,
                    transfer_generation=generation,
                    source_rank=self.tp_rank,
                )
            )
        if failed_blocks and len(req_meta.block_ids_by_group) == 1:
            with self._invalid_block_ids_lock:
                self._invalid_block_ids.update(failed_blocks)
        logger.error(
            "KV receive failed with an unknown transport writer state: req=%s "
            "tp_rank=%d keys=%d failed_keys=%d codes=%s block_ids=%s call=%.1fs. "
            "No finished record is published and the claim stays quarantined; "
            "the engine keeps serving WITHOUT the external KV cache until restart.",
            req_id,
            self.tp_rank,
            len(key_list),
            len(key_list) - loaded,
            sorted(set(codes)),
            failed_blocks,
            elapsed,
        )

    def _fail_closed_uncertain_writer(
        self,
        req_meta: ReqMeta,
        key_list: list[str],
        block_id_list: list[int],
        ret,
        evidence,
        elapsed: float,
        generation: int | None,
    ) -> None:
        """Fail closed on a Core that cannot express permanent quarantine.

        The transport may still be writing the claim's blocks and the
        scheduler has no channel to hold them: publishing finished_recving
        (or failed_recving, which releases through the failure arm) would
        recycle a possibly-live writer's blocks. Stop the engine instead; the
        uncertain request is excluded from every terminal record.
        """
        req_id = req_meta.req_id
        codes = _aligned_result_codes(ret, len(key_list))
        failed_blocks = sorted(
            {block_id for block_id, code in zip(block_id_list, codes, strict=True) if code != 0 and block_id > 0}
        )
        evidence_buffer = getattr(self, "_evidence_buffer", None)
        if evidence is not None and evidence_buffer is not None:
            evidence_buffer.drop_if_identity(req_id, evidence.transfer_generation)
        self._uncertain_writer_req_ids.add(req_id)
        error = RuntimeError(
            f"KV receive of request {req_id} failed with an unknown transport writer "
            f"state after {elapsed:.1f}s ({len(key_list)} keys, block_ids={failed_blocks}, "
            f"transfer_generation={generation!r}): its blocks may still be written by the "
            "transport and this vLLM build cannot quarantine the claim. Restart the engine."
        )
        self._restart_required_error = error
        logger.error(
            "KV receive failed with an unknown transport writer state on a Core "
            "without the permanent-quarantine contract: req=%s tp_rank=%d keys=%d "
            "codes=%s block_ids=%s call=%.1fs. No finished or failed receive record "
            "is published; stopping the engine to keep the claim's blocks out of the "
            "allocator.",
            req_id,
            self.tp_rank,
            len(key_list),
            sorted(set(codes)),
            failed_blocks,
            elapsed,
        )
        raise error

    def drain(self) -> None:
        """Wait for copies before callers publish or release source buffers.

        A failed worker may leave unstarted tasks queued. Join it first so no
        native copy can still read the source, then discard those tasks. The
        caller retains ownership of task resources and receives the failure.
        """
        pending = self.request_queue
        with pending.all_tasks_done:
            while pending.unfinished_tasks and self._fatal_error is None:
                if not self.is_alive():
                    raise RuntimeError(f"{self.name} stopped with pending transfers")
                pending.all_tasks_done.wait(timeout=0.1)
        if self._fatal_error is not None:
            self.join()
            while True:
                try:
                    pending.get_nowait()
                except queue.Empty:
                    break
                pending.task_done()
        self.raise_if_failed()

    def set_finished_request(self, req_id, transfer_generation: int | None = None):
        with self.done_task_lock:
            self.finished_requests.add(req_id)
            generation_map = getattr(self, "finished_request_generations", None)
            if generation_map is None:
                if transfer_generation is None:
                    return
                generation_map = {}
                self.finished_request_generations = generation_map
            if transfer_generation is None:
                generation_map.pop(req_id, None)
            else:
                generation_map[req_id] = transfer_generation

    def _batch_copy(
        self,
        gvas: np.ndarray,
        addrs: np.ndarray,
        sizes: np.ndarray,
        direction: int,
        *,
        uses_scheduler_lease: bool = False,
        copy_flag: int = 0,
    ) -> int:
        if len(gvas) == 0:
            return 0

        assert self.m_store.store is not None
        batch_copy = self.m_store.store.batch_copy
        if (uses_scheduler_lease or copy_flag) and direction == 1:
            res = batch_copy(gvas, addrs, sizes, direction, _MEMCACHE_GET_DATA_FOR_LAYER_WISE)
        else:
            res = batch_copy(gvas, addrs, sizes, direction)
        if res != 0:
            dir_name = "save(L2G)" if direction == 0 else "load(G2L)" if direction == 1 else f"dir{direction}"
            logger.error("[KVPOOL] batch_copy %s FAILED res=%d", dir_name, res)
        return res

    @staticmethod
    def _normalize_transfer_ranges(
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_offsets: list[list[int]],
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
        """Validate range metadata and omit zero-sized segments."""
        if not (len(all_buffers) == len(all_sizes) == len(all_offsets) == len(keys)):
            raise ValueError("Layerwise range metadata must contain one buffer/size/offset row per key")
        has_zero_size = False
        previous_sizes = None
        for buffers, sizes, offsets in zip(all_buffers, all_sizes, all_offsets, strict=True):
            if not (len(buffers) == len(sizes) == len(offsets)):
                raise ValueError("Layerwise range rows must align buffers, sizes, and offsets")
            # Shared layouts need one size scan, but still check every row's shape.
            if sizes is previous_sizes:
                continue
            previous_sizes = sizes
            if sizes:
                smallest = min(sizes)
                if smallest < 0:
                    raise ValueError(f"Layerwise range size must be non-negative, got {smallest}")
                if smallest == 0:
                    has_zero_size = True
        if not has_zero_size:
            return all_buffers, all_sizes, all_offsets

        normalized_buffers: list[list[int]] = []
        normalized_sizes: list[list[int]] = []
        normalized_offsets: list[list[int]] = []
        for buffers, sizes, offsets in zip(all_buffers, all_sizes, all_offsets, strict=True):
            nonempty = [index for index, size in enumerate(sizes) if size > 0]
            normalized_buffers.append([buffers[index] for index in nonempty])
            normalized_sizes.append([sizes[index] for index in nonempty])
            normalized_offsets.append([offsets[index] for index in nonempty])
        return normalized_buffers, normalized_sizes, normalized_offsets

    def _set_os_thread_name(self) -> None:
        try:
            libc = ctypes.CDLL("libc.so.6")
            # Linux task comm is limited to 15 visible bytes plus NUL.
            libc.prctl(15, self.name[:15].encode(), 0, 0, 0)
        except Exception:
            pass

    def _initialize_for_transfer(self) -> bool:
        self._set_os_thread_name()
        self.m_store.set_device()
        self.ready_event.set()
        return True

    def run(self):
        """Run the thread to handle KV cache transfer requests."""
        if not self._initialize_for_transfer():
            return
        while True:
            request_data = None
            try:
                request_data = self.request_queue.get()
                if request_data is None or self._stopping.is_set():
                    self.request_queue.task_done()
                    if request_data is None:
                        return
                    continue
                self._handle_request(request_data)
            except Exception as e:
                with self._request_submit_lock:
                    self._fatal_error = e
                    try:
                        self._handle_request_exception(request_data)
                    except Exception:
                        logger.exception("Failed to clean up KV transfer request after an unexpected dispatch error")
                logger.error(
                    "Error in KVCacheTransferThread(%s). type=%s, error=%s. Check thread state and request processing.",
                    self.name,
                    type(e).__name__,
                    e,
                )
                return

    def _handle_request(self, req_meta: Any):
        pass

    def _handle_request_exception(self, request_data: Any):
        """Allow subclasses to complete queue/request bookkeeping on errors."""
        pass

    def _reject_failed_submission(self, request_data: Any) -> None:
        logger.error("Reject KV transfer submission to failed thread %s: %s", self.name, self._fatal_error)

    def lookup(
        self,
        keys: list[str],
    ) -> list[bool]:
        """
        Check the existence of all keys from the cache engine.
        :return: A bool list where True means the key exists in store.
        """
        try:
            res = self.m_store.exists(keys)  # type: ignore[assignment]
            exists_list = [False] * len(keys)
            for index, value in enumerate(res):  # type: ignore[arg-type]
                exists_list[index] = value == 1
            return exists_list
        except Exception as e:
            logger.error(
                "Remote connection failed in lookup. type=%s, error=%s. Check network and remote store.",
                type(e).__name__,
                e,
            )
            return [False] * len(keys)

    def check_keys_exist(self, keys: list[str], req_id: str | None = None) -> list[int] | None:
        """Return validated 0/1 statuses or None to skip this save on any failed check."""
        if not keys:
            return []
        req_id = req_id or "unknown"
        store = self.m_store
        has_save_check = callable(getattr(type(store), "exists_for_save", None))
        exists_fn = store.exists_for_save if has_save_check else store.exists
        try:
            raw = exists_fn(keys)
        except Exception as exc:
            error_type = type(exc).__name__
            logger.warning("KV store existence check failed for request %s: type=%s, error=%s", req_id, error_type, exc)
            return None
        try:
            results = require_aligned_batch_results("exists", keys, raw)
        except BatchResultShapeError as exc:
            logger.warning("KV store existence check returned malformed results for request %s: %s", req_id, exc)
            return None
        failed = [code for code in results if code not in (0, 1)]
        if failed:
            logger.warning(
                "KV store existence check failed for request %s: %d/%d keys failed (codes=%s)",
                req_id,
                len(failed),
                len(keys),
                sorted(set(failed)),
            )
            return None
        return results

    def _get_missing_indices(
        self,
        keys: list[str],
        require_exists_check: bool = False,
        req_id: str | None = None,
    ) -> list[int] | None:
        """Filter existing keys unless the backend can do so during put.

        Callers that need the exact newly stored key set, such as KV event
        publishers, can force connector-side filtering. Return None when the
        existence check fails so callers skip the optional save.
        """
        if not require_exists_check and not self.m_store.requires_exists_before_put:
            return list(range(len(keys)))
        exists_states = self.check_keys_exist(keys, req_id=req_id)
        return None if exists_states is None else [index for index, exists in enumerate(exists_states) if not exists]

    def update_kv_event(self, event: list[BlockStored]) -> None:
        with self.kv_event_lock:
            self.kv_events.extend(event)

    def get_kv_events(self) -> list[BlockStored]:
        with self.kv_event_lock:
            events = self.kv_events.copy()
            self.kv_events.clear()
        return events

    def _prepare_value(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
    ):
        try:
            return self.token_database.prepare_value(
                start,
                end,
                block_ids,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
                block_id=block_id,
            )
        except TypeError:
            return self.token_database.prepare_value(start, end, block_ids)

    def _decode_adaptor_prefill_pp(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
    ):
        try:
            return self.token_database.decode_adaptor_prefill_pp(
                keys,
                addrs,
                sizes,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
            )
        except TypeError:
            return self.token_database.decode_adaptor_prefill_pp(keys, addrs, sizes)


class KVCacheStoreBatch:
    """FIFO fence for a batch of asynchronous KV store requests."""

    def __init__(self) -> None:
        self.done = threading.Event()


class _WholeBlockKVTransferThread(KVTransferThread):
    """Report startup failure to the whole-block worker waiting on readiness."""

    def _initialize_for_transfer(self) -> bool:
        try:
            return super()._initialize_for_transfer()
        except BaseException as error:
            self._fatal_error = error
            self.ready_event.set()
            return False


class KVCacheStoreSendingThread(_WholeBlockKVTransferThread):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        tp_size: int = 1,
        pcp_rank: int = 0,
        pcp_size: int = 1,
        dcp_size: int = 1,
        put_step: int = 1,
        kv_role: str = "kv_producer",
        ready_event: threading.Event | None = None,
        group_uses_align_state: list[bool] | None = None,
        enable_kv_event: bool = False,
        worker: Any = None,
        sharded_mamba_group_ids: set[int] | None = None,
        host_memory_group_ids: frozenset[int] = frozenset(),
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheSendingThread",
        )
        self.host_memory_group_ids = host_memory_group_ids
        self.tp_size = tp_size
        self.pcp_rank = pcp_rank
        self.pcp_size = pcp_size
        self.put_step = put_step
        self.kv_role = kv_role
        # Request ids can be reused after preemption, so track each queued
        # store generation independently.
        self.stored_requests: dict[str, set[int]] = {}
        self._next_local_store_job_id = -1
        self.group_uses_align_state = group_uses_align_state or []
        self.sharded_mamba_group_ids = sharded_mamba_group_ids or set()
        self.enable_kv_event = enable_kv_event
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.completed_events_lock = threading.Lock()
        self.completed_events: dict[int, int] = {}
        self.worker = worker
        # Request-local durable high-water marks. They are advanced only after
        # the backend store succeeds, so a failed range is retried on the next
        # Decode boundary instead of being lost when scheduler metadata moves
        # forward. Keeping this on the worker also avoids rescanning the full
        # prefix on every successful Decode save.
        self._saved_offsets: dict[str, int] = {}
        # Token suffix retained only after a failed store. This lets a retry
        # publish correct KV events without copying the full request history on
        # the normal Decode path.
        self._retry_token_ids: dict[str, tuple[int, list[int]]] = {}

    def lookup_store_keys(
        self,
        keys: list[str],
        kv_cache_group_id: int = 0,
        req_id: str | None = None,
    ) -> list[bool] | None:
        """Return existence in the logical Decode-key domain.

        A Decode consumer may expand one logical block into one key per
        Prefill PP rank. The block is reusable only when every expanded key is
        present; checking only ``@pp_rank:0`` would turn a partial PUT into a
        false hit and permanently skip the missing partitions on retry.
        Return None after logging failed or malformed results; callers must
        skip the save and fail the job.
        """
        partitions = getattr(self.token_database, "partitions", None)
        if self.kv_role != "kv_consumer" or not keys or partitions is None or len(partitions) <= 1:
            results = self.check_keys_exist(keys, req_id=req_id)
            return None if results is None else [bool(value) for value in results]

        empty_buffers: list[list[int]] = [[] for _ in keys]
        expanded_keys, _, _ = self._decode_adaptor_prefill_pp(
            keys,
            empty_buffers,
            empty_buffers,
            kv_cache_group_id=kv_cache_group_id,
        )
        if len(expanded_keys) % len(keys) != 0:
            logger.error(
                "Prefill-PP key adaptor expanded %s logical keys to an invalid count %s", len(keys), len(expanded_keys)
            )
            return None
        partitions_per_key = len(expanded_keys) // len(keys)
        if partitions_per_key == 0:
            logger.error("Prefill-PP key adaptor returned no store keys")
            return None
        expanded_exists = self.check_keys_exist(expanded_keys, req_id=req_id)
        if expanded_exists is None:
            logger.error(
                "KV store existence check failed for %s logical (%s physical) Prefill-PP keys",
                len(keys),
                len(expanded_keys),
            )
            return None
        return [
            all(expanded_exists[start : start + partitions_per_key])
            for start in range(0, len(expanded_exists), partitions_per_key)
        ]

    def add_stored_request(self, req_meta: ReqMeta) -> None:
        with self.done_task_lock:
            if req_meta.store_job_id is None:
                req_meta.store_job_id = self._next_local_store_job_id
                self._next_local_store_job_id -= 1
            self.finished_requests.discard(req_meta.req_id)
            self.stored_requests.setdefault(req_meta.req_id, set()).add(req_meta.store_job_id)

    def add_save_batch(self, requests: list[ReqMeta]) -> KVCacheStoreBatch:
        """Queue requests followed by a fence that completes after the batch."""
        save_batch = KVCacheStoreBatch()
        # The lock makes registration, queue publication, and the transition
        # to a fatal state mutually exclusive. A failed consumer therefore
        # either drains this complete batch or rejects it before registration.
        with self._request_submit_lock:
            if self._stopping.is_set():
                save_batch.done.set()
                return save_batch
            if self._fatal_error is not None:
                logger.error("Reject KV save batch to failed thread %s: %s", self.name, self._fatal_error)
                # No source KV is read, but completion must release Scheduler pins.
                # Reject without registering jobs, advancing offsets, or emitting BlockStored.
                with self.completed_events_lock:
                    for request in requests:
                        if request.event_id is not None:
                            self.completed_events[request.event_id] = self.completed_events.get(request.event_id, 0) + 1
                save_batch.done.set()
                return save_batch
            for request in requests:
                self.add_stored_request(request)
            for request in requests:
                self.request_queue.put(request)
            self.request_queue.put(save_batch)
        return save_batch

    def is_live_store_job(self, req_meta: ReqMeta) -> bool:
        with self.done_task_lock:
            return req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ())

    def is_stored_request(self, req_id: str) -> bool:
        with self.done_task_lock:
            return bool(self.stored_requests.get(req_id))

    def get_stored_request_count(self, req_id: str) -> int | None:
        with self.done_task_lock:
            jobs = self.stored_requests.get(req_id)
            return None if jobs is None else len(jobs)

    def get_stored_requests_snapshot(self) -> dict[str, int]:
        with self.done_task_lock:
            return {req_id: len(jobs) for req_id, jobs in self.stored_requests.items()}

    def finish_store_job(self, req_meta: ReqMeta) -> int | None:
        with self.done_task_lock:
            jobs = self.stored_requests.get(req_meta.req_id)
            if jobs is None or req_meta.store_job_id not in jobs:
                return None
            jobs.remove(req_meta.store_job_id)
            remaining = len(jobs)
            if remaining == 0:
                del self.stored_requests[req_meta.req_id]
            return remaining

    def delete_finished_stored_request(self, req_id: str):
        with self.done_task_lock:
            self.stored_requests.pop(req_id, None)

    def get_saved_offset(self, req_id: str) -> int:
        with self.done_task_lock:
            return self._saved_offsets.get(req_id, 0)

    def record_saved_offset(self, req_meta: ReqMeta, token_len: int) -> None:
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._saved_offsets[req_meta.req_id] = max(self._saved_offsets.get(req_meta.req_id, 0), token_len)

    def reset_saved_request(self, req_id: str) -> None:
        with self.done_task_lock:
            self._saved_offsets.pop(req_id, None)
            self._retry_token_ids.pop(req_id, None)

    def get_event_token_ids(self, req_meta: ReqMeta, start: int, end: int) -> list[int] | None:
        if req_meta.token_ids is None:
            return None
        token_ids_start = req_meta.save_start_token
        token_ids = req_meta.token_ids
        with self.done_task_lock:
            if req_meta.store_job_id not in self.stored_requests.get(req_meta.req_id, ()):
                return []
            retry = self._retry_token_ids.get(req_meta.req_id)
            if retry is not None:
                retry_start, retry_ids = retry
                retry_end = retry_start + len(retry_ids)
                if max(retry_start, retry_end - self.num_hash_lookahead_tokens) <= token_ids_start <= retry_end:
                    token_ids = retry_ids[: token_ids_start - retry_start] + token_ids
                    token_ids_start = retry_start
        token_ids_end = token_ids_start + len(token_ids)
        if start < token_ids_start or end > token_ids_end:
            return []
        return token_ids[start - token_ids_start : end - token_ids_start]

    def _remember_retry_token_ids(self, req_meta: ReqMeta) -> None:
        if not self.enable_kv_event or req_meta.token_ids is None:
            return
        token_ids_start = req_meta.save_start_token
        token_ids = req_meta.token_ids.copy()
        with self.done_task_lock:
            if req_meta.store_job_id not in self.stored_requests.get(req_meta.req_id, ()):
                return
            retry = self._retry_token_ids.get(req_meta.req_id)
            if retry is not None:
                retry_start, retry_ids = retry
                retry_end = retry_start + len(retry_ids)
                if max(retry_start, retry_end - self.num_hash_lookahead_tokens) <= token_ids_start <= retry_end:
                    token_ids = retry_ids[: token_ids_start - retry_start] + token_ids
                    token_ids_start = retry_start
            self._retry_token_ids[req_meta.req_id] = (token_ids_start, token_ids)

    def _clear_retry_token_ids(self, req_meta: ReqMeta) -> None:
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._retry_token_ids.pop(req_meta.req_id, None)

    def get_completed_events(self):
        with self.completed_events_lock:
            if not self.completed_events:
                return None
            completed_events = self.completed_events.copy()
            self.completed_events.clear()
        return completed_events

    def _handle_request_exception(self, request_data: Any):
        def finish_failed_request(failed_request: Any) -> None:
            if isinstance(failed_request, ReqMeta):
                remaining = self.finish_store_job(failed_request)
                if remaining == 0:
                    self.set_finished_request(failed_request.req_id)
                if remaining is not None and failed_request.event_id is not None:
                    with self.completed_events_lock:
                        self.completed_events[failed_request.event_id] = (
                            self.completed_events.get(failed_request.event_id, 0) + 1
                        )
            elif isinstance(failed_request, KVCacheStoreBatch):
                # Complete the batch fence even after a fatal dispatch error.
                # Request fences observe _fatal_error before allowing block reuse.
                failed_request.done.set()

        # run() holds _request_submit_lock, and this thread is the only consumer.
        # unfinished_tasks counts queued items plus the current item if unacknowledged.
        # Equal counts mean the current item was already acknowledged; do not repeat it.
        queued_request_count = self.request_queue.qsize()
        current_needs_ack = self.request_queue.unfinished_tasks > queued_request_count
        if request_data is not None:
            finish_failed_request(request_data)
            if current_needs_ack:
                self.request_queue.task_done()
        # Acknowledge each dequeued item exactly once, including batch fences.
        for _ in range(queued_request_count):
            try:
                queued_request = self.request_queue.get_nowait()
            except queue.Empty:
                break
            finish_failed_request(queued_request)
            self.request_queue.task_done()

    def _handle_request(self, req_meta: ReqMeta | KVCacheStoreBatch):
        if isinstance(req_meta, KVCacheStoreBatch):
            req_meta.done.set()
            self.request_queue.task_done()
            return

        if self.worker is not None and getattr(self.worker, "tp_mismatch", False):
            req_id = req_meta.req_id
            tracked_request = self.is_live_store_job(req_meta)
            try:
                succeeded = self.worker._store_kv_tp_mismatch(req_meta)
                if tracked_request:
                    if succeeded is True:
                        self.record_saved_offset(req_meta, req_meta.token_len_chunk)
                        self._clear_retry_token_ids(req_meta)
                    else:
                        self._remember_retry_token_ids(req_meta)
            except Exception:
                self._remember_retry_token_ids(req_meta)
                logger.exception("Failed to store KV cache for TP-mismatch request %s", req_id)
            finally:
                remaining = self.finish_store_job(req_meta) if tracked_request else None
                if tracked_request and remaining == 0:
                    self.set_finished_request(req_id)
                if req_meta.event_id is not None:
                    with self.completed_events_lock:
                        self.completed_events[req_meta.event_id] = 1
                self.request_queue.task_done()
            return

        req_id = req_meta.req_id
        tracked_request = False
        try:
            tracked_request = self.is_live_store_job(req_meta)
            if not tracked_request:
                return
            # Only explicit success may advance the saved offset; failures return False.
            succeeded = self._handle_stored_request(req_meta)
            if succeeded is True:
                self.record_saved_offset(req_meta, req_meta.token_len_chunk)
                self._clear_retry_token_ids(req_meta)
            else:
                self._remember_retry_token_ids(req_meta)
        except Exception:
            self._remember_retry_token_ids(req_meta)
            logger.exception("Failed to store KV cache for request %s", req_id)
        finally:
            remaining = self.finish_store_job(req_meta) if tracked_request else None
            if tracked_request and remaining == 0:
                self.set_finished_request(req_id)
            if req_meta.event_id is not None:
                with self.completed_events_lock:
                    self.completed_events[req_meta.event_id] = 1
            self.request_queue.task_done()

    def _store_boundary_puts(self, req_meta: ReqMeta) -> bool:
        """Store complete pages/checkpoints under their exact boundary keys."""
        current_event = req_meta.current_event
        # A boundary value is a complete physical page/checkpoint, keyed by
        # its logical hash boundary. Never slice a head-major page by bytes.
        boundary_values = {}
        assert req_meta.boundary_puts is not None
        for group, block, boundary in req_meta.boundary_puts:
            if block <= 0 or boundary <= 0 or boundary % self.token_database.hash_block_size:
                raise ValueError("Invalid Core boundary-state handoff")
            index = boundary // self.token_database.hash_block_size - 1
            if index >= len(req_meta.block_hashes):
                raise ValueError("Boundary state has no committed hash")
            key = self.token_database._get_key_prefix(group) + block_hash_to_str(req_meta.block_hashes[index])
            page = self._get_block_size(group)
            addrs, sizes, _ = self._prepare_value(0, page, [], kv_cache_group_id=group, block_id=block)
            if not addrs or len(addrs) != len(sizes):
                raise ValueError("Boundary state has no transferable buffers")
            boundary_values[key] = (addrs, sizes)
        keys = list(boundary_values)
        missing_indices = self._get_missing_indices(keys, req_id=req_meta.req_id)
        if missing_indices is None:
            return False
        if not missing_indices:
            return True
        if current_event is not None:
            current_event.synchronize()
        keys = [keys[index] for index in missing_indices]
        adds = [boundary_values[key][0] for key in keys]
        sizes = [boundary_values[key][1] for key in keys]
        # Boundary keys belong to the same conversation as normal saves,
        # so keep session affinity for their placement as well.
        session_ids = [req_meta.affinity_session_id] * len(keys)
        result = self.m_store.put(keys, adds, sizes, session_ids)
        if isinstance(result, list):
            if len(result) != len(keys) or not all(result):
                return False
        elif result is False:
            return False
        return True

    def _build_cpu_stored_events(
        self,
        req_meta: ReqMeta,
        group_id: int,
        token_len: int,
        stored_ranges: list[tuple[int, int]],
    ) -> list[BlockStored]:
        """Build one event per complete grain covered by these stored ranges.

        A grain is included only when one range covers it fully, so a TP shard
        cannot advertise another worker's unfinished blocks. Parent hashes stay
        on the global chain. ``block_size`` is this group's store grain, the
        same span as ``token_ids``. ``group_idx`` selects the replication
        factor the scheduler uses to wait for the other writers of this block.
        """
        group_block_size = self._get_block_size(group_id)
        if group_block_size <= 0 or token_len < group_block_size:
            return []
        hash_block_size = getattr(self.token_database, "hash_block_size", group_block_size)
        try:
            grouped_hashes = get_block_hashes(
                req_meta.block_hashes,
                group_block_size,
                hash_block_size,
            )
        except AssertionError:
            return []
        all_hashes = [maybe_convert_block_hash(block_hash) for block_hash in grouped_hashes]
        num_blocks = min(token_len // group_block_size, len(all_hashes))
        stored_blocks = {
            block_idx
            for start, end in stored_ranges
            for block_idx in range(
                max(0, (start + group_block_size - 1) // group_block_size),
                min(end // group_block_size, num_blocks),
            )
        }
        stored_events: list[BlockStored] = []
        for block_idx in sorted(stored_blocks):
            start = block_idx * group_block_size
            end = start + group_block_size
            tokens = self.get_event_token_ids(req_meta, start, end + self.num_hash_lookahead_tokens)
            if self.num_hash_lookahead_tokens and not tokens:
                continue
            stored_event = BlockStored(
                block_hashes=[all_hashes[block_idx]],
                parent_block_hash=all_hashes[block_idx - 1] if block_idx > 0 else None,
                token_ids=tokens[:group_block_size] if tokens is not None else None,
                block_size=group_block_size,
                lora_id=None,
                medium="cpu",
                lora_name=None,
                group_idx=group_id,
                lookahead_token_ids=[tokens[group_block_size:]] if self.num_hash_lookahead_tokens and tokens else None,
            )
            stored_events.append(stored_event)
            logger.debug("Built kv cache event '%s'", stored_event)
        return stored_events

    def _record_cpu_store_events(
        self,
        req_meta: ReqMeta,
        group_id: int,
        token_len: int,
        stored_ranges: list[tuple[int, int]],
    ) -> None:
        """Queue events for the complete grains in these stored ranges."""
        if not self.enable_kv_event or not stored_ranges:
            return
        stored_events = self._build_cpu_stored_events(
            req_meta,
            group_id,
            token_len,
            stored_ranges,
        )
        if stored_events:
            self.update_kv_event(stored_events)

    def _tp_replicas(self, group_id: int) -> int:
        """Number of TP replicas used to distribute this group's block writes.

        ``put_step`` splits blocks across KV-head replicas. DCP and align-state
        Mamba groups keep every TP rank on the same blocks. KVPP forces
        ``put_step`` to 1, so each worker keeps the same logical blocks.
        """
        align_state_group = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
        if self.dcp_size > 1 or align_state_group:
            return 1
        return self.put_step

    def block_write_sharding(self, group_id: int = 0) -> tuple[int, int]:
        """Return (shard_rank, shard_size) selecting the blocks this rank publishes.

        With DCP the mapping is shared with the BlockStored quorum (see
        dcp_write_layout): when all TP ranks hold identical KV
        (put_step == tp_size, e.g. MLA), block ownership rotates across the
        DCP replica groups so every @dcp shard key has exactly one writer and
        no two ranks race on the same key; otherwise every rank writes every
        block under its own unique keys.

        Without DCP, blocks are distributed across PCP ranks and KV-head TP
        replicas (put_step) so that each block is written exactly once.
        Ownership keys on the absolute block index (see _iter_token_chunks),
        so it cannot shift when ranks' save frontiers diverge:
            PCP=2, TP=4, KV heads=2, tp_replicas=2:
            PCP  TP (KV 0 / KV 1)  shard_rank  owned block indices
             0        0 / 2            0      0, 4, ...
             0        1 / 3            1      1, 5, ...
             1        0 / 2            2      2, 6, ...
             1        1 / 3            3      3, 7, ...
        """
        if self.dcp_size > 1:
            align_state_group = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
            shard_rank, shard_size, _ = dcp_write_layout(
                self.tp_rank,
                self.tp_size,
                self.pcp_rank,
                self.pcp_size,
                self.dcp_size,
                self.put_step,
                align_state=align_state_group,
            )
            return shard_rank, shard_size
        tp_replicas = self._tp_replicas(group_id)
        shard_rank = self.pcp_rank * tp_replicas + self.tp_rank % tp_replicas
        return shard_rank, self.pcp_size * tp_replicas

    def _handle_stored_request(self, req_meta: ReqMeta) -> bool:
        """Store missing KV chunks; log validation/PUT failures and return False."""
        if req_meta.can_save is False:
            return False
        token_len = req_meta.token_len_chunk
        req_id = req_meta.req_id
        current_event = req_meta.current_event
        if req_meta.boundary_puts and not self._store_boundary_puts(req_meta):
            return False
        try:
            store_masks = self.token_database.store_mask(token_len, req_meta.num_prompt_tokens)
        except AssertionError as exc:
            logger.debug("Skip AscendStore store mask for unaligned request %s: %s", req_id, exc)
            store_masks = None
        load_spec = req_meta.load_spec
        skip_start = load_spec.vllm_cached_tokens if load_spec is not None else 0
        skip_end = load_spec.store_skip_tokens if load_spec is not None else 0
        save_start_token = self.get_saved_offset(req_id)

        def should_skip(start: int, end: int, group_save_start: int) -> bool:
            # This is the worker's durable high-water mark and intentionally
            # may lag ReqMeta.save_start_token. In Decode-only mode the first
            # job therefore checks the complete prefix and can restore missing
            # ancestors of the new Decode block. After a successful store it
            # advances, avoiding a full-prefix lookup on later boundaries.
            if end <= group_save_start:
                return True
            return skip_end > skip_start and start >= skip_start and end <= skip_end

        group_ids = self.token_database.project_group_ids(req_meta.kv_cache_group_ids or [0])
        for group_id in group_ids:
            group_block_size = self._get_block_size(group_id)

            group_store_mask = (
                store_masks[group_id] if store_masks is not None and group_id < len(store_masks) else None
            )
            if group_store_mask is not None and not group_store_mask:
                continue

            starts: list[int] = []
            ends: list[int] = []
            keys: list[str] = []
            key_block_ids: list[int] = []
            block_ids = req_meta.block_ids_by_group[group_id]
            align_state_group = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
            # Align-state slots below the saved extent can become valid later.
            save_start = 0 if align_state_group else save_start_token

            def chunk_filter(
                start: int,
                group_block_size=group_block_size,
                save_start=save_start,
            ) -> bool:
                return not should_skip(start, start + group_block_size, save_start)

            if group_id in self.sharded_mamba_group_ids:
                # Each TP/PCP rank saves its own head shard for every candidate checkpoint.
                shard_rank, shard_size = 0, 1
            else:
                shard_rank, shard_size = self.block_write_sharding(group_id)
            iterator = self.token_database.process_token_key_strings_with_block_ids(
                token_len,
                req_meta.block_hashes,
                block_ids,
                kv_cache_group_id=group_id,
                chunk_filter=chunk_filter,
                shard_rank=shard_rank,
                shard_size=shard_size,
                chunk_mask=group_store_mask,
            )
            for start, end, key, _block_hash, block_id in iterator:
                starts.append(start)
                ends.append(end)
                keys.append(key)
                key_block_ids.append(block_id)

            if not keys:
                continue
            partitions = getattr(self.token_database, "partitions", None)
            missing_indices: list[int] | None
            if self.kv_role == "kv_consumer" and partitions is not None and len(partitions) > 1:
                # Decode consumers split one logical block across Prefill PP
                # ranks. A partial prior PUT must be retried, so require every
                # partition key to exist before skipping the logical block.
                exists_states = self.lookup_store_keys(keys, kv_cache_group_id=group_id, req_id=req_id)
                if exists_states is None:
                    return False
                missing_indices = [index for index, exists in enumerate(exists_states) if not exists]
            else:
                missing_indices = self._get_missing_indices(
                    keys, require_exists_check=self.enable_kv_event, req_id=req_id
                )
            if missing_indices is None:
                return False
            if not missing_indices:
                continue
            starts = [starts[index] for index in missing_indices]
            ends = [ends[index] for index in missing_indices]
            keys = [keys[index] for index in missing_indices]
            key_block_ids = [key_block_ids[index] for index in missing_indices]

            logger.debug(
                "Storing KV cache for %d out of %d blocks for request %s in group %d",
                len(keys),
                token_len // group_block_size,
                req_id,
                group_id,
            )
            addrs = []
            sizes = []
            logger.debug(
                "KV pool put request=%s group=%d token_len=%d keys=%d sample_keys=%s",
                req_id,
                group_id,
                token_len,
                len(keys),
                keys[:3],
            )
            stored_ranges: list[tuple[int, int]] = []
            prepared_keys: list[str] = []
            prepared_addrs: list[list[int]] = []
            prepared_sizes: list[list[int]] = []
            for index, start in enumerate(starts):
                addr, size, _ = self._prepare_value(
                    start,
                    ends[index],
                    block_ids,
                    kv_cache_group_id=group_id,
                    block_id=key_block_ids[index],
                )
                if not addr or not size:
                    pp_rank = (
                        self.token_database.metadata[group_id].pp_rank
                        if group_id < len(self.token_database.metadata)
                        else "unknown"
                    )
                    logger.warning(
                        "Skipping KV pool key without local descriptors: request=%s group=%d pp_rank=%s key=%s",
                        req_id,
                        group_id,
                        pp_rank,
                        keys[index],
                    )
                    continue
                stored_ranges.append((start, ends[index]))
                prepared_keys.append(keys[index])
                prepared_addrs.append(addr)
                prepared_sizes.append(size)

            keys = prepared_keys
            addrs = prepared_addrs
            sizes = prepared_sizes
            if not keys:
                continue

            logical_key_count = len(keys)
            if self.kv_role == "kv_consumer":
                keys, addrs, sizes = self._decode_adaptor_prefill_pp(
                    keys,
                    addrs,
                    sizes,
                    kv_cache_group_id=group_id,
                )
            if not keys or len(keys) % logical_key_count != 0:
                logger.error(
                    "Invalid PP key expansion for request %s: logical=%d physical=%d",
                    req_id,
                    logical_key_count,
                    len(keys),
                )
                return False
            if current_event is not None:
                current_event.synchronize()
                # This request's readiness event covers all subsequent group PUTs.
                current_event = None
            # Session-affinity placement: all keys in this batch belong to the
            # same request/conversation. Prefer the vLLM session id so different
            # turns of one conversation co-locate; fall back to req_id for
            # legacy callers that do not provide a session.
            affinity_id = req_meta.affinity_session_id
            session_ids = [affinity_id] * len(keys)
            put_result: bool | list[bool] | None
            if self.host_memory_group_ids:
                memory_location = (
                    MemoryLocation.HOST if group_id in self.host_memory_group_ids else MemoryLocation.DEVICE
                )
                put_result = self.m_store.put(keys, addrs, sizes, session_ids, memory_location=memory_location)
                if put_result is None:
                    logger.error("KV store returned no bulk PUT status for request %s", req_id)
                    return False
            else:
                put_result = self.m_store.put(keys, addrs, sizes, session_ids)
            if isinstance(put_result, list):
                if len(put_result) != len(keys):
                    logger.error("KV store backend returned %s results for %s keys", len(put_result), len(keys))
                    return False
                if not all(put_result):
                    # PP expansion keeps each logical key's physical keys
                    # contiguous. Publish only fully stored logical blocks.
                    physical_keys_per_logical = len(put_result) // logical_key_count
                    successful_ranges = [
                        stored_range
                        for index, stored_range in enumerate(stored_ranges)
                        if all(put_result[index * physical_keys_per_logical : (index + 1) * physical_keys_per_logical])
                    ]
                    self._record_cpu_store_events(req_meta, group_id, token_len, successful_ranges)
                    logger.error("KV store backend partially failed to put request %s", req_id)
                    return False
            elif put_result is False:
                logger.error("KV store backend failed to put request %s", req_id)
                return False
            self._record_cpu_store_events(req_meta, group_id, token_len, stored_ranges)
        return True


class KVCacheStoreRecvingThread(_WholeBlockKVTransferThread):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int = 1,
        ready_event: threading.Event | None = None,
        invalid_block_ids: set[int] | None = None,
        invalid_block_ids_lock: threading.Lock | None = None,
        worker: Any = None,
        record_operation: Callable[[str, float, int], None] | None = None,
        host_memory_group_ids: frozenset[int] = frozenset(),
        evidence_buffer: Any | None = None,
        evidence_num_layers: int = 0,
        evidence_certification: str = "none",
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheStoreRecvingThread",
        )
        self.host_memory_group_ids = host_memory_group_ids
        self._invalid_block_ids = invalid_block_ids if invalid_block_ids is not None else set()
        self._invalid_block_ids_lock = invalid_block_ids_lock or threading.Lock()
        self.worker = worker
        self._record_operation_cb = record_operation
        # The hole-repair evidence hand-off buffer (None disables the
        # evidence path; the load handler then behaves exactly as before).
        self._evidence_buffer = evidence_buffer
        # The evidence accounting facts, passed EXPLICITLY by the worker
        # (never read through self.worker: this thread receives a worker
        # ONLY on the tp_mismatch path, which the evidence gate refuses,
        # so an evidence-active thread ALWAYS runs with worker=None).
        self._evidence_num_layers = evidence_num_layers
        self._evidence_certification = evidence_certification

    def _handle_request_exception(self, request_data: ReqMeta) -> None:
        # A crashed async attempt's evidence is dropped before the thread
        # dies. The identity-matched drop only: an identity-blind drop could
        # destroy a NEWER attempt's registered evidence (an availability loss
        # -- the delivery would fail closed with the terminal attestation
        # lost), and a crashed no-identity handler must never destroy a
        # REGISTERED attempt's evidence.
        if self._evidence_buffer is not None and isinstance(request_data, ReqMeta):
            self._evidence_buffer.drop_if_identity(
                request_data.req_id,
                getattr(getattr(request_data, "load_spec", None), "transfer_generation", None),
            )
        # run() holds the submission lock, and _handle_request already
        # acknowledged the current item in its finally block.
        failed = [request_data]
        while True:
            try:
                queued = self.request_queue.get_nowait()
            except queue.Empty:
                break
            if queued is not None:
                failed.append(queued)
            self.request_queue.task_done()
        # A receive that failed with an unknown transport writer state on a
        # Core without the quarantine contract must never be published as a
        # terminal: its claim's blocks may still be written.
        failed = [request for request in failed if request.req_id not in self._uncertain_writer_req_ids]
        self._finish_failed_receives(failed)

    def _reject_failed_submission(self, request_data: ReqMeta) -> None:
        super()._reject_failed_submission(request_data)
        self._finish_failed_receives([request_data])

    def _finish_failed_receives(self, requests: list[ReqMeta]) -> None:
        uncertain = getattr(self, "_uncertain_writer_req_ids", ())
        requests = [request for request in requests if request.req_id not in uncertain]
        if not requests:
            return
        logger.error("KV pool receive failed for requests=%s", [request.req_id for request in requests])
        for request in requests:
            request.can_save = False
        self.save_disabled.set()
        self._invalidate_failed_request_blocks(requests)
        # Publish failure and receive completion together for scheduler polling.
        with self.done_task_lock:
            self.failed_requests.update(request.req_id for request in requests if len(request.block_ids_by_group) > 1)
            self.finished_requests.update(request.req_id for request in requests)
            generation_map = getattr(self, "finished_request_generations", None)
            if generation_map is None:
                generation_map = {}
                self.finished_request_generations = generation_map
            for request in requests:
                generation = getattr(getattr(request, "load_spec", None), "transfer_generation", None)
                if generation is None:
                    generation_map.pop(request.req_id, None)
                else:
                    generation_map[request.req_id] = generation

    def get_and_clear_receive_results(
        self, loading_req_ids: set[str], preempted_req_ids: set[str]
    ) -> tuple[set[str], set[str]]:
        """Consume each completed receive with its failure status under the same lock."""
        finished, failed, _ = self.get_and_clear_receive_results_with_generations(loading_req_ids, preempted_req_ids)
        return finished, failed

    def get_and_clear_receive_results_with_generations(
        self, loading_req_ids: set[str], preempted_req_ids: set[str]
    ) -> tuple[set[str], set[str], dict[str, int]]:
        """Consume completed receives, failures and attempt generations atomically."""
        with self.done_task_lock:
            generation_map = getattr(self, "finished_request_generations", None)
            if generation_map is None:
                generation_map = {}
                self.finished_request_generations = generation_map
            self.finished_requests.difference_update(preempted_req_ids)
            self.failed_requests.difference_update(preempted_req_ids)
            for req_id in preempted_req_ids:
                generation_map.pop(req_id, None)
            finished = self.finished_requests & loading_req_ids
            failed = self.failed_requests & finished
            self.finished_requests.difference_update(finished)
            self.failed_requests.difference_update(failed)
            generations = {req_id: generation for req_id, generation in generation_map.items() if req_id in finished}
            for req_id in finished:
                generation_map.pop(req_id, None)
        return finished, failed, generations

    def _handle_request(self, req_meta: ReqMeta):
        try:
            load_spec = req_meta.load_spec
            req_id = req_meta.req_id
            if load_spec is None:
                logger.error("KV pool async recv request %s has no load spec; skip load.", req_id)
                self.set_finished_request(req_id)
                return

            token_len = load_spec.token_len
            # The attempt identity is captured ONCE here, from the load spec
            # the scheduler-role connector built at admission; every finished
            # record of this handler echoes it unchanged (never a current
            # request lookup).
            generation = load_spec.transfer_generation
            # Per-attempt evidence bookkeeping. The transfer identity is
            # captured ONCE here, from the load spec the scheduler-role
            # connector built when the attempt was scheduled -- never
            # re-read at emission time, so a delayed old attempt can never
            # inherit a newer attempt's identity.
            evidence = None
            if self._evidence_buffer is not None and load_spec.transfer_generation is not None:
                # The accounting facts come from the thread's EXPLICIT
                # constructor parameters, never from self.worker (which is
                # None in every evidence-active deployment).
                evidence = AscendStoreAttemptEvidence(
                    req_id=req_id,
                    transfer_generation=load_spec.transfer_generation,
                    num_layers=self._evidence_num_layers,
                    block_size=self._get_block_size(0),
                    restored_extent=min(load_spec.pool_hit_tokens, load_spec.kvpool_cached_tokens),
                    certification_mode=self._evidence_certification,
                )
                self._evidence_buffer.start_attempt(evidence)
            if self.worker is not None and getattr(self.worker, "tp_mismatch", False):
                group_block_size = self._get_block_size(0)
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size
                loaded = self.worker._load_kv_tp_mismatch(
                    req_meta.block_hashes,
                    req_meta.block_ids_by_group[0],
                    token_len,
                    mask_num,
                )
                if loaded is False:
                    self._finish_failed_receives([req_meta])
                else:
                    self.set_finished_request(req_id, generation)
                return

            addr_list = []
            size_list = []
            key_list = []
            block_id_list: list[int] = []
            memory_locations: list[MemoryLocation] | None = [] if self.host_memory_group_ids else None
            logical_id_list: list[int] = []
            group_ids = self.token_database.project_group_ids(req_meta.kv_cache_group_ids or [0])
            load_masks = self.token_database.load_mask(req_meta.block_hashes, token_len)
            tail_boundaries = {boundary.group_id: boundary.num_tokens for boundary in load_spec.tail_key_boundaries}
            for group_id in group_ids:
                block_ids = req_meta.block_ids_by_group[group_id]
                group_block_size = self._get_block_size(group_id)
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size

                def chunk_filter(start: int, group_id=group_id) -> bool:
                    return self.token_database.mask_allows_chunk(load_masks, group_id, start)

                token_iter = self.token_database.process_token_key_strings_with_block_ids(
                    token_len,
                    req_meta.block_hashes,
                    block_ids,
                    mask_num,
                    kv_cache_group_id=group_id,
                    chunk_filter=chunk_filter,
                    tail_key_boundary=tail_boundaries.get(group_id),
                )
                for start, end, key, _block_hash, block_id in token_iter:
                    if evidence is not None and group_id == 0:
                        # Evidence counts single-group (block, layer) cells:
                        # one cell per expected block, layers folded. Use the
                        # physical id the iterator resolved (not block_ids[logical]:
                        # the iterator applies a block-table offset).
                        logical = start // group_block_size
                        evidence.note_expected_block(logical)
                        evidence.block_ids[logical] = block_id
                    addr, size, block_id = self._prepare_value(
                        start,
                        end,
                        block_ids,
                        kv_cache_group_id=group_id,
                        block_id=block_id,
                    )
                    key_list.append(key)
                    addr_list.append(addr)
                    size_list.append(size)
                    block_id_list.append(block_id)
                    if memory_locations is not None:
                        memory_locations.append(
                            MemoryLocation.HOST if group_id in self.host_memory_group_ids else MemoryLocation.DEVICE
                        )
                    logical_id_list.append(start // group_block_size)
                if evidence is not None and group_id == 0:
                    # The scheduler's expected set is the transfer promise, not
                    # only the keys the enumeration attempted: an unhashed or
                    # filtered tail is expected-but-failed, never silently
                    # dropped (never treat a missing key as proof).
                    evidence.note_promised_range(
                        load_spec.vllm_cached_tokens // group_block_size,
                        -(-load_spec.kvpool_cached_tokens // group_block_size),
                    )
            if not key_list:
                if evidence is not None:
                    # Nothing to load for this rank: a terminal but VACUOUS
                    # attempt (empty expected set). The scheduler's
                    # completeness gate refuses to count a vacuous
                    # attestation, so the delivery fails closed -- never a
                    # non-terminal entry left parked in the buffer.
                    evidence.finalize()
                self.set_finished_request(req_id, generation)
                return
            # With explicit memory locations, rotate keys within each group and restore input order.
            # Otherwise rotate the whole batch together with its block IDs.
            rotation = self.tp_rank % len(key_list)
            if memory_locations is None and rotation:
                key_list = key_list[rotation:] + key_list[:rotation]
                addr_list = addr_list[rotation:] + addr_list[:rotation]
                size_list = size_list[rotation:] + size_list[:rotation]
                block_id_list = block_id_list[rotation:] + block_id_list[:rotation]
                # The logical block indices ride along with the block IDs.
                logical_id_list = logical_id_list[rotation:] + logical_id_list[:rotation]
            logger.debug(
                "KV pool async recv calls backend get request=%s token_len=%d groups=%s keys=%d sample_keys=%s",
                req_id,
                token_len,
                group_ids,
                len(key_list),
                key_list[:3],
            )
            load_get_start = time.perf_counter()
            writer_unknown = False
            if memory_locations is None:
                get_with_state = writer_state_getter(self.m_store)
                if get_with_state is not None:
                    ret, writer_unknown = get_with_state(key_list, addr_list, size_list)
                else:
                    ret = self.m_store.get(key_list, addr_list, size_list)
            else:
                ret, writer_unknown = _get_bulk_by_memory_location_with_state(
                    self.m_store,
                    key_list,
                    addr_list,
                    size_list,
                    tp_rank=self.tp_rank,
                    memory_locations=memory_locations,
                )
            if self._record_operation_cb is not None:
                self._record_operation_cb(
                    "load_get",
                    time.perf_counter() - load_get_start,
                    len(key_list),
                )
            if writer_unknown:
                # The GET failed without the transport being known to be
                # finished: no record below may say otherwise.
                self._handle_uncertain_writer(
                    req_meta,
                    key_list,
                    block_id_list,
                    ret,
                    evidence,
                    time.perf_counter() - load_get_start,
                    generation,
                )
                return
            if evidence is not None:
                # The structured evidence channel owns load failures when the
                # evidence path is active: the flat request-level and
                # per-block channels would race the repair admission (the
                # scheduler's conflict rules dissolve any plan they touch),
                # and the evidence gates already fail the delivery closed on
                # every unrepresentable shape. Terminality precedes the
                # finished signal, so the drained pass observes a final
                # accounting.
                if ret is None or len(ret) != len(block_id_list):
                    evidence.note_blocks_failed(sorted(evidence.expected_blocks))
                else:
                    for logical, code in zip(logical_id_list, ret):
                        evidence.note_block_outcome(logical, code == 0)
                evidence.finalize()
                self.set_finished_request(req_id, generation)
                return
            # A hybrid request must acknowledge a failed import as a unit.
            if (
                memory_locations is not None
                or len(req_meta.block_ids_by_group) > 1
                or getattr(self.m_store, "strict_get_results", False) is True
            ):
                if ret is None or len(ret) != len(key_list) or any(r != 0 for r in ret):
                    self._finish_failed_receives([req_meta])
                    return
            else:
                if ret is not None and len(ret) != len(key_list):
                    logger.error("KV GET count mismatch req=%s expected=%d actual=%d", req_id, len(key_list), len(ret))
                if ret is None or len(ret) != len(key_list) or any(r != 0 for r in ret):
                    codes = ret if ret is not None and len(ret) == len(key_list) else [1] * len(key_list)
                    missing_block_ids = record_failed_blocks(block_id_list, codes)
                    with self._invalid_block_ids_lock:
                        self._invalid_block_ids.update(missing_block_ids)
            logger.debug(
                "KV pool async recv backend get returned request=%s token_len=%d groups=%s keys=%d",
                req_id,
                token_len,
                group_ids,
                len(key_list),
            )
            self.set_finished_request(req_id, generation)
        except BatchResultShapeError as exc:
            logger.error("Invalid KV GET results for request %s: %s", req_meta.req_id, exc)
            self._finish_failed_receives([req_meta])
        finally:
            self.request_queue.task_done()


def record_failed_blocks(
    block_ids: list[int],
    ret_codes: list[int],
) -> set[int]:
    failed_blocks: set[int] = set()
    if ret_codes is None:
        ret_codes = []
    for index, block_id in enumerate(block_ids):
        # A missing per-key mapping (short result array) cannot prove success:
        # fail that block closed instead of silently dropping it from the zip.
        if index >= len(ret_codes) or ret_codes[index] != 0:
            failed_blocks.add(block_id)
    if failed_blocks:
        logger.error(
            "Failed to load blocks. failed_count=%d, failed_blocks=%s. Check block availability and memory state.",
            len(failed_blocks),
            failed_blocks,
        )
    return failed_blocks
