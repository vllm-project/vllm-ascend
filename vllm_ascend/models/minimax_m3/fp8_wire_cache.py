# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MiniMax M3 transfer pages and registration policy. Keep model and device imports out of the scheduler."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import logger
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.v1.request import Request

PAGE_SIZE = 128
WIRE_PAGES = "minimax_fp8_wire_pages"
WIRE_MODULE = "vllm_ascend.models.minimax_m3.fp8_wire_connector"
# D80 K and V planes for global layers [4, 56). Budget across the pipeline
# so every stage agrees on slot IDs even when their layer counts differ.
WIRE_SLOT_BYTES = 2 * PAGE_SIZE * 80 * 52
WIRE_TARGET_BYTES_PER_STAGE = 4 * 1024**3


def fp8_bnbd_views(caches):
    """Interpret fallback storage as [block, head, token, dim] without moving bytes."""
    import torch

    key, value = caches[:2]
    if (
        key.ndim != 4
        or key.shape != value.shape
        or key.shape[1] != PAGE_SIZE
        or key.shape[2] not in (1, 2, 4)
        or key.shape[3] != 128
        or key.device != value.device
    ):
        raise ValueError("MiniMax FP8 fallback expects matching [blocks, 128, heads, 128] caches")
    blocks, tokens, heads, dim = key.shape
    for t in (key, value):
        if (
            t.dtype != torch.float8_e4m3fn
            or t.stride(0) < tokens * heads * dim
            or t.stride()[1:] != (heads * dim, dim, 1)
        ):
            raise ValueError("MiniMax FP8 fallback needs disjoint pages and contiguous page interiors")
    return key.view(blocks, heads, tokens, dim), value.view(blocks, heads, tokens, dim)


def _auto_wire_pages(config: "VllmConfig") -> int:
    scheduler = config.scheduler_config
    request_pages = cdiv(config.model_config.max_model_len, PAGE_SIZE)
    # Aim for one prefill chunk per in-flight sequence. This is a shared
    # pool, not a per-sequence allocation. Leave room for one full prompt.
    chunk_pages = min(request_pages, cdiv(scheduler.max_num_batched_tokens, PAGE_SIZE))
    budget = WIRE_TARGET_BYTES_PER_STAGE * config.parallel_config.pipeline_parallel_size // WIRE_SLOT_BYTES
    return max(request_pages + 1, min(budget, scheduler.max_num_seqs * chunk_pages + 1))


def needs_head_views(config: "VllmConfig", extra: dict | None = None) -> bool:
    """Split each plane only when D collects multiple single-head P shards."""
    transfer = config.kv_transfer_config
    if extra is None:
        extra = transfer.kv_connector_extra_config
    heads = config.model_config.hf_text_config.num_key_value_heads
    tp = config.parallel_config.tensor_parallel_size
    producer = transfer.kv_role == "kv_producer"
    peer = extra.get("decode" if producer else "prefill")
    if not isinstance(peer, dict) or type(peer.get("tp_size")) is not int:
        return False
    p_tp, d_tp = (tp, peer["tp_size"]) if producer else (peer["tp_size"], tp)
    return heads == 4 and p_tp >= heads and p_tp % heads == 0 and d_tp in (1, 2)


def _eligible(config: "VllmConfig") -> bool:
    model = config.model_config
    text = model.hf_text_config
    if getattr(text, "num_hidden_layers", None) != 60:
        return False
    sparse = getattr(text, "sparse_attention_config", None)
    if sparse:
        freq = sparse.get("sparse_attention_freq") or ()
        if len(freq) != 60 or not all(freq):
            return False
        block_size = sparse.get("sparse_block_size")
    else:
        if tuple(getattr(text, "layer_types", None) or ()) != ("minimax_m3_sparse",) * 60:
            return False
        block_size = getattr(text, "index_block_size", None)

    import torch

    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    parallel = config.parallel_config
    cache = config.cache_config
    kv_heads = getattr(text, "num_key_value_heads", None)
    consumer = config.kv_transfer_config.kv_role == "kv_consumer"
    return (
        model.dtype == torch.bfloat16
        and getattr(text, "head_dim", None) == 128
        and block_size == PAGE_SIZE
        and cache.cache_dtype in ("fp8", "fp8_e4m3")
        and cache.block_size == PAGE_SIZE
        and not cache.kv_cache_dtype_skip_layers
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and isinstance(kv_heads, int)
        and kv_heads > 0
        and (needs_head_views(config) if consumer else parallel.tensor_parallel_size % kv_heads == 0)
        and get_ascend_device_type() == AscendDeviceType.A5
    )


def configure(config: "VllmConfig") -> None:
    """Select matching Pull views before MultiConnector splits its children."""
    from vllm_ascend.ascend_config import is_draft_config_context

    transfer = config.kv_transfer_config
    if transfer is None or transfer.kv_connector_module_path or is_draft_config_context():
        return
    extra = transfer.kv_connector_extra_config
    if not isinstance(extra, dict):
        return
    if transfer.kv_role == "kv_consumer":
        if transfer.kv_connector == "MooncakeConnectorV2" and not extra.get("use_layerwise") and _eligible(config):
            transfer.kv_connector_module_path = WIRE_MODULE
        return
    if transfer.kv_role != "kv_producer":
        return
    target: dict | None
    if transfer.kv_connector == "MooncakeConnectorV2":
        target = extra
    elif transfer.kv_connector == "MultiConnector":
        target = _pooled_wire_config(extra, default=True)
        if target is None:
            return
        if extra["connectors"][0].get("kv_connector_module_path"):
            return
    else:
        return
    if target.get("use_layerwise"):
        wire_capacity(transfer)  # Reject an explicit nonzero override for push.
        return
    # The consumer selects four components from the TP pair before it sees P's registration.
    eligible = _eligible(config)
    eager = config.model_config.enforce_eager
    capacity = wire_capacity(transfer) if WIRE_PAGES in target or WIRE_PAGES in extra else None
    if eligible and needs_head_views(config, target) and (not eager or capacity == 0):
        raise ValueError("MiniMax multi-head Pull requires eager prefill and a nonzero minimax_fp8_wire_pages pool")
    if not (eligible and eager):
        if capacity:
            raise ValueError("MiniMax FP8 wire pages require an eligible A5 FP8 eager producer")
        return
    if capacity == 0:
        return
    if capacity is None:
        capacity = _auto_wire_pages(config)
    resolved: dict = {**target, WIRE_PAGES: capacity}
    if transfer.kv_connector == "MultiConnector":
        pull, store = extra["connectors"]
        children = [{**pull, "kv_connector_module_path": WIRE_MODULE, "kv_connector_extra_config": resolved}, store]
        resolved = {**extra, "connectors": children}
        logger.warning_once("MiniMax FP8 prefill needs a fresh pool or separate namespace from compact prefill")
    else:
        transfer.kv_connector_module_path = WIRE_MODULE
    transfer.kv_connector_extra_config = resolved
    logger.info("MiniMax native FP8 prefill enabled with %d compact transfer pages per layer", capacity)


def _pooled_wire_config(extra: dict, *, default: bool = False) -> dict | None:
    # The model sees the parent MultiConnector, the scheduler and worker see its V2 child.
    if extra.get(WIRE_PAGES):
        raise ValueError("Set minimax_fp8_wire_pages on the MooncakeConnectorV2 child")
    children = extra.get("connectors")
    if not isinstance(children, (list, tuple)):
        return None
    configs = [
        (child.get("kv_connector_extra_config") or {}) if isinstance(child, dict) else None for child in children
    ]
    explicit = any(isinstance(config, dict) and config.get(WIRE_PAGES) for config in configs)
    if not explicit and not default:
        return None

    error = "MiniMax FP8 pooled prefill requires V2 pull followed by layerwise AscendStore with lookup"
    if len(children) != 2:
        if default:
            return None
        raise ValueError(error)
    mooncake, store = configs
    if (
        not isinstance(mooncake, dict)
        or not isinstance(store, dict)
        or any(child.get("kv_role") != "kv_producer" for child in children)
        or children[0].get("kv_connector_module_path") not in (None, WIRE_MODULE)
        or children[1].get("kv_connector_module_path")
        or children[0].get("kv_connector") != "MooncakeConnectorV2"
        or children[1].get("kv_connector") != "AscendStoreConnector"
        or store.get(WIRE_PAGES)
        or not store.get("use_layerwise")
        or not store.get("enable_lookup")
    ):
        if default:
            return None
        raise ValueError(error)
    return mooncake


def wire_capacity(transfer: "KVTransferConfig | None") -> int:
    if getattr(transfer, "kv_role", None) != "kv_producer":
        return 0
    extra = getattr(transfer, "kv_connector_extra_config", None)
    if not isinstance(extra, dict):
        return 0
    connector = getattr(transfer, "kv_connector", None)
    if connector == "MultiConnector":
        extra = _pooled_wire_config(extra) or {}
        connector = "MooncakeConnectorV2"
    count = extra.get(WIRE_PAGES, 0)
    if type(count) is int and count == 0:
        return 0
    if type(count) is not int or count < 1 or connector != "MooncakeConnectorV2" or extra.get("use_layerwise"):
        raise ValueError("MiniMax FP8 producer requires a positive page count and direct V2 pull")
    return count


@dataclass
class _WirePage:
    key: tuple
    slot: int
    valid_tokens: int = 0
    users: int = 0


@dataclass
class _RequestLease:
    request: "Request"
    generation: int
    blocks: list[int] = field(default_factory=list)
    pages: list[_WirePage] = field(default_factory=list)
    staged_tokens: int = 0
    copied: int = 0

    @property
    def reused(self) -> int:
        return self.staged_tokens - self.copied


class WireCache:
    """Pin compact pages until the pull completes. Only complete, hashed pages enter the LRU."""

    def __init__(self, capacity: int):
        # Slot zero is the null page.
        self.free = list(range(capacity - 1, 0, -1))
        self.evictable: OrderedDict[tuple, None] = OrderedDict()
        self.entries: dict[tuple, _WirePage] = {}
        self.live: dict[str, _RequestLease] = {}
        self.completed = 0
        self.generation = 0

    def reset(self) -> None:
        # Block IDs and hashes can repeat after a weight update. Old leases
        # keep their slots until ACK, including pages shared by several pulls.
        self.generation += 1
        for key in self.evictable:
            self.free.append(self.entries.pop(key).slot)
        self.evictable.clear()

    def can_admit(self, tokens: int, request_id: str | None = None) -> bool:
        if request_id in self.live:
            return True
        # Reserve pages for the remaining prompt even if no prefix hits.
        pending = sum(
            cdiv(lease.request.num_prompt_tokens, PAGE_SIZE) - len(lease.pages) for lease in self.live.values()
        )
        return cdiv(tokens, PAGE_SIZE) + pending <= len(self.free) + len(self.evictable)

    def admit(self, request: "Request", num_external_tokens: int = 0) -> None:
        # MultiConnector routes native prefix hits to AscendStore and passes zero here.
        if num_external_tokens:
            raise ValueError("MiniMax FP8 wire cannot load a remote prefix through Mooncake V2")
        self.release(request.request_id)
        self.live[request.request_id] = _RequestLease(request, self.generation)

    def release(self, request_id: str) -> None:
        lease = self.live.pop(request_id, None)
        if lease is None:
            return
        for page in lease.pages:
            page.users -= 1
            if page.users:
                continue
            if lease.generation == self.generation and page.valid_tokens == PAGE_SIZE and page.key[0] == "full":
                self.evictable[page.key] = None
            else:
                self.free.append(self.entries.pop(page.key).slot)

    def _acquire(self, key: tuple) -> _WirePage:
        page = self.entries.get(key)
        if page is not None:
            self.evictable.pop(key, None)
        else:
            if self.free:
                slot = self.free.pop()
            elif self.evictable:
                victim, _ = self.evictable.popitem(last=False)
                slot = self.entries.pop(victim).slot
            else:
                raise RuntimeError("MiniMax C4 window full: no unleased transfer slots")
            self.entries[key] = page = _WirePage(key, slot)
        page.users += 1
        return page

    def _extend(self, request_id, scheduled_end, plan):
        lease = self.live[request_id]
        hashes = getattr(lease.request, "block_hashes", None) or ()
        start = lease.staged_tokens
        end = min(scheduled_end, lease.request.num_prompt_tokens)
        if end < start or end > len(lease.blocks) * PAGE_SIZE:
            raise RuntimeError(f"Invalid MiniMax staged endpoint {start} -> {end}/{len(lease.blocks)}")
        for index in range(start // PAGE_SIZE, cdiv(end, PAGE_SIZE)):
            source = lease.blocks[index]
            valid = min(PAGE_SIZE, end - index * PAGE_SIZE)
            if index == len(lease.pages):
                # Both the content hash and the physical block must match after pool restores.
                if index < len(hashes):
                    key = ("full", lease.generation, source, hashes[index])
                else:
                    key = ("private", request_id, index, source)
                lease.pages.append(self._acquire(key))
            page = lease.pages[index]
            if valid > page.valid_tokens:
                plan.append((source, page.slot, page.valid_tokens, valid))
                lease.copied += valid - page.valid_tokens
                page.valid_tokens = valid
        lease.staged_tokens = end

    def plan(self, output):
        """Return (source block, wire slot, first row, exclusive end) for each missing range."""
        computed = {}
        for row in output.scheduled_new_reqs:
            if row.req_id in self.live:
                self.live[row.req_id].blocks = list(row.block_ids[0])
                computed[row.req_id] = row.num_computed_tokens
        cached = output.scheduled_cached_reqs
        for request_id, blocks, count in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens):
            if request_id not in self.live:
                continue
            if blocks:
                self.live[request_id].blocks.extend(blocks[0])
            computed[request_id] = count
        plan: list[tuple[int, int, int, int]] = []
        for request_id, count in computed.items():
            self._extend(request_id, count + output.num_scheduled_tokens[request_id], plan)
        return plan

    def export(self, request_id, blocks, length):
        lease = self.live[request_id]
        if lease.staged_tokens != length or len(blocks) != 1 or list(blocks[0]) != lease.blocks[: len(lease.pages)]:
            raise RuntimeError("Refusing to publish incomplete or mismatched MiniMax transfer pages")
        self.completed += 1
        logger.info(
            "C4_STAGE_DONE seq=%d tokens=%d packed=%d reused=%d occupied=%d",
            self.completed,
            length,
            lease.copied,
            lease.reused,
            len(self.entries) - len(self.evictable),
        )
        # Group 0 stays native for the outer layers and indexer. Group 1 contains compact slots.
        return (*blocks, [page.slot for page in lease.pages])


def create_cache(scheduler) -> WireCache:
    capacity = wire_capacity(scheduler.kv_transfer_config)
    max_tokens = scheduler.vllm_config.model_config.max_model_len
    if scheduler.group_block_size != [PAGE_SIZE] or capacity <= cdiv(max_tokens, PAGE_SIZE):
        raise ValueError("MiniMax FP8 wire needs one 128-token group and space for a full request")
    logger.info("MiniMax FP8 producer, %d bounded C4 transfer pages per layer", capacity)
    return WireCache(capacity)
