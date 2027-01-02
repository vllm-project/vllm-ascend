from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.request import Request

from vllm_ascend.utils import vllm_version_is

# This is Ascend's local policy payload; inheriting object does not add
# native MRv2 transport.
_ScoreMetadataBase = object

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass
class CacheEntry:
    mm_hash: str  # Unique identifier of the multimodal input
    freq: int  # Access frequency
    clock: int  # Clock value used for aging
    num_embeds: int  # Number of slots occupied by this embedding
    # Theoretical recomputation cost per storage slot (used for score calculation)
    cal_cost: float


@dataclass
class ScoreEncoderCacheManagerMetadata(_ScoreMetadataBase):
    promoting_mm_hashes: list[str]
    cpu_get_encoder_mm_hashes: list[str]
    npu_freed: list[str]
    cpu_freed: list[str]


@dataclass
class ScoreEncoderCacheConfig:
    """Configuration for the score-based encoder cache policy."""

    cpu_cache_slots: int = 100000
    max_clock: int = 15
    clock_decay_every: int = 64
    watermark: float = 0.2
    promote_percentile: float = 0.2

    @classmethod
    def from_dict(cls, manager_config: Any) -> "ScoreEncoderCacheConfig":
        if not isinstance(manager_config, dict):
            raise ValueError(f"manager_config must be a dict, got {type(manager_config).__name__}")
        try:
            return cls(**manager_config)
        except TypeError as error:
            raise ValueError(f"Invalid Score manager_config: {error}") from error

    def __post_init__(self) -> None:
        if (
            isinstance(self.cpu_cache_slots, bool)
            or not isinstance(self.cpu_cache_slots, int)
            or self.cpu_cache_slots <= 0
        ):
            raise ValueError(f"manager_config.cpu_cache_slots must be a positive integer, got {self.cpu_cache_slots}")
        if isinstance(self.max_clock, bool) or not isinstance(self.max_clock, int) or self.max_clock < 0:
            raise ValueError(f"manager_config.max_clock must be a non-negative integer, got {self.max_clock}")
        if (
            isinstance(self.clock_decay_every, bool)
            or not isinstance(self.clock_decay_every, int)
            or self.clock_decay_every <= 0
        ):
            raise ValueError(
                f"manager_config.clock_decay_every must be a positive integer, got {self.clock_decay_every}"
            )
        if (
            isinstance(self.watermark, bool)
            or not isinstance(self.watermark, (int, float))
            or not 0 <= self.watermark <= 1
        ):
            raise ValueError(f"manager_config.watermark must be a number in [0, 1], got {self.watermark}")
        if (
            isinstance(self.promote_percentile, bool)
            or not isinstance(self.promote_percentile, (int, float))
            or not 0 <= self.promote_percentile <= 1
        ):
            raise ValueError(
                f"manager_config.promote_percentile must be a number in [0, 1], got {self.promote_percentile}"
            )


# Hardware throughput (FLOPs) assumed by the recomputation cost model.
# TODO: read the actual value from the current hardware profile
# (vllm_ascend/device/hardware_profile.py) once per-generation
# throughput values are available.
DEFAULT_HARDWARE_FLOPS = 4 * 1e14


class VisionEncoderCostEstimator:
    """Estimate the theoretical recomputation cost of a cached encoder output.

    Used by the score-based encoder cache to weigh recomputation cost against
    storage cost (see ScoreEncoderCacheManager.score). The estimate follows:

        recomputation_cost = num_vision_layers * s * (alpha * s + beta)

    where ``s`` is the number of embedding slots of the encoder output.
    Storage cost is proportional to ``s``, so the per-slot ratio is
    ``num_vision_layers * (alpha * s + beta)``, normalized by the hardware
    throughput.

    Coefficients are derived from the vision encoder config; the model-type
    branch below carries the per-model layer count and feedforward
    assumptions. Add a branch here when a new vision encoder needs
    different coefficients.
    """

    def __init__(self, hf_config: Any, hardware_flops: float = DEFAULT_HARDWARE_FLOPS):
        vision_config = hf_config.vision_config
        attn_heads = getattr(vision_config, "num_attention_heads", None)
        if attn_heads is None:
            attn_heads = vision_config.num_heads
        hidden_size = vision_config.hidden_size
        feedforward = vision_config.intermediate_size

        self.hardware_flops = hardware_flops
        self.attn_heads = attn_heads
        self.hidden_size = hidden_size
        self.feedforward = feedforward
        self.alpha = 4 * hidden_size + 5 * attn_heads
        # TODO: there may be more kinds of compute ways
        model_type = getattr(hf_config, "model_type", None)
        if model_type == "qwen3_5":
            self.beta = hidden_size * (8 * hidden_size + 4 * feedforward + 10)
            self.num_vision_layers = 27
        else:
            self.beta = hidden_size * (8 * hidden_size + 6 * feedforward + 14)
            self.num_vision_layers = 32

    def cost_per_slot(self, seq_len: int) -> float:
        """Compute the theoretical recomputation cost per storage slot."""
        recomputation_cost_per_storage_slot = self.num_vision_layers * (self.alpha * seq_len + self.beta)
        return recomputation_cost_per_storage_slot / self.hardware_flops


class ScoreEncoderCacheManager(EncoderCacheManager):
    """
    Score-based encoder cache manager.

    The overall structure is a two-level cache:
        NPU cache (fast / small capacity)
        CPU cache (slower / large capacity)

    Core strategy:
    1. Newly generated encoder embeddings are first placed into the CPU cache
    2. If an entry is accessed frequently enough and has a sufficiently high score,
       it can be promoted to the NPU cache
    3. When the NPU cache runs out of space, entries with the lowest scores are evicted
    4. A clock-based aging mechanism is used to prevent stale hot entries
       from occupying the cache for too long
    """

    @classmethod
    def create_manager(
        cls,
        *,
        cache_size: int,
        vllm_config: "VllmConfig",
    ) -> "ScoreEncoderCacheManager":
        return cls(cache_size=cache_size, vllm_config=vllm_config)

    def __init__(self, cache_size: int, vllm_config: "VllmConfig"):
        super().__init__(cache_size)
        # vLLM main keeps per-mm_hash refcounts for a request's cached
        # inputs; the pinned release tree tracks only the input ids.
        self.request_hash_refs: dict[str, dict[str, int]] = {}

        config = ScoreEncoderCacheConfig.from_dict(vllm_config.ec_manager_config.manager_config)
        # ---------------- NPU cache ----------------
        self.cache_size = cache_size
        self.npu_num_free_slots = cache_size  # Empty slots
        self.npu_num_freeable_slots = cache_size  # Reclaimable capacity: reclaimable slots + empty slots

        # ---------------- CPU cache ----------------
        self.cpu_cache_size = config.cpu_cache_slots
        self.cpu_num_free_slots = self.cpu_cache_size
        self.cpu_num_freeable_slots = self.cpu_cache_size

        # mm_hash of mm_data => ids of requests that reference the mm_data
        self.cached: dict[str, set[str]] = {}

        # Actual cache contents
        self.npu_cache: dict[str, CacheEntry] = {}
        self.cpu_cache: dict[str, CacheEntry] = {}

        # mm_hash of mm_data => num_encoder_embeds of the mm_data
        # Evictable cache entries (entries not referenced by any request)
        self.npu_freeable: dict[str, CacheEntry] = {}
        self.cpu_freeable: OrderedDict[str, CacheEntry] = OrderedDict()

        # mm_hashes evicted in the previous round; after NPU eviction they may be placed into CPU,
        # and after CPU eviction they may also be recorded here

        self.req_cnt = 0

        self.watermark = config.watermark
        self.promote_percentile = config.promote_percentile
        self.max_clock = config.max_clock
        self.clock_decay_every = config.clock_decay_every

        # Actions to execute in the current round
        self.promoting: list[str] = []  # mm_hashes to be promoted from CPU -> NPU
        self.cpu_get_encoder_mm_hashes: list[str] = []  # mm_hashes whose embeddings need to be prefetched from CPU
        self.npu_freed: list[str] = []
        self.cpu_freed: list[str] = []
        self._planned_cpu_evictions: dict[str, CacheEntry] = {}
        self._committed_cpu_evictions: dict[str, CacheEntry] = {}

        # ---------------- Theoretical recomputation cost of cached encoder outputs ----------------
        self.cost_estimator = VisionEncoderCostEstimator(vllm_config.model_config.hf_config)

    def score(self, ent: CacheEntry, *, include_clock: bool = True) -> float:
        """Score an entry, including clock only for NPU residency."""
        clock = ent.clock if include_clock else 0
        return (ent.freq + clock) * ent.cal_cost

    def evict_from_npu(self, ent: CacheEntry):
        """
        Evict an entry from the NPU cache.
        """
        del self.npu_cache[ent.mm_hash]
        ent.clock = 0
        if ent.mm_hash not in self.cpu_cache:
            self.cached.pop(ent.mm_hash, None)
        self.npu_freed.append(ent.mm_hash)
        self.npu_num_free_slots += ent.num_embeds

    def should_promote(self, mm_hash: str) -> bool:
        """
        Determine whether an entry in the CPU cache should be promoted to the NPU cache.

        Logic:
        1. If the NPU has enough free space, promote directly
        2. If space is insufficient, decide based on the score percentile
        3. If needed, evict lower-score entries from the NPU cache
        """
        ent = self.cpu_cache[mm_hash]

        # No reclaimable space on the NPU, promotion is impossible
        if ent.num_embeds > self.npu_num_freeable_slots:
            return False

        if ent.num_embeds <= self.npu_num_free_slots:
            # The NPU has free space, place it directly
            return True

        # A CPU-only entry has no NPU residency freshness.
        ent_value = self.score(ent, include_clock=False)
        scored = []
        for cur_hash, cur_ent in self.npu_freeable.items():
            value = self.score(cur_ent)
            scored.append((value, cur_hash, cur_ent))

        scored.sort(key=lambda x: x[0])
        idx = max(0, min(len(scored) - 1, int(len(scored) * self.promote_percentile)))

        threshold = scored[idx][0]
        if ent_value < threshold:
            return False

        required_slots = ent.num_embeds - self.npu_num_free_slots
        # Prefer to reach the target free-slot watermark, but always release
        # enough space for the new entry. An unreachable watermark is capped
        # by the capacity of entries that are actually reclaimable.
        watermark_slots = self.cache_size * self.watermark - self.npu_num_free_slots
        max_evictable_slots = sum(cur_ent.num_embeds for _, _, cur_ent in scored)
        slots_to_evict = max(
            required_slots,
            min(watermark_slots, max_evictable_slots),
        )

        i = 0
        while slots_to_evict > 0:
            min_hash = scored[i][1]
            evict_ent = self.npu_freeable.pop(min_hash)
            self.evict_from_npu(evict_ent)
            i += 1
            slots_to_evict -= evict_ent.num_embeds

        return True

    def get_cached_num_encoder_embeds(
        self, request: Request, input_id: int, *, include_pending: bool = False
    ) -> int | None:
        """Return the stored count for a cache hit in either tier.

        CPU-only entries are also reusable, via promotion or temporary device
        copies. Read the entry itself so eviction and reset need no separate
        embedding-count bookkeeping.
        """
        mm_hash = request.mm_features[input_id].identifier
        # Main reserves async loads before a completed entry exists in either tier.
        if not vllm_version_is("0.36.0") and mm_hash in self._pending:
            return super().get_cached_num_encoder_embeds(request, input_id, include_pending=include_pending)
        entry = self.cpu_cache.get(mm_hash)
        if entry is None:
            entry = self.npu_cache.get(mm_hash)
        return entry.num_embeds if entry is not None else None

    def check_and_update_cache(self, request: Request, input_id: int) -> bool:
        """
        Check whether the multimodal embedding corresponding to the current input
        is already cached. If so, update reference tracking, access statistics,
        and hotness information.

        Returns:
            bool:
                True  indicates a cache hit and no need to recompute the encoder output
                False indicates a cache miss and the encoder must be recomputed
        """
        mm_hash = request.mm_features[input_id].identifier

        # Not cached at all
        if mm_hash not in self.cached:
            self.on_request()
            return False

        if not self.cached[mm_hash]:
            if mm_hash in self.cpu_freeable:
                ent = self.cpu_freeable.pop(mm_hash)
                self.cpu_num_freeable_slots -= ent.num_embeds
            if mm_hash in self.npu_freeable:
                ent = self.npu_freeable.pop(mm_hash)
                self.npu_num_freeable_slots -= ent.num_embeds

        if request.request_id not in self.cached[mm_hash]:
            self.cached[mm_hash].add(request.request_id)
            if mm_hash in self.npu_cache:
                ent = self.npu_cache[mm_hash]
            else:
                if self.should_promote(mm_hash):
                    # Promote
                    ent = self.cpu_cache[mm_hash]
                    self.npu_cache[mm_hash] = ent
                    self.npu_num_free_slots -= ent.num_embeds
                    self.npu_num_freeable_slots -= ent.num_embeds
                    self.promoting.append(mm_hash)

                else:
                    self.cpu_get_encoder_mm_hashes.append(mm_hash)
                    ent = self.cpu_cache[mm_hash]

            self.on_request()
            ent.freq += 1
            if mm_hash in self.npu_cache:
                ent.clock = self.max_clock

        cached_ids = self.request_cached_ids.setdefault(request.request_id, set())
        if input_id not in cached_ids:
            cached_ids.add(input_id)
            hash_refs = self.request_hash_refs.setdefault(request.request_id, {})
            hash_refs[mm_hash] = hash_refs.get(mm_hash, 0) + 1
        return True

    def on_request(self):
        self.req_cnt += 1
        if self.req_cnt % self.clock_decay_every == 0:
            for ent in self.npu_cache.values():
                ent.clock = max(0, ent.clock - 1)

    def can_allocate(
        self,
        request: Request,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
        *,
        pending_evictions: list[tuple[str, int]] | None = None,
    ) -> bool:
        """
        Determine whether CPU cache space can be allocated for the current input.

        Conditions:
        1. The encoder compute cost of the current input must not exceed the budget of this round
        2. The CPU cache must have enough available or reclaimable space
        3. If free space is insufficient, try evicting entries from CPU freeable

        Returns:
            bool: Whether allocation can be completed
        """

        num_embeds = request.get_num_encoder_embeds(input_id)
        if num_embeds > self.cpu_cache_size:
            raise ValueError(
                f"Encoder output requires {num_embeds} cache slots, but "
                "manager_config.cpu_cache_slots is "
                f"{self.cpu_cache_size}."
            )

        # Not enough compute budget
        if num_embeds > encoder_compute_budget:
            return False

        num_embeds += num_embeds_to_schedule

        if num_embeds > self.cpu_num_freeable_slots:
            return False

        while num_embeds > self.cpu_num_free_slots:
            mm_hash = next(iter(self.cpu_freeable))
            ent = self._evict_cpu(mm_hash, report=pending_evictions is None)
            if pending_evictions is not None:
                self._planned_cpu_evictions[mm_hash] = ent
                pending_evictions.append((mm_hash, ent.num_embeds))

        return True

    def _evict_cpu(self, mm_hash: str, *, report: bool) -> CacheEntry:
        ent = self.cpu_cache[mm_hash]
        if mm_hash in self.cpu_freeable:
            del self.cpu_freeable[mm_hash]
        else:
            # A hit on the surviving NPU copy can acquire a reference while
            # the CPU copy is hidden during planning.
            assert mm_hash in self.npu_cache and self.cached[mm_hash]
            self.cpu_num_freeable_slots += ent.num_embeds
        del self.cpu_cache[mm_hash]
        if mm_hash not in self.npu_cache:
            self.cached.pop(mm_hash, None)
        self.cpu_num_free_slots += ent.num_embeds
        if report:
            self.cpu_freed.append(mm_hash)
        return ent

    def _restore_cpu_entry(self, ent: CacheEntry) -> None:
        mm_hash = ent.mm_hash
        self.cpu_cache[mm_hash] = ent
        self.cpu_num_free_slots -= ent.num_embeds
        if self.cached.setdefault(mm_hash, set()):
            self.cpu_num_freeable_slots -= ent.num_embeds
        else:
            self.cpu_freeable[mm_hash] = ent
            self.cpu_freeable.move_to_end(mm_hash, last=False)

    @contextmanager
    def plan_evictions(self) -> Iterator[list[tuple[str, int]]]:
        """Temporarily hide CPU eviction candidates while planning an input."""
        evictions: list[tuple[str, int]] = []
        try:
            yield evictions
        finally:
            for mm_hash, _ in reversed(evictions):
                self._restore_cpu_entry(self._planned_cpu_evictions.pop(mm_hash))

    def commit_evictions(self, evictions: list[tuple[str, int]]) -> None:
        for mm_hash, _ in evictions:
            self._committed_cpu_evictions[mm_hash] = self._evict_cpu(mm_hash, report=True)

    def restore_unused_evictions(self, evictions: dict[str, int]) -> None:
        restored = set()
        for mm_hash in reversed(self.cpu_freed):
            entry = self._committed_cpu_evictions.get(mm_hash)
            if (
                entry is not None
                and mm_hash not in self.cpu_cache
                and evictions.get(mm_hash) == entry.num_embeds
                and entry.num_embeds <= self.cpu_num_free_slots
            ):
                self._restore_cpu_entry(entry)
                restored.add(mm_hash)
        if restored:
            self.cpu_freed = [mm_hash for mm_hash in self.cpu_freed if mm_hash not in restored]
        self._committed_cpu_evictions.clear()

    def cal_theory_cost_storage_cost(self, seq_len: int) -> float:
        """
        Compute the theoretical recomputation cost per storage slot.

        The return value represents:
            A rough estimate of the recomputation time per cache slot
            (derived from FLOPs / hardware_flops / storage cost).

        Notes:
        - The input parameter uses seq_len as an approximation of embedding size
        - The current formula is a rough theoretical estimate based on the vision encoder
        - recomputation_cost = num_vision_layers * s * (alpha * s + beta)
        - storage_cost is proportional to s
        - Therefore, recomputation_cost / storage_cost =
          num_vision_layers * (alpha * s + beta), with s cancelled out
        """

        return self.cost_estimator.cost_per_slot(seq_len)

    def allocate(self, request: Request, input_id: int) -> None:
        """
        Allocate a CPU cache entry for the current input.

        Notes:
        - Newly computed encoder embeddings are placed into the CPU cache by default
        - This only updates the manager's metadata and does not involve actual tensor storage
        """

        mm_hash = request.mm_features[input_id].identifier
        request_id = request.request_id
        if mm_hash not in self.cached:
            self.cached[mm_hash] = set()

        num_encoder_embeds = request.get_num_encoder_embeds(input_id)
        cache_entry = CacheEntry(
            mm_hash=mm_hash,
            freq=1,
            clock=0,
            num_embeds=num_encoder_embeds,
            cal_cost=self.cal_theory_cost_storage_cost(num_encoder_embeds),
        )

        assert self.cpu_num_free_slots >= num_encoder_embeds
        assert self.cpu_num_freeable_slots >= num_encoder_embeds

        self.cpu_num_free_slots -= num_encoder_embeds
        self.cpu_num_freeable_slots -= num_encoder_embeds

        assert mm_hash not in self.cpu_cache, f"mm_hash={mm_hash}"
        self.cpu_cache[mm_hash] = cache_entry

        self.cached[mm_hash].add(request_id)
        cached_ids = self.request_cached_ids.setdefault(request_id, set())
        if input_id not in cached_ids:
            cached_ids.add(input_id)
            hash_refs = self.request_hash_refs.setdefault(request_id, {})
            hash_refs[mm_hash] = hash_refs.get(mm_hash, 0) + 1

    def free_encoder_input(self, request: Request, input_id: int) -> None:
        req_id = request.request_id
        mm_hash = request.mm_features[input_id].identifier
        cached_ids = self.request_cached_ids.get(req_id)
        if cached_ids is not None and input_id in cached_ids:
            cached_ids.remove(input_id)
            hash_refs = self.request_hash_refs.setdefault(req_id, {})
            refs = hash_refs.get(mm_hash, 0)
            if refs <= 1:
                hash_refs.pop(mm_hash, None)
            else:
                hash_refs[mm_hash] = refs - 1
            if not cached_ids:
                del self.request_cached_ids[req_id]
            if not hash_refs:
                self.request_hash_refs.pop(req_id, None)

        # The mm_hash not in cache or the req_id set is empty
        if not self.cached.get(mm_hash, None):
            return
        # A request that still holds another input with the same mm_hash
        # keeps the entry alive (vLLM main's refcounted release fix).
        if mm_hash in self.request_hash_refs.get(req_id, ()):
            return
        self.cached[mm_hash].discard(req_id)
        if self.cached[mm_hash]:
            return
        if mm_hash in self.cpu_cache and mm_hash not in self.cpu_freeable:
            self.cpu_freeable[mm_hash] = self.cpu_cache[mm_hash]
            self.cpu_num_freeable_slots += self.cpu_cache[mm_hash].num_embeds
        if mm_hash in self.npu_cache and mm_hash not in self.npu_freeable:
            self.npu_freeable[mm_hash] = self.npu_cache[mm_hash]
            self.npu_num_freeable_slots += self.npu_cache[mm_hash].num_embeds

    def try_rollback_allocations(self, request: Request, input_ids: list[int], *, invalidate: bool = True) -> bool:
        """Release unexecuted CPU allocations when no other request needs them."""
        cancelled = dict.fromkeys(request.mm_features[i].identifier for i in input_ids)
        if any(len(self.cached[mm_hash]) > 1 for mm_hash in cancelled):
            return False

        for input_id in list(self.get_cached_input_ids(request)):
            if request.mm_features[input_id].identifier in cancelled:
                self.free_encoder_input(request, input_id)
        for mm_hash in cancelled:
            # New score-cache allocations live on the CPU. Once their last
            # reference is released, the slots are already counted as freeable.
            self.cpu_num_free_slots += self.cpu_freeable.pop(mm_hash).num_embeds
            del self.cpu_cache[mm_hash]
            del self.cached[mm_hash]
            if invalidate and mm_hash not in self.cpu_freed:
                self.cpu_freed.append(mm_hash)
        return True

    def get_manager_metadata(self) -> "ScoreEncoderCacheManagerMetadata":
        promoting = self.promoting
        self.promoting = []
        cpu_get_encoder_mm_hashes = self.cpu_get_encoder_mm_hashes
        self.cpu_get_encoder_mm_hashes = []
        npu_freed = self.npu_freed
        self.npu_freed = []
        cpu_freed = self.cpu_freed
        self.cpu_freed = []
        return ScoreEncoderCacheManagerMetadata(
            promoting_mm_hashes=promoting,
            cpu_get_encoder_mm_hashes=cpu_get_encoder_mm_hashes,
            npu_freed=npu_freed,
            cpu_freed=cpu_freed,
        )

    def get_freed_mm_hashes(self) -> list[str]:
        """Report evictions through layer-specific manager metadata."""
        return []

    def _check_invariant(self):
        """
        Validate internal state in unit tests and debugging.

        This scans all cache entries and must not run on the scheduling hot path.

        Main checks:
        1. Occupied cache slots + free slots = total capacity
        2. Free slots + slots occupied by freeable entries = freeable_slots
        3. Entries in freeable must not be referenced by any request
        """

        # ---------- CPU ----------
        cpu_sum = sum(ent.num_embeds for ent in self.cpu_cache.values())
        assert cpu_sum + self.cpu_num_free_slots == self.cpu_cache_size, (
            f"cpu_sum + cpu_num_free_slots != cpu_cache_size, "
            f"cpu_sum={cpu_sum}, "
            f"cpu_num_free_slots={self.cpu_num_free_slots}, "
            f"cpu_cache_size={self.cpu_cache_size}"
        )

        cpu_freeable_sum = sum(ent.num_embeds for ent in self.cpu_freeable.values())
        assert self.cpu_num_freeable_slots == self.cpu_num_free_slots + cpu_freeable_sum, (
            f"CPU invariant broken: "
            f"freeable={self.cpu_num_freeable_slots}, "
            f"free={self.cpu_num_free_slots}, "
            f"freeable_sum={cpu_freeable_sum}"
        )

        for mm_hash in self.cpu_freeable:
            assert not self.cached.get(mm_hash), (
                f"CPU freeable entry {mm_hash} still referenced: {self.cached.get(mm_hash)}"
            )

        # ---------- NPU ----------
        npu_sum = sum(ent.num_embeds for ent in self.npu_cache.values())
        assert npu_sum + self.npu_num_free_slots == self.cache_size, (
            f"npu_sum + npu_num_free_slots != cache_size, "
            f"npu_sum={npu_sum}, "
            f"npu_num_free_slots={self.npu_num_free_slots}, "
            f"cache_size={self.cache_size}"
        )
        npu_freeable_sum = sum(ent.num_embeds for ent in self.npu_freeable.values())
        assert self.npu_num_freeable_slots == self.npu_num_free_slots + npu_freeable_sum, (
            f"NPU invariant broken: "
            f"freeable={self.npu_num_freeable_slots}, "
            f"free={self.npu_num_free_slots}, "
            f"freeable_sum={npu_freeable_sum}"
        )

        for mm_hash in self.npu_freeable:
            assert not self.cached.get(mm_hash), (
                f"NPU freeable entry {mm_hash} still referenced: {self.cached.get(mm_hash)}"
            )

    def reset(self) -> None:
        """Reset the encoder cache to its initial state.

        This clears all cached encoder outputs and resets capacity tracking.
        Called when model weights are updated to invalidate stale embeddings.
        """
        self.cached.clear()
        self.request_cached_ids.clear()
        self.request_hash_refs.clear()
        self.freeable.clear()
        self.promoting.clear()
        self.cpu_get_encoder_mm_hashes.clear()
        self.npu_freed.clear()
        self.cpu_freed.clear()
        self._planned_cpu_evictions.clear()
        self._committed_cpu_evictions.clear()

        self.npu_num_free_slots = self.cache_size
        self.npu_num_freeable_slots = self.cache_size

        self.cpu_num_free_slots = self.cpu_cache_size
        self.cpu_num_freeable_slots = self.cpu_cache_size

        self.npu_cache.clear()
        self.cpu_cache.clear()

        self.cpu_freeable.clear()
        self.npu_freeable.clear()

        self.req_cnt = 0
