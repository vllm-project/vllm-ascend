# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Allocation and Pull lifetimes for native QSA with a Host-backed history interval."""

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager, MambaManager

from vllm_ascend.models.qwen4_exp.cache_config import QSA_COLD_PAGES_PER_BLOCK, qsa_cold_range, qsa_resident_packing
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, GBSA_V_SCALE_ALIGNMENT_BYTES
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING or not vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager
else:
    # TODO: Remove this import alias and the qsa_resident_max_len guard once
    # the release pin provides both the device manager and its coordinator.
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager


def _qsa_pull_prefix(manager, request, max_cache_hit_length=None):
    """Reuse only the common, immutable prefix of the transferred token groups.

    Core's divergent-state lookup chooses the first full-attention group.
    Here that is Host, whose pool can outlive both the indexer and the draft
    cache. A Pull must start at the same token in all three. GDN state and
    the raw-key ring are always supplied by P, including on repeated prompts.
    """
    miss = manager.empty_kv_cache_blocks, 0, 0, False
    params = request.kv_transfer_params
    if (
        not params
        or not params.get("do_remote_prefill")
        or request.skip_reading_external_kv
        or not manager.prefix_cache_lookup_enabled(request)
    ):
        return miss
    # P typically computes N-1. Leave at least one token to transfer so
    # that the scheduler does not ACK a full hit without refreshing state.
    remote = params.get("remote_num_prompt_tokens", request.num_prompt_tokens - 1)
    limit = min(request.get_max_cache_hit_length(max_cache_hit_length), remote - 1, request.num_prompt_tokens - 2)
    coordinator = manager.coordinator
    alignment = coordinator.scheduler_block_size
    if limit < alignment:
        return miss
    blocks, hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, limit, request.num_tokens)
    groups = manager.kv_cache_config.kv_cache_groups
    dense = [
        i
        for i, group in enumerate(groups)
        if group.prefix_cacheable and not issubclass(group.manager_cls, MambaManager)
    ]
    if not dense:
        return miss
    common = min(hits[i] for i in dense)
    common -= common % alignment
    if not common:
        return miss
    # Discard any local Mamba result. A remote terminal checkpoint can
    # resume even when D has no checkpoint at the common dense boundary.
    selected = tuple(row if i in dense else [] for i, row in enumerate(blocks))
    prefix = manager.truncate_computed_blocks(manager.create_kv_cache_blocks(selected), common)
    return prefix, common, 0, True


def bind_qsa_pull_prefix(manager, coordinator):
    # Scope the connector-specific lookup to this scheduler. The ordinary
    # reconciled lookup is still used by Core when a load is abandoned.
    coordinator.host_manager.retains_longer_hit = False
    manager.get_computed_blocks_for_connector = partial(_qsa_pull_prefix, manager)


class QSAHotManager(HiSparseHotManager):
    """Keep Core's Hot table shape. Native QSA uses its own scratch lanes."""

    @classmethod
    def max_allocated_blocks_per_request(cls, config, block_size, dcp_sharded, vllm_config):
        return 0

    def get_num_required_blocks(self, request_id):
        return 0

    def request_hot_buffer(self, request_id):
        return


@dataclass
class _Pull:
    num_tokens: int
    ready: bool = False


class QSADeviceManager(HiSparseDeviceManager):
    """Keep the logical table width but append only distinct physical blocks.

    The Host group still holds one page per 128 tokens. Inside the cold
    interval the attention layers reuse the same six temporary subpages in
    each block, so the physical table remains append-only across chunks.
    """

    @dataclass(frozen=True, slots=True)
    class Params(HiSparseDeviceManager.Params):
        cold_start: int
        cold_end: int
        resident_packing: int = 1
        allow_import: bool = False

        def physical_pages(self, num_tokens: int) -> int:
            pages = cdiv(num_tokens, GBSA_PAGE_SIZE)
            cold = max(0, min(pages, self.cold_end) - self.cold_start)
            return cdiv(pages - cold, self.resident_packing) + cdiv(cold, QSA_COLD_PAGES_PER_BLOCK)

    def __init__(self, kv_cache_group, **kwargs):
        super().__init__(kv_cache_group, **kwargs)
        self.pulls: dict[str, _Pull] = {}

    @classmethod
    def max_admission_blocks(cls, config, block_size, max_in_flight_tokens, max_model_len):
        if block_size != GBSA_PAGE_SIZE:
            raise ValueError("Host-backed QSA requires 128-token device pages")
        return config.params.physical_pages(max_model_len)

    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        policy = self.manager_config.params
        if new_computed_blocks:
            raise ValueError("Native QSA device pages cannot be shared between requests")
        if num_local_computed_tokens and request_id not in self.req_to_blocks and not policy.allow_import:
            raise ValueError("Native QSA prefix caching requires Decode-side MemFabric Pull")
        if total_computed_tokens > num_local_computed_tokens and not policy.allow_import:
            raise ValueError("Native QSA imports require Mooncake MemFabric Pull")
        required = policy.physical_pages(num_tokens)
        return max(0, required - len(self.req_to_blocks.get(request_id, ())))

    def add_local_computed_blocks(
        self, request_id, new_computed_blocks, num_local_computed_tokens, num_external_computed_tokens
    ):
        # A Host hit never owns a device row. Core normally inserts one
        # null per logical page here. That would shift the compact row.
        # Wait until all groups have touched their hits before allocating.
        assert not new_computed_blocks and not self.req_to_blocks[request_id]
        self.num_cached_block[request_id] = 0
        if num_local_computed_tokens and self is self.coordinator.device_managers[0]:
            self.coordinator.record_host_prefix_hit(request_id, num_local_computed_tokens // self.block_size)
            if not num_external_computed_tokens:
                self.pulls[request_id] = _Pull(num_local_computed_tokens, ready=True)

    def allocate_external_computed_blocks(
        self,
        request_id,
        num_local_computed_tokens,
        num_external_computed_tokens,
        record_for_zeroing=True,
        num_tokens_main_model=0,
    ):
        if not self.manager_config.params.allow_import:
            raise ValueError("Native QSA imports require Mooncake MemFabric Pull")
        # Only the suffix crosses the wire. The first forward restores the
        # complete logical context into a fresh compact row in each group.
        total = num_local_computed_tokens + num_external_computed_tokens
        self.allocate_new_blocks(request_id, total, num_tokens_main_model)
        if self is self.coordinator.device_managers[0]:
            self.pulls[request_id] = _Pull(total)

    def pop_blocks_for_free(self, request_id):
        self.pulls.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        pages = self.manager_config.params.physical_pages(num_tokens)
        return super().allocate_new_blocks(request_id, pages * self.block_size, num_tokens_main_model)


def _native_block_stride(groups, packing: int, *, cold: bool) -> int:
    """Size one shared device block before Core budgets and places its tensors."""
    lanes = QSA_COLD_PAGES_PER_BLOCK if cold else packing
    lanes_per_bank = lanes // packing
    alignment = lanes * GBSA_V_SCALE_ALIGNMENT_BYTES
    size = 0
    for group in groups:
        if group.host_resident:
            continue
        specs = group.kv_cache_specs.values()
        alignment = math.lcm(alignment, *(spec.get_block_stride_alignment() for spec in specs))
        size = max(size, group.page_size_bytes)
        if group.manager_cls is HiSparseDeviceManager:
            # Core groups equal-sized layer pages. Each bank must fit every
            # layer, and a layer page cannot straddle two scratch lanes.
            page_bytes = next(iter(specs)).page_size_bytes
            regions_per_lane = cdiv(len(specs), lanes_per_bank)
            size = max(size, lanes * regions_per_lane * page_bytes)
    return round_up(size, alignment)


def configure_qsa_managers(vllm_config, hisparse_groups):
    """Keep Core's Host and indexer groups, replacing only native device and hot allocation."""
    start, end = qsa_cold_range(vllm_config)
    packing = qsa_resident_packing(vllm_config)
    stride = _native_block_stride(hisparse_groups, packing, cold=end > start)
    policy = QSADeviceManager.config(
        cold_start=start,
        cold_end=end,
        resident_packing=packing,
        allow_import=vllm_config.kv_transfer_config.kv_connector == "MultiConnector",
    )
    for index, group in enumerate(hisparse_groups):
        if group.manager_cls is HiSparseDeviceManager:
            # Constrain the shared stride, preserving the offsets shared by
            # Device and Hot and the single-page layout on Host.
            specs = {name: replace(spec, block_stride_alignment=stride) for name, spec in group.kv_cache_specs.items()}
            hisparse_groups[index] = replace(group, manager_config=policy, kv_cache_specs=specs)
        elif group.manager_cls is HiSparseHotManager:
            hot = QSAHotManager.config(blocks_per_request=group.manager_config.params.blocks_per_request)
            hisparse_groups[index] = replace(group, manager_config=hot)
    return hisparse_groups
