# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Allocation policy for local QSA with a Host-backed history interval."""

from dataclasses import dataclass

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

from vllm_ascend.models.qwen4_exp.cache_config import QSA_COLD_PAGES_PER_BLOCK
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE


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

        def physical_pages(self, num_tokens: int) -> int:
            pages = cdiv(num_tokens, GBSA_PAGE_SIZE)
            cold = max(0, min(pages, self.cold_end) - self.cold_start)
            return cdiv(pages - cold, self.resident_packing) + cdiv(cold, QSA_COLD_PAGES_PER_BLOCK)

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
        if new_computed_blocks or total_computed_tokens > num_local_computed_tokens:
            raise ValueError("Host-backed QSA requires local prefill without imported KV")
        required = self.manager_config.params.physical_pages(num_tokens)
        return max(0, required - len(self.req_to_blocks.get(request_id, ())))

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        pages = self.manager_config.params.physical_pages(num_tokens)
        return super().allocate_new_blocks(request_id, pages * self.block_size, num_tokens_main_model)
