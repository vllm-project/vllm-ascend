# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional quantized lightning indexer dispatch for GLM PCP prefill."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadata


@cache
def _load_glm_prefill_qli() -> Callable | None:
    try:
        from flashinfer import quant_lightning_indexer
        from flashinfer.runtime import current_hardware
        from flashinfer.runtime.runner import selected_runner

        kernel_id = f"ascendc/attention/quant_lightning_indexer/native/{current_hardware().soc_model}"
        selected_runner(kernel_id, prepare=True)
        return partial(quant_lightning_indexer, kernel_id=kernel_id)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError, KeyError) as exc:
        logger.info_once("FlashInfer GLM QLI unavailable, using torch_npu: %s", exc)
        return None


@dataclass(frozen=True)
class QuantLightningIndexerPrefill:
    """Select the native operator or the Arch22 adapter before launch."""

    native: Callable
    prefill: Callable

    @classmethod
    def for_layer(cls, layer: AscendSFAIndexerBackend, model_type: str) -> QuantLightningIndexerPrefill | None:
        if (
            model_type != "glm_moe_dsa"
            or layer._parallel_config.decode_context_parallel_size != 1
            or not layer.enable_sparse_li_c8
            or layer.c8_k_cache_dtype != torch.int8
            or (layer.n_head, layer.head_dim, layer.topk_tokens) != (32, 128, 2048)
            or get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD
        ):
            return None

        prefill = _load_glm_prefill_qli()
        if prefill is None:
            return None
        return cls(DeviceOperator.indexer_select_post_process, prefill)

    def select(self, metadata: AscendSFAIndexerMetadata, key: torch.Tensor, scale: torch.Tensor) -> Callable:
        if (
            not metadata.pcp_partitioned
            or metadata.num_decode_tokens
            or metadata.query_start_loc is None
            or torch.npu.is_current_stream_capturing()
        ):
            return self.native

        # Arch22 allows padding between pages, but not within a page.
        if (
            key.shape[1:] != (128, 1, 128)
            or key.stride()[1:] != (128, 128, 1)
            or key.stride(0) < 128 * 128
            or key.stride(0) % 32
            or scale.shape != (key.shape[0], 128, 1, 1)
            or scale.stride(1) != 1
            or scale.stride(3) != 1
            or scale.stride(0) < 128
            or scale.stride(0) % 16
        ):
            return self.native

        return self._run_prefill

    def _run_prefill(
        self,
        query: torch.Tensor,
        query_scale: torch.Tensor,
        query_shape: tuple[int, ...],
        weights: torch.Tensor,
        kv_cache: tuple,
        key_slot: int,
        scale_slot: int,
        metadata: AscendSFAIndexerMetadata,
        _query_ends: torch.Tensor,
        key_lengths: torch.Tensor,
        _c8: bool,
        _c4: bool,
        _use_torch_npu: bool,
        *,
        topk: int,
    ) -> torch.Tensor:
        """Adapt the native indexer call to FlashInfer's cumulative query offsets."""
        offsets = metadata.query_start_loc
        if offsets is None:
            raise ValueError("FlashInfer QLI requires cumulative query offsets.")
        indices, _ = self.prefill(
            query.contiguous().view(query_shape),
            kv_cache[key_slot],
            weights.to(torch.float16).contiguous(),
            query_scale.contiguous().view(query_shape[:-1]),
            kv_cache[scale_slot].squeeze(2),
            offsets.contiguous(),
            key_lengths.contiguous(),
            metadata.block_table.contiguous(),
            topk=topk,
            mask_mode=3,
        )
        return indices
