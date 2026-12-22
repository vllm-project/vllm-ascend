# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NATIVE_MTP_PREFIX, NativeMTP
from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import DMTPSpeculator
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


class AscendNativeMTP(NativeMTP):
    @classmethod
    def build_qwen4_mtp(cls, vllm_config: VllmConfig) -> nn.Module:
        return AscendQwen4ExpMTP(vllm_config=vllm_config, prefix=NATIVE_MTP_PREFIX)


class AscendDMTPSpeculator(DMTPSpeculator, AscendDFlashSpeculator):
    """Use the target's QSA metadata for native T1 and Ascend DFlash graphs for T2–T7."""

    native_mtp_cls = AscendNativeMTP
    _lmhead_tp_sample_draft_supported = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        spec = vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        if "DFlash2Qwen4DMTPDraftModel" not in spec.draft_model_config.architectures:
            raise ValueError("Ascend DMTP requires a Qwen4 DMTP draft checkpoint.")
        if vllm_config.quant_config is not None:
            raise ValueError("Ascend Qwen4 DMTP requires unquantized BF16 weights.")
        if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16") or spec.kv_cache_dtype not in (
            "auto",
            "bfloat16",
            None,
        ):
            raise ValueError("Ascend Qwen4 DMTP requires BF16 KV cache.")
        if vllm_config.model_config.use_fp64_gumbel:
            raise ValueError("Ascend Qwen4 DMTP does not support FP64 Gumbel sampling.")
        super().__init__(vllm_config, device)

    def _init_native_attn_groups(
        self,
        kv_cache_config: KVCacheConfig,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        # These groups already own the native QSA layers and their persistent
        # metadata buffers. The native forward consumes the target metadata.
        assert self.native_mtp is not None
        layer_names = {name for groups in target_attn_groups for group in groups for name in group.layer_names}
        if missing := self.native_mtp.attn_layer_names - layer_names:
            raise RuntimeError(f"Native MTP attention layers are not in the target groups: {sorted(missing)}")

    def _forward_native(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        native = self.native_mtp
        assert native is not None
        # Native QSA owns target-aligned KV groups. Reuse their schedules and
        # compact indexer tables from target execution.
        if missing := native.attn_layer_names - attn_metadata.keys():
            raise RuntimeError(f"Missing native MTP attention metadata: {sorted(missing)}")
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        padded_tokens = input_batch.num_tokens_after_padding
        if padded_tokens > num_tokens:
            native.input_ids[num_tokens:padded_tokens].zero_()
            native.positions[num_tokens:padded_tokens].copy_(input_batch.positions[num_tokens:padded_tokens])
            native.hidden[num_tokens:padded_tokens].zero_()
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=padded_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=padded_tokens),
            is_padding=input_batch.is_padding[:padded_tokens],
        ):
            return native.forward(num_reqs, padded_tokens)
