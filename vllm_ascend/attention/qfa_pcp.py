# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, single-host PCP2 writer for the INT8 QFA attention backend."""

from dataclasses import replace

import torch
import torch.distributed as dist
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.logger import logger
from vllm.v1.attention.ops.pcp import _gather_prefill_cache_inputs  # type: ignore[import-not-found]

from vllm_ascend.attention.attention_int8_gqa import AscendQFA3Int8Impl
from vllm_ascend.attention.context_parallel.common_cp import get_pcp_num_replicated_tokens
from vllm_ascend.attention.qfa_pcp_ipc import PCP2Cache
from vllm_ascend.attention.utils import notify_kv_cache_written
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


class PCP2QFAInt8Impl(AscendQFA3Int8Impl):
    """Use one persistent IPC mapping per layer and one slot exchange per step."""

    def _validate_supported_config(self) -> None:
        # The local-only parent writer rejects PCP. Keep the packet requirements
        # and restrict the new writer to its supported layout and execution mode.
        config = self.vllm_config
        parallel = config.parallel_config
        if (
            parallel.prefill_context_parallel_size != 2
            or parallel.tensor_parallel_size != 1
            or (self.num_heads, self.num_kv_heads, self.head_size) != (32, 2, 256)
            or config.model_config.dtype != torch.bfloat16
            or config.cache_config.kv_cache_dtype_skip_layers
            or not get_current_hardware_profile().supports(HardwareCapability.QFA_INT8_PCP2_IPC)
        ):
            raise NotImplementedError(
                "enable_qfa_pcp2_fusion requires A3, PCP2, TP1, BF16, 32/2 heads of size 256 and no KV skip layers"
            )
        if config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE or config.model_config.enable_sleep_mode:
            raise NotImplementedError("QFA PCP2 IPC requires cudagraph_mode NONE and sleep mode disabled")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._group = get_pcp_group()
        self._cache = PCP2Cache(self._group)
        self._published = torch.zeros(1, dtype=torch.int32, device="npu")
        self._kv_programs = torch.npu.get_device_properties(self._published.device).vector_core_num

    def _receiver_slots(self, metadata, rows):
        # The first device collective also orders reuse of cache pages after the
        # preceding step. HCCL is scoped to this PP stage, never the world group.
        step = self._step_cache(metadata)
        if "pcp_receiver_slots" not in step:
            local = metadata.slot_mapping.reshape(-1).to(torch.int32).contiguous()
            gathered = self._group.all_gather(local, dim=0)
            # [receiver, sender, row]. Each rank can use different physical page IDs.
            step["pcp_receiver_slots"] = gathered.view(2, 2, rows)[:, self._group.rank_in_group, :]
        return step["pcp_receiver_slots"]

    def _collective_prepare(self, query, key, value, kv_cache, metadata, v_scale):
        """Use the regular PCP gather and the existing packet writer on non-fused steps."""
        # TODO: Once the parent supports PCP on all supported branches (#28630),
        # remove the unquantized compatibility gather and always defer to the parent.
        if hasattr(super(), "_gather_pcp_int8_kv"):
            return None
        prefix = get_pcp_num_replicated_tokens(metadata.num_decode_tokens, self.is_pcp_decode_sharded)
        (key, value), slots = _gather_prefill_cache_inputs((key, value), metadata.slot_mapping, prefix)
        # These rows have already been gathered. Keep the read side's local
        # lengths and the caller's shared metadata unchanged.
        write = replace(metadata, num_actual_tokens=slots.numel(), slot_mapping=slots, pcp_partitioned=False)
        self.reshape_and_cache(query, key, value, kv_cache, write, v_scale=v_scale)
        return self._quantize_query(query, metadata.num_actual_tokens)

    @staticmethod
    def _quantize_query(query, actual):
        if actual == 0:
            return None, None
        q8, scale = torch_npu.npu_dynamic_quant(query[:actual], dst_type=torch.int8)
        return q8, scale.t().contiguous()

    def _prepare_pcp(self, layer, query, key, value, kv_cache, attn_metadata):
        rows = attn_metadata.pcp_local_num_input_tokens
        if (
            rows is None
            or key.shape[0] < rows
            or value.shape[0] < rows
            or attn_metadata.slot_mapping.numel() != 2 * rows
        ):
            raise ValueError("PCP2 QFA requires padded KV rows and a rank-major expanded slot mapping")
        if rows == 0:
            return None, None
        key, value = key[:rows], value[:rows]
        v_scale = self._layer_v_scale(layer)
        # The decision is based on global metadata. Even an empty-query rank
        # contributes KV, participates in the fence and enters the transfer window.
        addresses = None
        if attn_metadata.pcp_prefill_only and not torch.npu.is_current_stream_capturing():
            addresses = self._cache.bind(*kv_cache)
        if addresses is None:
            return self._collective_prepare(query, key, value, kv_cache, attn_metadata, v_scale)

        from vllm_ascend.ops.triton.qfa_pcp_prepare import prepare_qfa_pcp

        slots = self._receiver_slots(attn_metadata, rows)
        k_nz = kv_cache[0]
        # Reserve the whole vector grid for KV. Native Q runs after cache publication.
        prepare_qfa_pcp(
            query[: attn_metadata.num_actual_tokens],
            key,
            value,
            v_scale,
            addresses,
            slots,
            self._group.rank_in_group,
            k_nz.size(0),
            k_nz.size(3),
            k_nz.stride(0),
            programs=(0, self._kv_programs),
        )
        # A local stream event alone does not order peer writes. The process
        # group waits for this stream and makes subsequent work wait for both
        # writers. A failure after publication starts must never retry a write.
        dist.all_reduce(self._published, group=self._group.device_group)
        notify_kv_cache_written()
        logger.info_once("QFA PCP2 fused prefill dispatched with %d KV programs and native Q", self._kv_programs)
        return self._quantize_query(query, attn_metadata.num_actual_tokens)
