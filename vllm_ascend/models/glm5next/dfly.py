# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.models.glm5next.common.dfly import (
    Glm5NextDFlyAttentiveCorrection,
    Glm5NextDFlyForCausalLM,
    Glm5NextDFlyHiddenCorrection,
    Glm5NextDFlyModel,
)
from vllm.models.glm5next.common.dfly_speculator import (
    Glm5NextDFlySpeculator,
    Glm5NextDFlyTargetReuse,
)
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, set_ascend_forward_context
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.models.glm5next.attention import Glm5NextMLAAttention
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.utils import communicator_switch


class AscendDFlyCorrectionMLA(AscendMLAAttention):
    """A read-only SFA layer for attentive correction over target KV."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            **kwargs,
            skip_topk=True,
            q_b_proj=None,
            o_proj=None,
            use_mla_rope=False,
            layer_name=kwargs["prefix"],
        )
        self.model_version = "glm5_next"
        self.indexes_kv_by_block_stride = True

    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        self.impl.process_weights_after_loading(self.act_dtype if act_dtype is None else act_dtype)


class AscendDFlyAttentiveCorrection(Glm5NextDFlyAttentiveCorrection):
    mla_attention_cls = AscendDFlyCorrectionMLA

    def _attend_context(self, q: torch.Tensor) -> torch.Tensor:
        attn = self.mla_attn
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return q.new_zeros((q.shape[0], self.num_local_heads * self.v_head_dim))

        metadata = metadata[attn.layer_name]
        impl = attn.impl
        w_uk_t, _ = self._w_uk_t_and_w_uv()
        q_latent = torch.bmm(q.transpose(0, 1), w_uk_t).transpose(0, 1)
        latent = impl._execute_sparse_flash_attention_process(
            q_latent,
            q_latent[..., :0],
            attn.kv_cache,
            impl._get_indexcache_topk_indices(q.shape[0]),
            metadata,
            metadata.cum_query_lens,
            metadata.seq_lens,
        )
        return impl._v_up_proj(latent)


class AscendDFlyHiddenCorrection(Glm5NextDFlyHiddenCorrection):
    attention_cls = AscendDFlyAttentiveCorrection


class AscendDFlyModel(Glm5NextDFlyModel):
    hidden_correction_cls = AscendDFlyHiddenCorrection


class AscendGlm5NextDFlyForCausalLM(Glm5NextDFlyForCausalLM):
    model_cls = AscendDFlyModel

    @staticmethod
    def supports_platform() -> bool:
        return True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers:
            cache_layer = layer.self_attn.mla_attn.mla_attn
            cache_layer.model_version = "glm5_next"
            cache_layer.indexes_kv_by_block_stride = True


class AscendDFlyTargetReuse(Glm5NextDFlyTargetReuse):
    target_attention_cls = Glm5NextMLAAttention

    def validate_storage(self) -> None:
        pairs = [(source.mla_attn.mla_attn, dest.mla_attn.mla_attn) for source, dest in self.backbone_pairs] + [
            self.acorr_pair
        ]
        for target, draft in pairs:
            source_cache = target.kv_cache
            draft_cache = draft.kv_cache
            if (
                not source_cache
                or len(source_cache) != len(draft_cache)
                or any(
                    a.data_ptr() != b.data_ptr() or a.shape != b.shape or a.stride() != b.stride() or a.dtype != b.dtype
                    for a, b in zip(source_cache, draft_cache)
                )
            ):
                raise ValueError(f"DFly draft layer {draft.layer_name} must share the target KV cache")
        self._set_backbone_storage_aliases(False)


class AscendDFlyAclGraphManager(CudaGraphManager):
    def capture(
        self,
        create_forward_fn: Callable[[BatchExecutionDescriptor, bool], Callable[[CUDAGraphMode], None]],
        progress_bar_desc: str = "Capturing GLM-5.3 DFly ACL graphs",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        with communicator_switch():
            super().capture(create_forward_fn, "Capturing GLM-5.3 DFly ACL graphs", stream)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> None:
        # SFA reads metadata through persistent device buffers refreshed
        # by the builders before replay.
        super().run_fullgraph(desc)
        logger.info_once("FULL ACL graph replay is active for the GLM-5.3 DFly draft model.")


class AscendGlm5NextDFlySpeculator(Glm5NextDFlySpeculator):
    target_reuse_cls = AscendDFlyTargetReuse

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        parallel = vllm_config.parallel_config
        if any(
            size != 1
            for size in (
                parallel.data_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
            )
        ):
            raise ValueError("GLM-5.3 DFly on Ascend currently supports a single TP group.")
        if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("GLM-5.3 DFly on Ascend currently requires BF16 KV cache.")
        super().__init__(vllm_config, device)

    def load_draft_model(self, target_model, target_attn_layer_names):
        with draft_config_context():
            return super().load_draft_model(target_model, target_attn_layer_names)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.cudagraph_manager = None
        if self.speculative_config.enforce_eager or cudagraph_mode.decode_mode() != CUDAGraphMode.FULL:
            return

        if self.attn_cg_support.min_cg_support.value < AttentionCGSupport.UNIFORM_BATCH.value:
            logger.warning("GLM-5.3 DFly draft attention does not support FULL ACL graphs. Running the draft eagerly.")
            return

        query_width = self.num_query_per_req
        max_reqs = min(self.max_num_reqs, self.max_num_tokens // query_width)
        self.cudagraph_manager = AscendDFlyAclGraphManager(
            self.attn_vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={query_width: max_reqs},
        )

    def _query_attention_state(self, desc: BatchExecutionDescriptor, seq_lens_cpu_upper_bound: torch.Tensor):
        count = desc.num_tokens
        batch = count // self.num_query_per_req
        block_tables = [table[:batch] for table in self.block_tables.input_block_tables]
        bounds = seq_lens_cpu_upper_bound[:batch]
        shared_args = dict(
            num_reqs=batch,
            max_seq_len=self.draft_max_seq_len,
            block_tables=block_tables,
            kv_cache_config=self.kv_cache_config,
            attn_state=AscendAttentionState.SpecDecoding,
            parallel_config=self.attn_vllm_config.parallel_config,
            causal=True,
        )
        metadata = build_attn_metadata(
            **shared_args,
            attn_groups=self.attn_groups,
            num_tokens=count,
            query_start_loc_gpu=self.input_buffers.query_start_loc[: batch + 1],
            query_start_loc_cpu=torch.from_numpy(self.arange_np[: batch + 1]) * self.num_query_per_req,
            max_query_len=self.num_query_per_req,
            seq_lens=self.input_buffers.seq_lens[:batch],
            slot_mappings=self._slot_mappings[:, :count],
            seq_lens_cpu_upper_bound=(bounds + self.num_query_per_req).clamp(max=self.max_model_len),
            positions=self.input_buffers.positions[:count],
        )
        metadata.update(
            build_attn_metadata(
                **shared_args,
                attn_groups=self.acorr_attn_groups,
                num_tokens=batch,
                query_start_loc_gpu=self.acorr_query_start_loc[: batch + 1],
                query_start_loc_cpu=torch.from_numpy(self.arange_np[: batch + 1]),
                max_query_len=1,
                seq_lens=self.acorr_seq_lens[:batch],
                slot_mappings=self._acorr_slot_mappings[:, :batch],
                seq_lens_cpu_upper_bound=bounds.clamp(min=1, max=self.max_model_len),
                positions=self.acorr_positions[:batch],
                is_prefilling=self.acorr_is_prefilling[:batch],
            )
        )
        slots = build_slot_mappings_by_layer(self._slot_mappings[:, :count], self.kv_cache_config)
        return metadata, slots

    def _run_query_model(self, count, metadata, slots, cg_mode) -> None:
        batch = count // self.num_query_per_req
        with set_ascend_forward_context(
            metadata,
            self.attn_vllm_config,
            num_tokens=count,
            model_instance=self.model,
            is_draft_model=True,
            aclgraph_runtime_mode=cg_mode,
        ):
            _EXTRA_CTX.capturing = torch.npu.is_current_stream_capturing()
            context = get_forward_context()
            context.slot_mapping = slots or {}
            context.is_padding = self.input_buffers.is_padding[:count]
            self.query_model(
                input_ids=self.input_buffers.input_ids[:count],
                positions=self.input_buffers.positions[:count],
                target_hidden=self.target_hidden_states[:batch],
                active=self.active_requests[:batch],
                acorr_ctx_alive=self.acorr_ctx_alive[:batch],
            )
