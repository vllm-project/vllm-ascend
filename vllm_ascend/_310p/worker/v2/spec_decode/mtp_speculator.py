# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# mypy: ignore-errors

"""310P MTP speculator: CPU block-table slot mappings + RoPE flag + draft quant.

Target path aligns with MRv1 concurrent uniform SpecDecoding FULL (hybrid
``prepare_attn`` actual/pad split). Draft-prefill FULL (K=1) uses
``AutoRegressiveAclGraphManager310`` with SpecDecoding capture (splitfuse).
K>1 draft-decode FULL uses per-step graphs: host slot_mapping between steps.
"""

from __future__ import annotations

import copy
import os
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend._310p.worker.v2.spec_utils import (
    cached_offsets,
    copy_prefix_310p,
    get_async_mtp_state,
    prepare_decode_inputs_cpu,
    set_async_mtp_state,
    set_draft_step_host,
    update_draft_inputs_cpu,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory
from vllm_ascend.worker.v2.spec_decode.mtp import get_mtp_draft_parallel_config
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


class AscendMTPSpeculator310(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator for 310P MRv2 (Triton-free draft loop)."""

    def _create_draft_vllm_config(self) -> VllmConfig:
        draft_model_config = self.speculative_config.draft_model_config
        # Draft MTP ModelConfig often carries a *callable* hf_overrides composed by
        # SpeculativeConfig.compose_draft_hf_overrides (e.g. Qwen3 legacy normalizer).
        # Ascend W8A8 has no HF quantization_config; platform auto-detect re-runs
        # get_quant_config during VllmConfig.replace(), which requires dict overrides.
        # Copy so we do not mutate the shared SpeculativeConfig.draft_model_config.
        model_config_for_vllm = draft_model_config
        if not isinstance(getattr(draft_model_config, "hf_overrides", None), dict):
            model_config_for_vllm = copy.copy(draft_model_config)
            model_config_for_vllm.hf_overrides = {}

        parallel_config = get_mtp_draft_parallel_config(self.vllm_config)
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=model_config_for_vllm,
            parallel_config=parallel_config,
            quant_config=self.vllm_config.quant_config,
        )

        target_path = os.path.realpath(self.vllm_config.model_config.model)
        draft_path = os.path.realpath(draft_model_config.model)
        if target_path == draft_path and self.vllm_config.quant_config is not None:
            draft_vllm_config = replace(
                draft_vllm_config,
                quant_config=self.vllm_config.quant_config,
            )
        return draft_vllm_config

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.draft_vllm_config)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = spec_config.draft_model_config.hf_config if spec_config is not None else None
        self.share_mtp_topk_indices = (
            getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def _as_numpy_host(self, value: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value.astype(np.int64, copy=False)
        if value.device.type == "cpu":
            return value.detach().numpy().astype(np.int64, copy=False)
        # Sync D2H is illegal while an NPU stream is capturing (GLOBAL mode).
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "310P draft slot_mapping cannot D2H while the NPU stream is capturing; "
                "prepare host mirrors outside ACLGraph capture."
            )
        return value.detach().cpu().numpy().astype(np.int64, copy=False)

    def _compute_draft_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
    ) -> dict[str, torch.Tensor]:
        idx_mapping_np = self._as_numpy_host(idx_mapping)
        query_start_loc_np = self._as_numpy_host(query_start_loc)
        positions_np = self._as_numpy_host(positions)
        slot_mappings = self.block_tables.compute_slot_mappings(
            idx_mapping_np,  # type: ignore[arg-type]
            query_start_loc_np,  # type: ignore[arg-type]
            positions_np,  # type: ignore[arg-type]
            num_tokens_padded=num_tokens_padded,
        )
        return build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config)

    @contextmanager
    def _rope_position_flag_310p(self):
        AscendRotaryEmbedding310.set_rope_position_flag_310p(True)
        try:
            yield
        finally:
            AscendRotaryEmbedding310.set_rope_position_flag_310p(False)

    def capture(self) -> None:
        """Capture draft-prefill FULL + per-step draft-decode FULL on 310P."""
        self.last_token_indices.zero_()
        logger.info(
            "Capturing 310P MTP draft ACLGraph (draft-prefill FULL + SpecDecoding; draft-decode per-step FULL)."
        )
        super().capture()

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._rope_position_flag_310p():
            return super()._run_model(
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
            )

    def _calc_next_seq_lens_cpu(self, seq_lens_cpu, num_reqs, num_reqs_padded, step):
        """Match prepare_decode_inputs: seq = target - rejected + step."""
        next_seqs_cpu = seq_lens_cpu[:num_reqs_padded].clone()
        rejected = getattr(self, "_last_num_rejected_cpu", None)
        if rejected is not None and rejected.numel() >= num_reqs:
            next_seqs_cpu[:num_reqs] = next_seqs_cpu[:num_reqs] - rejected[:num_reqs].to(next_seqs_cpu.dtype)
        next_seqs_cpu = torch.clamp(next_seqs_cpu + step, max=self.max_model_len)
        next_seqs_cpu[num_reqs:].fill_(0)
        return next_seqs_cpu

    def _build_draft_attn_metadata(
        self,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        cg_mode: CUDAGraphMode,
        num_query_per_req: int = 1,
        causal: bool = True,
        query_start_loc_np: np.ndarray | None = None,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Keep the legacy metadata entry point for 310P draft graphs."""
        assert self.input_batch is not None
        seq_lens_cpu = None
        is_prefilling = torch.from_numpy(self.input_batch.is_prefilling_np)
        if self.use_dcp:
            assert self.dcp_manager is not None
            seq_lens_cpu, is_prefilling = self.dcp_manager.prepare_draft_dcp_metadata_inputs(
                target_seq_lens_cpu=self._get_seq_lens_cpu(num_reqs_padded),
                is_prefilling=is_prefilling,
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                step=step,
                max_model_len=self.max_model_len,
            )

        with build_attn_metadata_factory(
            self.input_buffers.positions,
            num_tokens_padded,
            is_prefilling,
            seq_lens_cpu=seq_lens_cpu,
            parallel_config=self.draft_vllm_config.parallel_config,
        ):
            # The upstream builders now take a batch descriptor. Preserve the
            # 310P call sites while routing through the current Ascend hooks.
            batch_desc = BatchExecutionDescriptor(
                cg_mode=cg_mode,
                num_tokens=num_tokens_padded,
                num_reqs=num_reqs_padded,
            )
            if query_start_loc_np is not None:
                attn_metadata = self._build_attn_metadata(
                    num_reqs=num_reqs,
                    batch_desc=batch_desc,
                    query_start_loc_np=query_start_loc_np,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                    causal=causal,
                    dcp_local_seq_lens=dcp_local_seq_lens,
                )
            else:
                attn_metadata = self._build_uniform_attn_metadata(
                    batch_desc=batch_desc,
                    num_reqs=num_reqs,
                    num_query_per_req=num_query_per_req,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                    causal=causal,
                    dcp_local_seq_lens=dcp_local_seq_lens,
                )
        if attn_metadata is not None:
            # Align with draft ACLGraph capture: q_len>1 / step0 → SpecDecoding
            # (splitfuse); single-token draft-decode → DecodeOnly (PA).
            q_len = num_tokens_padded // max(num_reqs_padded, 1) if num_reqs_padded else 1
            use_spec_decoding = step == 0 or num_query_per_req > 1 or q_len > 1
            draft_attn_state = (
                AscendAttentionState.SpecDecoding if use_spec_decoding else AscendAttentionState.DecodeOnly
            )
            for metadata in attn_metadata.values():
                if metadata is None:
                    continue
                metadata.attn_state = draft_attn_state

            # Step 0 is draft prefill; only decode steps update CPU lengths.
            if step > 0:
                self._update_decode_attn_metadata(attn_metadata, step, num_reqs)
        return attn_metadata

    def _prepare_decode_inputs(
        self,
        input_batch: Any,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,
    ) -> None:
        """Override upstream Triton _prepare_decode_inputs_kernel for 310P."""
        del skip_attn, batch_desc
        prepare_decode_inputs_cpu(
            self.draft_tokens[:num_reqs, 0],
            input_batch.seq_lens,
            num_rejected,
            self.input_buffers,
            self.sample_src_positions,
            self.max_model_len,
            self.max_num_reqs,
            self.advance_draft_positions,
        )

    @staticmethod
    def _device_decode_slots(
        tables: Any,
        batch: Any,
        positions: torch.Tensor,
        num_tokens_padded: int,
    ) -> torch.Tensor | None:
        """Compute K>1 draft-decode slot_mappings on device without D2H sync."""
        n = positions.shape[0]
        if get_async_mtp_state() is None or batch is None or n != batch.num_reqs or n > num_tokens_padded:
            return None
        cache_key = getattr(tables, "_gather_cache_key", None)
        if cache_key is None or cache_key[0] < n or cache_key[1] != tables._table_version:
            return None
        rows_np = batch.idx_mapping_np[:n].astype(np.int64, copy=False)
        if cache_key[2][: rows_np.nbytes] != rows_np.tobytes():
            return None
        offsets = cached_offsets(positions.device, max(tables.max_num_reqs, num_tokens_padded))[:n]
        for group, (table, block_size, enabled) in enumerate(
            zip(tables.input_block_tables, tables.kernel_block_sizes, tables._slot_mapping_enabled)
        ):
            slots = tables.slot_mappings[group]
            if enabled:
                if num_tokens_padded > n:
                    slots[n:num_tokens_padded].fill_(PAD_SLOT_ID)
                block_offsets = positions.div(block_size, rounding_mode="floor")
                blocks = table.flatten().index_select(0, offsets * table.shape[1] + block_offsets)
                values = (blocks * block_size + positions.remainder(block_size)).to(slots.dtype)
                copy_prefix_310p(slots, values, offsets)
            else:
                slots[:num_tokens_padded].fill_(PAD_SLOT_ID)
        return tables.slot_mappings[:, :num_tokens_padded]

    @torch.inference_mode()
    def propose(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if get_async_mtp_state() is not None:
            # Async MTP step 0 prepares inputs on device; skip pre-step0 host D2H.
            return super().propose(*args, **kwargs)
        num_rejected = kwargs.get("num_rejected")
        if num_rejected is None and len(args) >= 7:
            num_rejected = args[6]
        # Prefer host mirror published by postprocess_sampled (already synced).
        # Avoid an extra device→host copy on every MTP propose.
        if getattr(self, "_last_num_rejected_cpu", None) is None and isinstance(num_rejected, torch.Tensor):
            if num_rejected.device.type == "cpu":
                self._last_num_rejected_cpu = num_rejected
            else:
                self._last_num_rejected_cpu = num_rejected.detach().to("cpu")
        return super().propose(*args, **kwargs)

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        num_speculative_steps: int | None = None,
    ) -> None:
        """Skip Ascend metadata H2D under ACLGraph capture (pageable memcpy ban)."""
        # Call GPU AR generate_draft (sample + update_draft_inputs) without the
        # Ascend post-step ``seq_lens_cpu.copy_`` which is illegal while capturing.
        TargetDependentARSpeculator._decode(
            self,
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            # vLLM #60335 added `num_speculative_steps` on main.
            num_speculative_steps,
        )
        if attn_metadata is None or torch.npu.is_current_stream_capturing():
            return
        self._update_decode_attn_metadata(attn_metadata, 1, num_reqs)

    def _set_draft_step(self, step: int) -> None:
        self.current_draft_step.fill_(step)
        set_draft_step_host(step)

    # #60989 invokes _decode through the new shared AR loop.
    _decode = _generate_draft

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor | None = None,
        num_speculative_steps: int | None = None,
    ) -> None:
        """K>1 draft decode: per-step FULL replay or eager CPU slot mappings."""
        state = get_async_mtp_state()
        if state is not None:
            commit, last = state
            if commit is not None:
                commit()
                set_async_mtp_state((None, last))

        assert seq_lens_cpu_upper_bound is not None
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        idx_mapping = self.idx_mapping[:num_reqs]
        seq_ub = seq_lens_cpu_upper_bound
        rejected = getattr(self, "_last_num_rejected_cpu", None)
        if rejected is not None and rejected.numel() >= num_reqs:
            seq_ub = seq_lens_cpu_upper_bound.clone()
            seq_ub[:num_reqs] = seq_ub[:num_reqs] - rejected[:num_reqs].to(seq_ub.dtype)

        use_full = batch_desc.cg_mode == CUDAGraphMode.FULL
        # A graph captured for step 1 cannot switch between distinct draft layers.
        if use_full and self.num_speculative_steps > 2:
            draft_config = self.draft_vllm_config.model_config.hf_text_config
            layers = getattr(draft_config, "mtp_num_hidden_layers", None)
            if layers is None:
                layers = getattr(draft_config, "num_nextn_predict_layers", None)
            if layers != 1:
                use_full = False
                # Preserve DP-negotiated token/request padding when num_tokens_across_dp
                # is active so DPMetadata.make() never sees a rank token mismatch.
                fallback_tokens = batch_desc.num_tokens if num_tokens_across_dp is not None else num_reqs
                fallback_reqs = batch_desc.num_reqs if num_tokens_across_dp is not None else num_reqs
                batch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=fallback_tokens,
                    num_reqs=fallback_reqs,
                )
        attn_metadata = None
        slot_mappings_by_layer = None
        assert num_speculative_steps is not None
        # vLLM #60335 passes the per-batch step count on main.
        for step in range(1, num_speculative_steps):
            if not skip_attn and (self.advance_draft_positions or step == 1):
                # Prefer device-side slot computation (supports padded decode graphs);
                # fall back to CPU block-table lookup on cache miss.
                slots = self._device_decode_slots(
                    self.block_tables,
                    getattr(self, "input_batch", None),
                    positions,
                    batch_desc.num_tokens,
                )
                if slots is not None:
                    slot_mappings_by_layer = build_slot_mappings_by_layer(slots, self.kv_cache_config)
                else:
                    slot_mappings_by_layer = self._compute_draft_slot_mappings(
                        idx_mapping,
                        query_start_loc,
                        positions,
                        batch_desc.num_tokens,
                    )
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=batch_desc.num_reqs or num_reqs,
                    num_tokens_padded=batch_desc.num_tokens,
                    seq_lens_cpu_upper_bound=seq_ub,
                    step=step,
                    cg_mode=batch_desc.cg_mode,
                )
                if attn_metadata is not None:
                    for meta in attn_metadata.values():
                        if meta is None:
                            continue
                        seq_lens = getattr(meta, "seq_lens", None)
                        if seq_lens is not None and seq_lens.device != self.device:
                            meta.seq_lens = seq_lens.to(device=self.device, non_blocking=False)

            self._set_draft_step(step)
            if use_full:
                assert self.decode_cudagraph_manager is not None
                self._pending_draft_attn_metadata = attn_metadata
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                if self.num_speculative_steps > 2:
                    tokens, hidden = self.decode_cudagraph_manager.decode_step_outputs[batch_desc]
                    update_draft_inputs_cpu(
                        tokens,
                        self.current_draft_step,
                        hidden,
                        self.draft_tokens,
                        self.hidden_states,
                        self.input_buffers,
                        self.sample_src_positions,
                        num_reqs,
                        self.max_model_len,
                        num_speculative_steps,
                        self.advance_draft_positions,
                        safe_replay_write=True,
                    )
                if attn_metadata is not None and step < num_speculative_steps - 1 and not self.advance_draft_positions:
                    self._update_decode_attn_metadata(attn_metadata, 1, num_reqs)
            else:
                self._generate_draft(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    num_speculative_steps=num_speculative_steps,
                )
