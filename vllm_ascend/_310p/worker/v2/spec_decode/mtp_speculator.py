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
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend._310p.worker.v2.spec_utils import (
    get_async_mtp_commit,
    prepare_decode_inputs_cpu,
    set_async_mtp_commit,
    set_draft_step_host,
    update_draft_inputs_cpu,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.models.qwen4_exp.recoverssm_config import QWEN4_MTP_ARCHITECTURES
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory
from vllm_ascend.worker.v2.spec_decode.mtp import get_mtp_draft_parallel_config
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


class AscendMTPSpeculator310(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator for 310P MRv2 (Triton-free draft loop)."""

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Draft prefill has dynamic request boundaries. Only the following
        # one-query steps of a shared draft layer reuse the same graph.
        if QWEN4_MTP_ARCHITECTURES.isdisjoint(self.speculative_config.draft_model_config.architectures):
            super().init_cudagraph_manager(cudagraph_mode)
            return
        super().init_cudagraph_manager(CUDAGraphMode.NONE)
        if self.num_speculative_steps <= 1:
            return
        cfg = self.vllm_config.model_config.hf_text_config
        if (
            cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and self.advance_draft_positions
            and not self.speculative_config.enforce_eager
            and self.max_model_len > cfg.indexer_budget
            and getattr(cfg, "mtp_num_hidden_layers", 0) == 1
            and self.vllm_config.lora_config is None
        ):
            from vllm_ascend.models.qwen4_exp.qsa import AscendQwen4ExpQSAAttention

            from .aclgraph import DraftQsaDecode

            layers = [x for x in self.model.modules() if isinstance(x, AscendQwen4ExpQSAAttention)]
            if len(layers) != 1 or not layers[0].is_mtp_qsa or not layers[0]._needs_indexer_cache:
                return
            manager = DraftQsaDecode(
                self.vllm_config,
                self.device,
                CUDAGraphMode.FULL_DECODE_ONLY,
                decode_query_lens={1: self.max_num_reqs},
                is_draft_model_prefill=False,
                decode_request_sizes=self.vllm_config.get_draft_decode_cudagraph_request_sizes(),
            )
            manager.speculator = self
            manager.layer = layers[0]
            manager.update_stream = self.update_stream
            self.decode_cudagraph_manager = manager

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
        engram_config = self.vllm_config.engram_config
        if not QWEN4_MTP_ARCHITECTURES.isdisjoint(draft_model_config.architectures):
            # The draft head has no PLE layer. Keep CPU offload on the target.
            engram_config = None
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=model_config_for_vllm,
            parallel_config=parallel_config,
            quant_config=self.vllm_config.quant_config,
            engram_config=engram_config,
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
        del skip_attn
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        seq_np = getattr(input_batch, "seq_lens_np", None)
        self._last_decode_idx_mapping_np = np.asarray(idx_np[:num_reqs], dtype=np.int64) if idx_np is not None else None
        self._last_decode_target_seq_np = np.asarray(seq_np[:num_reqs], dtype=np.int64) if seq_np is not None else None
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
        num_tokens_padded = getattr(batch_desc, "num_tokens", num_reqs) if batch_desc is not None else num_reqs
        num_tokens_padded = min(num_tokens_padded, self.input_buffers.input_ids.shape[0])
        if num_tokens_padded > num_reqs:
            # FULL decode graphs embed padded rows as well. Clear them after the
            # prefix copy so stale step-0 IDs (or 310P unaligned tail writes)
            # are never embedded.
            self.input_buffers.input_ids[num_reqs:num_tokens_padded].zero_()

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: Any = None,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        # Dummy runs bypass postprocess_sampled and receive zero rejections.
        if dummy_run:
            self._last_num_rejected_cpu = torch.zeros_like(num_rejected, device="cpu")
        elif get_async_mtp_commit() is None and getattr(self, "_last_num_rejected_cpu", None) is None:
            # Normal steps reuse the ready mirror from postprocess_sampled.
            # Async step 0 needs no host mirror until the deferred commit.
            self._last_num_rejected_cpu = num_rejected.detach().to("cpu")
        try:
            return super().propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
        finally:
            self._last_num_rejected_cpu = None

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

    def _precompute_decode_steps_310p(
        self,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
        num_speculative_steps: int,
        idx_mapping_np: np.ndarray,
        base_pos_np: np.ndarray,
        seq_ub_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute slot_mappings and seq_lens for steps 1..K-1 in ONE packed H2D."""
        n_steps = num_speculative_steps - 1
        bt = self.block_tables
        n_groups = bt.num_kv_cache_groups
        # Double-buffered flat 1D pinned host + device staging buffers with explicit
        # per-slot completion events so host writes never race with an in-flight H2D,
        # and reshaped prefixes are 100% contiguous (no pageable clone).
        slot_idx = getattr(self, "_p1_buf_idx", 0)
        self._p1_buf_idx = 1 - slot_idx
        if getattr(self, "_p1_h2d_events", None) is None:
            self._p1_h2d_events: list[torch.npu.Event | None] = [None, None]
        prev_ev = self._p1_h2d_events[slot_idx]
        if prev_ev is not None:
            prev_ev.synchronize()

        need_slots = n_steps * n_groups * num_tokens_padded
        pin_memory = self.device.type == "npu" and is_pin_memory_available()
        if getattr(self, "_p1_slots_pins", None) is None:
            cap_slots = max(need_slots, n_steps * n_groups * self.max_num_reqs)
            self._p1_slots_pins = [
                torch.empty((cap_slots,), dtype=bt.slot_mappings.dtype, pin_memory=pin_memory) for _ in range(2)
            ]
            self._p1_slots_devs = [
                torch.empty((cap_slots,), dtype=bt.slot_mappings.dtype, device=self.device) for _ in range(2)
            ]
        elif self._p1_slots_pins[slot_idx].numel() < need_slots:
            cap_slots = max(need_slots, n_steps * n_groups * self.max_num_reqs)
            self._p1_slots_pins[slot_idx] = torch.empty(
                (cap_slots,), dtype=bt.slot_mappings.dtype, pin_memory=pin_memory
            )
            self._p1_slots_devs[slot_idx] = torch.empty((cap_slots,), dtype=bt.slot_mappings.dtype, device=self.device)
        need_seqs = n_steps * num_reqs_padded
        if getattr(self, "_p1_seqs_pins", None) is None:
            cap_seqs = max(need_seqs, n_steps * self.max_num_reqs)
            self._p1_seqs_pins = [torch.empty((cap_seqs,), dtype=torch.int32, pin_memory=pin_memory) for _ in range(2)]
            self._p1_seqs_devs = [torch.empty((cap_seqs,), dtype=torch.int32, device=self.device) for _ in range(2)]
        elif self._p1_seqs_pins[slot_idx].numel() < need_seqs:
            cap_seqs = max(need_seqs, n_steps * self.max_num_reqs)
            self._p1_seqs_pins[slot_idx] = torch.empty((cap_seqs,), dtype=torch.int32, pin_memory=pin_memory)
            self._p1_seqs_devs[slot_idx] = torch.empty((cap_seqs,), dtype=torch.int32, device=self.device)

        slots_pin_flat = self._p1_slots_pins[slot_idx][:need_slots]
        seqs_pin_flat = self._p1_seqs_pins[slot_idx][:need_seqs]
        slots_np = slots_pin_flat.view(n_steps, n_groups, num_tokens_padded).numpy()
        seqs_np = seqs_pin_flat.view(n_steps, num_reqs_padded).numpy()
        slots_np.fill(-1)
        seqs_np.fill(0)

        active = idx_mapping_np >= 0
        all_active = bool(active.all())
        rows = idx_mapping_np if all_active else np.where(active, idx_mapping_np, 0)

        for s_idx in range(n_steps):
            step = s_idx + 1
            if self.advance_draft_positions:
                pos_s = np.minimum(base_pos_np + s_idx, self.max_model_len - 1)
                seq_s = np.minimum(seq_ub_np + step, self.max_model_len)
            else:
                pos_s = base_pos_np
                seq_s = np.minimum(seq_ub_np, self.max_model_len)
            seqs_np[s_idx, :num_reqs] = seq_s
            for g, (btable, bsize) in enumerate(zip(bt.block_tables_cpu, bt.kernel_block_sizes)):
                if not bt._slot_mapping_enabled[g]:
                    continue
                bnums = btable[rows, pos_s // bsize]
                sl = bnums * bsize + (pos_s % bsize)
                if all_active:
                    slots_np[s_idx, g, :num_reqs] = sl
                else:
                    slots_np[s_idx, g, :num_reqs][active] = sl[active]

        # Two packed contiguous non_blocking H2D transfers (slots + seqs) covering all K-1 steps.
        slots_dev_flat = self._p1_slots_devs[slot_idx][:need_slots]
        slots_dev_flat.copy_(slots_pin_flat, non_blocking=True)
        seqs_dev_flat = self._p1_seqs_devs[slot_idx][:need_seqs]
        seqs_dev_flat.copy_(seqs_pin_flat, non_blocking=True)
        if self.device.type == "npu":
            ev = self._p1_h2d_events[slot_idx]
            if ev is None:
                ev = torch.npu.Event()
                self._p1_h2d_events[slot_idx] = ev
            ev.record()
        return (
            slots_dev_flat.view(n_steps, n_groups, num_tokens_padded),
            seqs_dev_flat.view(n_steps, num_reqs_padded),
        )

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor | None = None,
        num_speculative_steps: int | None = None,
    ) -> None:
        """K>1 draft decode: zero-D2H precomputed FULL replay or eager CPU slot mappings."""
        commit = get_async_mtp_commit()
        if commit is not None:
            # Waits ONLY on Main Graph rejection event while Draft Step 0 runs on NPU!
            commit()
            set_async_mtp_commit(None)

        assert seq_lens_cpu_upper_bound is not None
        assert num_speculative_steps is not None
        seq_ub = seq_lens_cpu_upper_bound
        rejected = getattr(self, "_last_num_rejected_cpu", None)
        if rejected is not None and rejected.numel() >= num_reqs:
            seq_ub = seq_lens_cpu_upper_bound.clone()
            seq_ub[:num_reqs] = seq_ub[:num_reqs] - rejected[:num_reqs].to(seq_ub.dtype)

        assert num_speculative_steps is not None
        use_full = batch_desc.cg_mode == CUDAGraphMode.FULL
        if (
            use_full
            and skip_attn
            and not QWEN4_MTP_ARCHITECTURES.isdisjoint(self.speculative_config.draft_model_config.architectures)
        ):
            use_full = False
        draft_cg_mode = CUDAGraphMode.FULL if use_full else CUDAGraphMode.NONE
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        idx_np = getattr(self, "_last_decode_idx_mapping_np", None)
        target_seq_np = getattr(self, "_last_decode_target_seq_np", None)

        # Fast path: FULL graph + CPU host mirrors -> precompute ALL K-1 steps in 1 packed H2D,
        # zero D2H syncs inside the loop!
        if (
            use_full
            and not skip_attn
            and idx_np is not None
            and target_seq_np is not None
            and idx_np.shape[0] == num_reqs
            and target_seq_np.shape[0] == num_reqs
            and num_speculative_steps > 1
        ):
            assert self.decode_cudagraph_manager is not None
            rej_np = (
                rejected[:num_reqs].numpy().astype(np.int64, copy=False)
                if rejected is not None and rejected.numel() >= num_reqs
                else np.zeros(num_reqs, dtype=np.int64)
            )
            kept_seq_np = np.maximum(target_seq_np - rej_np, 1)
            base_pos_np = (
                np.minimum(kept_seq_np, self.max_model_len - 1)
                if self.advance_draft_positions
                else np.maximum(kept_seq_np - 1, 0)
            )
            slots_dev, seqs_dev = self._precompute_decode_steps_310p(
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                num_tokens_padded=batch_desc.num_tokens,
                num_speculative_steps=num_speculative_steps,
                idx_mapping_np=idx_np,
                base_pos_np=base_pos_np,
                seq_ub_np=kept_seq_np,
            )
            # Build attn_metadata ONCE (for block_tables binding); seq_lens updated via D2D per step!
            attn_metadata = self._build_draft_attn_metadata(
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                num_tokens_padded=batch_desc.num_tokens,
                seq_lens_cpu_upper_bound=seq_ub,
                step=1,
                cg_mode=batch_desc.cg_mode,
            )
            for s_idx, step in enumerate(range(1, num_speculative_steps)):
                # Pure D2D on compute stream: ZERO host sync, ZERO host race!
                self.block_tables.slot_mappings[:, : batch_desc.num_tokens].copy_(slots_dev[s_idx])
                if attn_metadata is not None:
                    step_seq = seqs_dev[s_idx]
                    for meta in attn_metadata.values():
                        if meta is None:
                            continue
                        if getattr(meta, "seq_lens", None) is not None:
                            meta.seq_lens = step_seq[: meta.seq_lens.shape[0]]
                self._set_draft_step(step)
                self._pending_draft_attn_metadata = attn_metadata
                draft_tokens, hidden_states = self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                update_draft_inputs_cpu(
                    draft_tokens,
                    self.current_draft_step,
                    hidden_states,
                    self.draft_tokens,
                    self.hidden_states,
                    self.input_buffers,
                    self.sample_src_positions,
                    num_reqs,
                    self.max_model_len,
                    num_speculative_steps,
                    advance_draft_positions=self.advance_draft_positions,
                    num_tokens_padded=batch_desc.num_tokens,
                )
            return

        # Fallback path (eager / skip_attn / missing host mirrors)
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        idx_mapping = self.idx_mapping[:num_reqs]
        attn_metadata = None
        slot_mappings_by_layer = None
        for step in range(1, num_speculative_steps):
            if not skip_attn and (self.advance_draft_positions or step == 1):
                slot_mappings_by_layer = self._compute_draft_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    batch_desc.num_tokens,
                )
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=batch_desc.num_tokens,
                    seq_lens_cpu_upper_bound=seq_ub,
                    step=step,
                    cg_mode=draft_cg_mode,
                )
                if attn_metadata is not None:
                    for meta in attn_metadata.values():
                        if meta is None:
                            continue
                        seq_lens = getattr(meta, "seq_lens", None)
                        if seq_lens is not None and seq_lens.device != self.device:
                            meta.seq_lens = seq_lens.to(device=self.device, non_blocking=True)

            self._set_draft_step(step)
            if use_full:
                assert self.decode_cudagraph_manager is not None
                self._pending_draft_attn_metadata = attn_metadata
                draft_tokens, hidden_states = self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                update_draft_inputs_cpu(
                    draft_tokens,
                    self.current_draft_step,
                    hidden_states,
                    self.draft_tokens,
                    self.hidden_states,
                    self.input_buffers,
                    self.sample_src_positions,
                    num_reqs,
                    self.max_model_len,
                    num_speculative_steps,
                    advance_draft_positions=self.advance_draft_positions,
                    num_tokens_padded=batch_desc.num_tokens,
                )
                if attn_metadata is not None:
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
