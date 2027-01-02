# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, prepare_inputs_to_capture
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTP_BLOCK_SIZE
from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import DMTPSpeculator, greedy_selector_walk

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.utils import communicator_switch

from .config import QWEN4_TEXT_TYPES


class AscendDMTPSpeculator(DMTPSpeculator, AscendDFlashSpeculator):
    """Use vLLM's managed native MTP and selector with Ascend DFlash and ACL graphs."""

    _lmhead_tp_sample_draft_supported = False

    first_score_slot = 2

    def __init__(self, vllm_config, device):
        if vllm_config.speculative_config.num_speculative_tokens == DMTP_BLOCK_SIZE - 1:
            super().__init__(vllm_config, device)
            return
        # TODO: #71185's constructor requires seven verifier tokens. Keep
        # the same T1 buffers while sizing the DFlash sampler for the prefix.
        DFlash2Speculator.__init__(self, vllm_config, device)
        blocks = max(self.max_num_reqs, self.max_num_tokens // self.num_query_per_req)
        self._t1 = torch.zeros(blocks, dtype=torch.int64, device=device)
        self._t1_hidden = torch.zeros(blocks, self.hidden_size, dtype=self.dtype, device=device)
        self.native_mtp = None
        self.native_attn_groups = []

    def load_draft_model(self, target_model, target_attn_layer_names):
        target = self.vllm_config.model_config
        qwen4 = target.hf_text_config.model_type in QWEN4_TEXT_TYPES
        if not qwen4 and not target.quantization:
            return super().load_draft_model(target_model, target_attn_layer_names)

        from .native_mtp import load_native_mtp

        # #71185 always builds a BF16 Qwen3.5 predictor. Load the block draft
        # through the same DFlash2 path and register our native layers before
        # the upstream speculator collects the two attention groups.
        model = super(DMTPSpeculator, self).load_draft_model(target_model, target_attn_layer_names)
        language_model = (
            target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        )
        self.first_score_slot = 1 if qwen4 else 2
        self.native_mtp = load_native_mtp(
            self.vllm_config, language_model.model.embed_tokens, self.device, self.max_num_reqs, self.max_num_tokens
        )
        return model

    def _generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ):
        # Qwen4 scores the next token at slots 1..6. Qwen3 scores the mask at
        # slots 2..7. Both need all eight input rows for bidirectional attention.
        hidden = self._run_model(
            num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
        )
        t1 = self._t1[:num_reqs]
        self.draft_tokens[:num_reqs, 0] = t1
        if self.num_speculative_steps == 1:
            return
        count = self.num_query_per_req - 2
        start = self.first_score_slot
        suffix = hidden.view(-1, self.num_query_per_req, self.hidden_size)[
            :num_reqs, start : start + count
        ].contiguous()
        ids, logits = self.model.compute_candidates(suffix.view(-1, self.hidden_size))
        ids = ids.view(num_reqs, count, self.top_k)
        scores = self.model.model.candidate_selector(ids, logits.view_as(ids), suffix, t1)
        # Later candidates cannot affect the greedy walk's prefix.
        n = self.num_speculative_steps - 1
        self.draft_tokens[:num_reqs, 1:] = greedy_selector_walk(ids[:, :n], scores[:, :n])

    @property
    def _native_query_len(self) -> int:
        # Native MTP reuses the target's k + 1 rows, even when the parallel
        # draft evaluates a larger block and returns only its first k tokens.
        return self.num_speculative_steps + 1

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        super().init_cudagraph_manager(cudagraph_mode)
        self.native_cudagraph_manager = CudaGraphManager(
            self.vllm_config,
            self.device,
            self.query_cudagraph_manager.cudagraph_mode,
            decode_query_lens={self._native_query_len: self.max_num_reqs},
        )

    def capture(self) -> None:
        native = self.native_mtp
        assert native is not None

        def create_forward(desc):
            n, t = desc.num_reqs, desc.num_tokens
            # Native layers are causal and included in the target attention
            # groups. Capture with their target builders: FA3 updates the same
            # per-bucket tiling buffers when the runner prepares each batch.
            metadata, slots = prepare_inputs_to_capture(
                n,
                t,
                self.model_state,
                self.target_input_buffers,
                self.block_tables,
                self.target_attn_groups,
                self.kv_cache_config,
                full_cudagraph=True,
                max_query_len=self._native_query_len,
            )
            native.last_indices[:n].zero_()

            def forward(mode):
                with set_forward_context(
                    metadata,
                    self.vllm_config,
                    num_tokens=t,
                    cudagraph_runtime_mode=mode,
                    slot_mapping=slots,
                    batch_descriptor=BatchDescriptor(num_tokens=t),
                ):
                    hidden = native.forward(n, t)
                self._native_t1(n, hidden)

            return forward

        with communicator_switch():
            self.native_cudagraph_manager.capture(create_forward, "Capturing DMTP native ACL graphs")
        super().capture()

    def _advance_native(
        self,
        input_batch: InputBatch,
        last_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
    ) -> None:
        n, t = input_batch.num_reqs, input_batch.num_tokens
        offsets = input_batch.query_start_loc_np[: n + 1]
        width = self._native_query_len
        uniform = width if (offsets[1:] - offsets[:-1] == width).all() else None
        desc = self.native_cudagraph_manager.dispatch(n, t, uniform_token_count=uniform, num_active_loras=0)
        # Reuse target FA3 metadata only for exactly the captured target layout.
        # Prefill, mixed batches and unmatched buckets use upstream batched MTP.
        if (
            desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_tokens != input_batch.num_tokens_after_padding
            or desc.num_reqs != input_batch.num_reqs_after_padding
        ):
            return super()._advance_native(
                input_batch, last_hidden_states, num_sampled, num_rejected, last_sampled, next_prefill_tokens
            )

        native = self.native_mtp
        assert native is not None
        native.prepare(
            input_batch.input_ids,
            input_batch.positions,
            last_hidden_states,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            n,
            t,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
        )
        # Stale indices from a larger previous batch can exceed this bucket.
        native.last_indices[n : desc.num_reqs].zero_()
        self.native_cudagraph_manager.run_fullgraph(desc)
