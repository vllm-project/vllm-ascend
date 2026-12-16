# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, prepare_inputs_to_capture
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import DMTPSpeculator

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.utils import communicator_switch


class AscendDMTPSpeculator(DMTPSpeculator, AscendDFlashSpeculator):
    """Use vLLM's managed native MTP and selector with Ascend DFlash and ACL graphs."""

    _lmhead_tp_sample_draft_supported = False

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        super().init_cudagraph_manager(cudagraph_mode)
        self.native_cudagraph_manager = CudaGraphManager(
            self.vllm_config,
            self.device,
            self.query_cudagraph_manager.cudagraph_mode,
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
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
                max_query_len=self.num_query_per_req,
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
        uniform = self.num_query_per_req if (offsets[1:] - offsets[:-1] == self.num_query_per_req).all() else None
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
