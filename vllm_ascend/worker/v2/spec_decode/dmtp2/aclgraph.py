# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import replace

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.compilation.updatable_graph import ContextSource
from vllm_ascend.worker.v2.aclgraph_utils import model_capture_wrapper
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.utils import communicator_switch


class _DMTPTrunkDispatch:
    """Both attention modes require exact decode batches with a full live block."""

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, **kwargs):
        desc = super().dispatch(num_reqs, num_tokens, uniform_token_count, num_active_loras, **kwargs)
        batch = self.speculator.input_batch
        # The host upper bound is conservative after rejection. A clipped
        # lookahead block has no cache slots for its tail and needs eager attention.
        if (
            batch.has_prefill
            or desc.num_reqs != num_reqs
            or desc.num_tokens != num_tokens
            or num_reqs == 0
            or int(batch.seq_lens_cpu_upper_bound[:num_reqs].max()) + self.decode_query_len
            >= self.speculator.max_model_len
        ):
            return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_reqs=num_reqs, num_tokens=num_tokens)
        return desc

    def run_fullgraph(self, desc):
        logger.info_once("ACL graph replay is active for the DMTP2 residual draft trunk.")
        return super().run_fullgraph(desc)


class DMTPResidualGraphManager(_DMTPTrunkDispatch, DFlashCudaGraphManager):
    """Fixed-width query and selector; the residual layers read device page tables."""

    def __init__(self, speculator):
        super().__init__(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {speculator.num_query_per_req: speculator.max_num_reqs},
        )
        self.speculator = speculator

    def capture(self, *args, **kwargs):
        with communicator_switch(), model_capture_wrapper(self.speculator, False):
            super().capture(*args, **kwargs)


class DMTPDFlashGraphManager(_DMTPTrunkDispatch, DFlashAclGraphManager):
    """Use DFlash's normal capture and live FIA task updates for the trunk."""

    def __init__(self, speculator):
        super().__init__(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {speculator.num_query_per_req: speculator.max_num_reqs},
            speculator=speculator,
        )
        self.update_stream = speculator.update_stream


class DMTPFirstTokenGraphManager(DFlashCudaGraphManager):
    """Causal MTP pass over the verifier rows, including last-valid-row selection."""

    def __init__(self, speculator, layer_names):
        super().__init__(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {speculator.num_query_per_req: speculator.max_num_reqs},
        )
        self.layer_names = layer_names
        self.update_stream = speculator.update_stream

    def capture_t1(self, speculator):
        # Keep the cache-group indices (including empty groups) and the configured
        # attention builders. Only native MTP layers execute in this graph.
        groups = []
        for bucket in speculator.attn_groups:
            native_groups = []
            for group in bucket:
                names = [name for name in group.layer_names if name in self.layer_names]
                if names:
                    native_groups.append(replace(group, layer_names=names))
            groups.append(native_groups)

        def prepare_forward(num_reqs, metadata):
            for bucket in groups:
                for group in bucket:
                    if group.backend is AscendFlashAttentionBackend:
                        # Recompute the FA plan on device from this step's persistent lengths.
                        group.update_draft_decode_metadata(metadata)

        with communicator_switch():
            super().capture(
                speculator._capture_t1,
                speculator.input_buffers,
                speculator.block_tables,
                groups,
                speculator.kv_cache_config,
                speculator.max_model_len,
                causal=True,
                prepare_forward=prepare_forward,
                progress_bar_desc="Capturing DMTP2 T1 ACL graphs",
            )

    def match(self, batch):
        num_reqs, num_tokens = batch.num_reqs, batch.num_tokens
        if (
            batch.has_prefill
            or num_tokens != batch.num_tokens_after_padding
            or num_tokens != num_reqs * self.decode_query_len
            or not (batch.num_scheduled_tokens[:num_reqs] == self.decode_query_len).all()
        ):
            return None
        desc = self.dispatch(num_reqs, num_tokens, self.decode_query_len, 0)
        if desc.cg_mode == CUDAGraphMode.FULL and desc.num_reqs == num_reqs and desc.num_tokens == num_tokens:
            return desc
        return None

    def replay_t1(self, desc, metadata):
        logger.info_once("ACL graph replay is active for DMTP2 T1.")
        graph = self.graphs[desc]
        # FA reads the persistent device lengths. FIA binds the live lengths
        # and page tables to the tasks registered by this capture.
        if not graph.tasks:
            return super().run_fullgraph(desc)
        tasks = graph.resolve_tasks(ContextSource(metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        super().run_fullgraph(desc)
        graph.update(self.update_stream, tasks)
