# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager

logger = init_logger(__name__)


@contextmanager
def build_310p_dflash_capture_metadata(manager):
    from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph

    from vllm_ascend._310p.attention.attention_mask import make_dflash_window_mask
    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

    original = cudagraph.build_attn_metadata

    def build(**kwargs):
        metadata = build_attn_metadata(**kwargs, attn_state=AscendAttentionState.ChunkedPrefill)
        group_masks = {}
        views = {}
        tables = manager.speculator.block_tables
        groups = {table.data_ptr(): i for i, table in enumerate(tables.input_block_tables)}
        positions = manager.speculator.input_buffers.positions[: kwargs["num_tokens"]]
        for value in metadata.values():
            window = getattr(value, "dflash_window", None)
            if window is None or getattr(value, "dflash_window_mask", None) is not None:
                continue
            width = kwargs["max_seq_len"]
            local = positions
            gid = groups.get(value.block_tables.data_ptr())
            if (
                gid is not None
                and tables.cp_size == 1
                and manager.vllm_config.parallel_config.tensor_parallel_size == 1
            ):
                block = tables.kernel_block_sizes[gid]
                # The first query can retain block - 1 extra keys on its first page.
                limit = window + kwargs["max_query_len"] + block - 2
                if limit < width:
                    if (gid, window) not in views:
                        views[gid, window] = (value.block_tables.clone(), value.seq_lens.clone(), positions.clone())
                    value.block_tables, value.seq_lens, local = views[gid, window]
                    value.seq_lens_gpu = value.seq_lens
                    width = limit
            key = (window, value.causal, gid)
            if key not in group_masks:
                cols = torch.arange(width, device=positions.device, dtype=torch.int32)
                mask = make_dflash_window_mask(local, cols, window, value.causal)
                group_masks[key] = (local, cols, window, value.causal, mask)
            value.dflash_window_mask = group_masks[key][-1]
        manager._window_views[kwargs["num_tokens"]] = views
        manager._310p_masks[kwargs["num_tokens"]] = tuple(group_masks.values())
        return metadata

    cudagraph.build_attn_metadata = build
    try:
        yield
    finally:
        cudagraph.build_attn_metadata = original


class DFlashAclGraphManager310(DFlashAclGraphManager):
    def capture(self, *args, **kwargs):
        self._310p_masks = {}
        self._window_views = {}
        with build_310p_dflash_capture_metadata(self):
            return super().capture(*args, **kwargs)

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        desc = super().dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )
        if desc.cg_mode == CUDAGraphMode.FULL and (desc.num_reqs != num_reqs or desc.num_tokens != num_tokens):
            # ATB uses capture-time host query lengths. Replaying for fewer
            # requests would execute rows whose KV slots were not populated.
            logger.info_once("310P DFlash uses eager drafting for padded graph batches.")
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desc.num_active_loras,
                num_ubatches=num_ubatches,
            )
        return desc

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        from vllm_ascend._310p.attention.attention_mask import make_dflash_window_mask

        # Shift draft reads only. RoPE and cache write slots stay absolute.
        for (gid, window), buffers in self._window_views[desc.num_tokens].items():
            tables = self.speculator.block_tables
            source = tables.input_block_tables_cpu[gid][: desc.num_reqs]
            view = self.speculator._prepared_inputs.window_view(source, tables.kernel_block_sizes[gid], window)
            for dest, array in zip(buffers, view, strict=True):
                dest.copy_(torch.from_numpy(array).to(dtype=dest.dtype), non_blocking=True)
        for positions, columns, window, causal, mask in self._310p_masks[desc.num_tokens]:
            mask.copy_(make_dflash_window_mask(positions, columns, window, causal))
        logger.info_once("310P DFlash draft graph replay %s", desc)
        return super().run_fullgraph(desc)
