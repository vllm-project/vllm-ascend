# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.v1.worker.gpu.spec_decode.dspine import speculator as upstream

from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator


class AscendDSpineSpeculator(upstream.DSpineSpeculator, AscendDFlash2Speculator):
    """Use upstream DSpine candidate preparation with the Ascend DFlash2 runtime."""


# Older vLLM builds still support the original DSpine worker.
if hasattr(upstream, "DSpine2Speculator"):
    from vllm.triton_utils import HAS_TRITON

    from vllm_ascend.models.qwen4_exp.c8_formats import read_qsa_rows
    from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE

    if hasattr(upstream, "DSpine2GraphManager"):
        from weakref import ref

        from vllm_ascend.models.qwen4_exp.c8_formats import qsa_row_scales
        from vllm_ascend.worker.v2.aclgraph_utils import AscendGraphManagerMixin
        from vllm_ascend.worker.v2.utils import communicator_switch

        class DSpine2AclGraphManager(AscendGraphManagerMixin, upstream.DSpine2GraphManager):
            """Use Ascend warmup and capture with the upstream b8 input buffers."""

            @staticmethod
            def _cache_addresses(worker):
                # C8 uses two scale buffers in addition to the K/V pages.
                # Inspect host-side tensor metadata only, without a device sync.
                addresses = []
                for lid, attn in worker._qsa_layers.items():
                    addresses.extend(t.data_ptr() for t in attn.kv_cache[:3] if t is not None)
                    scale = getattr(getattr(attn, "fa_v", None), "scale", None)
                    if isinstance(scale, torch.Tensor):
                        addresses.append(scale.data_ptr())
                    gid = worker._kv_group_by_qsa_lid[lid]
                    addresses.append(worker.block_tables.input_block_tables[gid].data_ptr())
                addresses.extend(layer.kv_cache[1].data_ptr() for layer in worker._gdn_layers.values())
                return addresses

            def capture_draft(self, worker):
                for attn in worker._qsa_layers.values():
                    qsa_row_scales(attn)
                self._worker = ref(worker)
                self._addresses = self._cache_addresses(worker)
                with communicator_switch():
                    super().capture_draft(worker)

            def replay_draft(self, n, inputs):
                worker = self._worker()
                if worker is None or self._cache_addresses(worker) != self._addresses:
                    # Cache reinitialization invalidates the captured pointers.
                    return False
                return super().replay_draft(n, inputs)

    class AscendDSpine2Speculator(upstream.DSpine2Speculator):
        if hasattr(upstream, "DSpine2GraphManager"):
            graph_manager_cls = DSpine2AclGraphManager

        def _read_qsa_rows(self, attn, physical, valid):
            if physical.device.type == "npu" and HAS_TRITON:
                from vllm_ascend.ops.triton.qwen4_exp.union_cache import gather_qsa_rows

                rows = gather_qsa_rows(attn, physical, valid)
                if rows is not None:
                    return rows
            indices = upstream.qsa_page_indices(physical, valid, attn.kv_cache[0].shape[0], GBSA_PAGE_SIZE)
            return read_qsa_rows(attn, *indices)
