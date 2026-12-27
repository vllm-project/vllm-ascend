# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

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
        from vllm_ascend.worker.v2.aclgraph_utils import AscendGraphManagerMixin
        from vllm_ascend.worker.v2.utils import communicator_switch

        class DSpine2AclGraphManager(AscendGraphManagerMixin, upstream.DSpine2GraphManager):
            """Use Ascend warmup and capture with the upstream b8 input buffers."""

            def capture_draft(self, worker):
                with communicator_switch():
                    super().capture_draft(worker)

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
