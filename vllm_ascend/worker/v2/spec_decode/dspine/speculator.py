# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.v1.worker.gpu.spec_decode.dspine import speculator as upstream

from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator


class AscendDSpineSpeculator(upstream.DSpineSpeculator, AscendDFlash2Speculator):
    """Use upstream DSpine candidate preparation with the Ascend DFlash2 runtime."""


# Older vLLM builds still support the original DSpine worker.
if hasattr(upstream, "DSpine2Speculator"):
    from .qwen4_cache import read_qsa_rows

    class AscendDSpine2Speculator(upstream.DSpine2Speculator):
        _read_qsa_rows = staticmethod(read_qsa_rows)
